"""Paired R/U, S-NLL and S-MIIB training on the parity runner's prepared fold."""
import copy
import csv
import hashlib
import json
import math
from pathlib import Path

import torch

from cancer_parity import _json_float, dct_risk, discrete_nll, discrete_survival, parity_metrics
from cancer_pathway_stream import patient_batches
from cancer_rna import transform_rna
from dense_routed_baseline import ROUTED_LOSS_WEIGHTS, RoutedBaseline, baseline_objective
from dense_routed_synergy import DEFAULT_SYNERGY_WEIGHTS, RoutedSynergy, fit_routed_head
from parity_checkpoint_controls import INPUT_CONTROL_VERSION


def routed_config(args, cfg):
    unused = (args.auxiliary_weight or args.disable_auxiliary or args.freeze_modality != 'none'
              or any(getattr(args, key) is not None for key in (
                  'common_mode', 'dense_token_ssl_weight', 'dense_transformer_pairing_threshold',
                  'dense_transformer_allocation', 'dense_cohort_calibration_fraction', 'dense_decomposition',
                  'dense_calibration_strata', 'dense_calibration_donors', 'dense_calibration_score',
                  'dense_calibration_patches', 'dense_screen_pathways', 'three_branch_interaction',
                  'three_branch_alignment', 'three_branch_warmup', 'three_branch_path_views')))
    if unused:
        raise ValueError('The routed three-arm comparison uses its own donor, view, and auxiliary options')
    def default(value, fallback):
        return fallback if value is None else value
    weights = default(args.routed_miib_weights, DEFAULT_SYNERGY_WEIGHTS)
    controls = dict(role='dense_routed_synergy', input_control_version=INPUT_CONTROL_VERSION,
                    is_full_reference=False, frozen_modality='none', shuffled_train_labels=args.shuffle_train_labels,
                    three_branch_path_views=default(args.routed_path_views, 'image_d4'),
                    donors=default(args.routed_donors, 8),
                    ru_epochs=default(args.routed_baseline_epochs, 5), student_epochs=args.epochs,
                    teacher_epochs=default(args.routed_teacher_epochs, 5), miib_weights=list(weights),
                    ru_auxiliary_weights=dict(ROUTED_LOSS_WEIGHTS), beta=default(args.routed_beta, .2))
    if not math.isfinite(controls['beta']) or controls['beta'] < 0:
        raise ValueError('--routed-beta must be finite and nonnegative')
    if (min(controls['donors'], controls['ru_epochs'], controls['teacher_epochs'], args.epochs,
            args.patch_chunk_size) < 1 or not math.isfinite(args.lr) or args.lr <= 0
            or not math.isfinite(args.weight_decay) or args.weight_decay < 0
            or any(not math.isfinite(w) or w < 0 for w in weights)):
        raise ValueError('Invalid routed epoch budget, donor count, optimizer settings or MIIB weights')
    minimum = 3 if weights[1] else 2
    tail = default(args.batch_tail_minimum, minimum)
    if not minimum <= tail <= args.patient_batch_size:
        raise ValueError('The routed patient batch and tail minimum must support the selected objectives')
    return cfg, controls, minimum, tail


def reserve_routed_reference(train, count, minimum, seed):
    if len(train['ids']) - count < minimum:
        raise ValueError('Insufficient model-fit patients after reserving the requested training RNA donors')
    order = torch.randperm(len(train['ids']), generator=torch.Generator().manual_seed(seed)).tolist()
    donor, fit = sorted(order[:count]), sorted(order[count:])
    subset = {key: values[fit] if torch.is_tensor(values) else [values[i] for i in fit]
              for key, values in train.items()}
    return subset, (train['rna'][donor], [train['ids'][i] for i in donor])


def _digest_rows(rows):
    return hashlib.sha256(json.dumps(rows, ensure_ascii=False, separators=(',', ':')).encode()).hexdigest()


def _state_digest(model):
    digest = hashlib.sha256()
    for key, value in sorted(model.state_dict().items()):
        digest.update(key.encode())
        if torch.is_tensor(value):
            cpu = value.detach().cpu().contiguous()
            digest.update(str((cpu.dtype, tuple(cpu.shape))).encode())
            digest.update(cpu.numpy().tobytes())
        else:
            digest.update(json.dumps(value, ensure_ascii=False, sort_keys=True).encode())
    return digest.hexdigest()


@torch.no_grad()
def _encode(baseline, bags, rna, chunk, batch_size, seed=None):
    device = next(baseline.parameters()).device
    pieces = {key: [] for key in ('baseline', 'path', 'rna', 'global_common_mask', 'dense_common_mask')}
    for start in range(0, len(bags), batch_size):
        stop = start + batch_size
        views = baseline(bags[start:stop], rna[start:stop].to(device), chunk, view_seed=seed)
        for key, rows in pieces.items():
            rows.append(views[key].detach().cpu())
    return {key: torch.cat(rows) for key, rows in pieces.items()}


@torch.no_grad()
def _prediction(views, student, device, batch_size, order=None):
    baseline = views['baseline']
    logits = baseline
    if student is not None:
        rna = views['rna'][:, 0]
        if order is not None:
            rna = rna.index_select(0, order)
        rows = []
        for i in range(0, len(baseline), batch_size):
            part = slice(i, i + batch_size)
            rows.append(student.logits(baseline[part].to(device), views['path'][part, 0].to(device),
                                       rna[part].to(device)).cpu())
        logits = torch.cat(rows)
    survival = discrete_survival(logits)
    return dict(logits=logits, hazards=logits.sigmoid(), survival=survival, risk=dct_risk(survival.numpy()),
                additive_logits=baseline, interaction_logits=logits-baseline,
                global_common_mask=views['global_common_mask'], dense_common_mask=views['dense_common_mask'])


def replay_routed(checkpoint, bags, normalized, device, *, order=None, additive_only=False):
    baseline = RoutedBaseline(**checkpoint['model_kwargs']).to(device).eval()
    baseline.load_state_dict(checkpoint['model_state'], strict=True)
    student = None
    if checkpoint['arm'] != 'ru' and not additive_only:
        student = RoutedSynergy(**checkpoint['student_kwargs']).to(device).eval()
        student.load_state_dict(checkpoint['student_state'], strict=True)
    size = checkpoint['encoding_batch_size']
    views = _encode(baseline, bags, normalized, checkpoint['patch_chunk_size'], size)
    return _prediction(views, student, device, size, order)


def train_routed(args, controls, tail, train, fixed_train, validation, normalized, val_rna, labels,
                 censorship, donor_inputs, scaler, pathway_mapping, edges, outcomes, input_contract):
    """All splits and labels are prepared by train_pathway_parity.main; validation is score-only."""
    seed, size, chunk, device = args.seed, args.patient_batch_size, args.patch_chunk_size, args.device
    ids = train['ids']
    raw_donors, donor_ids = donor_inputs
    kwargs = dict(path_dim=train['bags'][0].feature_dim, rna_dim=normalized.shape[1],
                  pathway_indices=[p['indices'] for p in pathway_mapping['pathways']], bins=args.n_bins,
                  hidden=16, local_dim=8, local_common=4, pairing_reference_size=len(donor_ids),
                  path_views=controls['three_branch_path_views'])
    torch.manual_seed(seed)
    baseline = RoutedBaseline(**kwargs).to(device)
    baseline.rna_noise_mask.copy_(scaler['rna_mask'])
    baseline.set_reference(transform_rna(raw_donors, scaler), donor_ids)
    optimizer = torch.optim.AdamW(baseline.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    train_labels = {'label': labels['train'], 'censorship': torch.as_tensor(censorship['train']).float()}
    print(json.dumps({'stage': 'ru', 'patients': len(ids), 'reference_patients': len(donor_ids),
                      'path_views': controls['three_branch_path_views'], 'beta': controls['beta']}), flush=True)

    def likelihood(logits, batch):
        return discrete_nll(logits, batch['label'], batch['censorship'], alpha=args.alpha_surv)

    def order_for(epoch, stage_seed):
        order = torch.randperm(len(ids), generator=torch.Generator().manual_seed(stage_seed + epoch))
        return patient_batches(order, size, tail)

    ru_history = []
    for epoch in range(1, controls['ru_epochs'] + 1):
        view_seed = seed * 1000 + epoch
        for bag in train['bags']:
            bag.resample(view_seed)
        batches = order_for(epoch, seed)
        stats = []
        for ix in batches:
            batch = {key: values[ix].to(device) for key, values in train_labels.items()}
            batch.update(bags=[train['bags'][i] for i in ix.tolist()], rna=normalized[ix].to(device))
            optimizer.zero_grad(set_to_none=True)
            loss, record = baseline_objective(baseline, batch, chunk, view_seed, likelihood)
            loss.backward()
            if not torch.isfinite(loss) or any(p.grad is not None and not torch.isfinite(p.grad).all()
                                               for p in baseline.parameters()):
                raise FloatingPointError('Nonfinite routed baseline objective or gradient')
            optimizer.step()
            stats.append(record)
        ru_history.append(dict(epoch=epoch, batches=stats, patient_order_sha256=_digest_rows(
            [ix.tolist() for ix in batches]), patch_rows_sha256=_digest_rows([bag._rows for bag in train['bags']])))
        print(json.dumps({'stage': 'ru', 'epoch': epoch, 'batches': len(stats),
                          'mean_batch_nll': sum(row['terms']['nll'] for row in stats) / len(stats)}), flush=True)

    baseline.requires_grad_(False).eval()
    baseline.zero_grad(set_to_none=True)
    baseline_hash = _state_digest(baseline)
    print(json.dumps({'stage': 'encode_frozen_views', 'baseline_sha256': baseline_hash}), flush=True)
    frozen_seed = seed * 1000 + controls['ru_epochs'] + 1
    fixed = _encode(baseline, fixed_train['bags'], normalized, chunk, size, frozen_seed)
    fixed.update(train_labels)
    held = _encode(baseline, validation['bags'], val_rna, chunk, size)

    def batches_for_epoch(epoch):
        for ix in order_for(epoch, seed + 100000):
            yield {key: fixed[key][ix].to(device) for key in ('baseline', 'path', 'rna', 'label', 'censorship')}

    fit = dict(batches_for_epoch=batches_for_epoch, lr=args.lr, weight_decay=args.weight_decay,
               survival_loss=likelihood)
    head_kwargs = dict(hidden=kwargs['hidden'], bins=args.n_bins, beta=controls['beta'])
    torch.manual_seed(seed + 1)
    teacher = RoutedSynergy(**head_kwargs).to(device)
    teacher.initialize_from_fusion(baseline.fusion)
    print(json.dumps({'stage': 'teacher', 'epochs': controls['teacher_epochs']}), flush=True)
    teacher_history = fit_routed_head(teacher, epochs=controls['teacher_epochs'], stage='teacher', **fit)
    teacher_hash = _state_digest(teacher)
    torch.manual_seed(seed + 2)
    starting_head = RoutedSynergy(**head_kwargs).to(device)
    histories, arms = {}, {'ru': None}
    for name, weights in (('s_nll', (0., 0., 0.)), ('s_miib', controls['miib_weights'])):
        print(json.dumps({'stage': name, 'epochs': args.epochs}), flush=True)
        student = copy.deepcopy(starting_head)
        histories[name] = fit_routed_head(student, epochs=args.epochs, stage='student', weights=weights,
                                          teacher=teacher if name == 's_miib' else None, **fit)
        arms[name] = student
    if _state_digest(baseline) != baseline_hash or _state_digest(teacher) != teacher_hash:
        raise RuntimeError('The frozen R/U baseline or teacher changed during student fitting')

    def metrics(predictions):
        result = parity_metrics(*outcomes, predictions['survival'].numpy(), edges)
        result['validation_nll'] = float(discrete_nll(predictions['logits'], labels['val'],
                                                     torch.as_tensor(censorship['val']), args.alpha_surv))
        return result

    val = {arm: _prediction(held, model, device, size) for arm, model in arms.items()}
    scores = {arm: metrics(predictions) for arm, predictions in val.items()}
    teacher_metrics = metrics(_prediction(held, teacher, device, size))
    with torch.no_grad():
        embeddings = torch.cat([teacher(p[:, 0].to(device), r[:, 0].to(device)).cpu()
                                for p, r in zip(held['path'].split(size), held['rna'].split(size))])
    mismatch = {}
    if len(validation['ids']) >= 2:
        order = torch.arange(len(validation['ids'])).roll(1)
        mismatch = {arm: metrics(_prediction(held, arms[arm], device, size, order)) for arm in histories}
    common = {**input_contract, **scaler, 'architecture': 'RoutedDenseSurvival', 'model_kwargs': kwargs,
              'student_kwargs': head_kwargs, 'encoding_batch_size': size, 'model_state': baseline.state_dict(),
              'pathway_mapping': pathway_mapping, 'bin_edges': [_json_float(v) for v in edges],
              'baseline_sha256': baseline_hash, 'train_fit_ids_sha256': _digest_rows(ids),
              'donor_ids_sha256': _digest_rows(donor_ids), 'selection': 'prespecified_last',
              'alpha_surv': args.alpha_surv, 'endpoint': args.endpoint, 'time_unit': args.time_unit}
    report = dict(architecture=common['architecture'], controls=controls, split_name=args.split_name,
                  endpoint=args.endpoint, time_unit=args.time_unit, selection=common['selection'],
                  patients=dict(model_fit=len(ids), reference=len(donor_ids), validation=len(validation['ids'])),
                  validation=scores, teacher_validation=teacher_metrics, s_rna_mismatch=mismatch,
                  teacher_mean_coordinate_variance=float(embeddings.var(0, unbiased=False).mean()),
                  history=dict(ru=ru_history, teacher=teacher_history, **histories),
                  seed=seed, lr=args.lr, weight_decay=args.weight_decay, alpha_surv=args.alpha_surv,
                  train_fit_ids_sha256=common['train_fit_ids_sha256'], donor_ids_sha256=common['donor_ids_sha256'],
                  baseline_sha256=baseline_hash, teacher_sha256=teacher_hash, student_init_sha256=_state_digest(starting_head),
                  batch_size=size, tail_minimum=tail, num_patches=args.num_patches, patch_chunk_size=chunk,
                  student_order_sha256=_digest_rows([[ix.tolist() for ix in order_for(epoch, seed+100000)]
                                                    for epoch in range(1, args.epochs+1)]),
                  frozen_train_view_seed=frozen_seed, train_patch_policy='resample_RU_then_fixed_eval_rows',
                  validation_common_coordinate_fraction={scale: float(held[f'{scale}_common_mask'].float().mean())
                                                         for scale in ('global', 'dense')},
                  bin_edges=common['bin_edges'], rna_preprocessing=scaler['rna_preprocessing'],
                  loss_version=input_contract['loss_version'], cohort_input_sha256=input_contract['cohort_input_sha256'])
    destination = Path(args.out)
    report_text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    destination.mkdir(parents=True, exist_ok=False)
    for arm, head in arms.items():
        checkpoint = {**common, 'arm': arm, 'epoch': controls['ru_epochs'] if head is None else args.epochs,
                      'student_state': None if head is None else head.state_dict()}
        torch.save(checkpoint, destination / f'checkpoint_{arm}.pt')
        if arm == 's_miib':
            torch.save(checkpoint, destination / 'checkpoint.pt')
        pred = val[arm]
        with (destination / f'val_predictions_{arm}.csv').open('x', newline='', encoding='utf-8') as handle:
            writer = csv.writer(handle)
            writer.writerow(['patient_id', 'risk', 'bin_label', *[f'survival_bin_{i}' for i in range(args.n_bins)]])
            writer.writerows([patient, float(risk), int(label), *map(float, row)] for patient, risk, label, row in
                             zip(validation['ids'], pred['risk'], labels['val'], pred['survival']))
    torch.save(dict(baseline_sha256=baseline_hash, train_fit_ids_sha256=common['train_fit_ids_sha256'],
                    teacher_sha256=teacher_hash, teacher_kwargs=head_kwargs, teacher_state=teacher.state_dict()),
               destination / 'teacher_training_only.pt')
    # A run with no report is incomplete. Write it only after every artifact has been saved.
    with (destination / 'report.json').open('x', encoding='utf-8') as handle:
        handle.write(report_text)
    print(json.dumps({'routed_validation': {arm: row['validation_nll'] for arm, row in scores.items()}}))
