"""Frozen-encoder readout on BLCA fold 0: where does the prognostic signal go?

Four groups share the archived MIIB checkpoint, the archived patient split, the
DSS labels, the training-fold bin edges, the pathology patch rows and the
legacy attention execution protocol.  Only the survival head is fitted.

    A  raw RNA vector  -> linear discrete-hazard head          (no encoder)
    B  RNA tokens     -> frozen Fusion CLS -> linear head
    C  WSI tokens     -> frozen Fusion CLS -> linear head
    D  WSI + RNA      -> frozen Fusion CLS -> linear head      (arm 5/6 replay)

The MIIB encoder stays frozen in every group.  The head is always a zero
initialised ``nn.Linear`` trained with the corrected patientwise discrete NLL
(``patientwise_clamped_discrete_v1``) and reported at epoch 35.

Two gates run before any group is fitted:

* the archived arm-5 probe on the group D features must reproduce the archived
  arm-5 scores bit for bit, and
* the archived arm-6 procedure (35 epochs, ``probe_l2 = 0.05``) must reproduce
  the archived arm-6 score bit for bit.

The L2 coefficient is selected on training patients only (a deterministic
five-fold inner split of the 295 fit patients, out-of-fold Harrell C at epoch
35).  Every group uses the identical grid, the identical inner folds, the
identical schedule construction and the identical budget, so A and B in
particular receive the same search budget.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import sys

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cancer_parity import DISCRETE_NLL_VERSION, discrete_nll, discretize_labels
from cancer_parity_bag import BudgetedPatientBag
from comparison_batching import (patient_batches, reference_donor_count, reference_stage0_epochs,
                                 reserve_reference_donors, validate_config)
from cancer_rna import transform_rna
from comparison_fold0 import (close, digest, evaluate_logits, full_config, input_metadata,
                              json_hash, load_inputs, save_predictions, sources, write_new)
from comparison_miib import FullQueryMIIB, load_patches


ARCHIVE_RUN = Path('/data1/decur_runs/ROUTED_FIVE_ARM_CURVES_FOLD0_20261130_154931_rtvT11')
ARCHIVE = Path('/data1/HistoOmics-MI-Surv/results/routed_five_arm_curves_fold0_20261130.json')
ARM6_SUMMARY = Path('/data1/HistoOmics-MI-Surv/results/blca_fold0_arms6_14_35e_20261202/summary.json')
PLAN = 'plan.json'
MIIB_CHECKPOINT = 'miib_full_query/checkpoint_last.pt'
STAGE0_CHECKPOINT = 'stage0/checkpoint.pt'

GROUPS = ('A', 'B', 'C', 'D')
GROUP_NAMES = {
    'A': 'raw_rna_linear_head',
    'B': 'rna_only_fusion_cls',
    'C': 'wsi_only_fusion_cls',
    'D': 'joint_fusion_cls',
}
L2_GRID = (0.0, 0.005, 0.02, 0.05, 0.2, 0.5, 1.0, 2.0)
INNER_FOLDS = 5


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def check_artifacts(source, archive):
    hashes = {name: digest(source / name) for name in (PLAN, MIIB_CHECKPOINT, STAGE0_CHECKPOINT)}
    for name, sha in hashes.items():
        if sha != archive['artifact_sha256'][name]:
            raise ValueError(f'Source artifact differs from the published BLCA fold0 archive: {name}')
    return hashes


def verify_archived_inputs(cohort, input_hashes):
    for split in cohort.values():
        for bag in split['bags']:
            bag.assert_unchanged()
    if any(digest(path) != expected for path, expected in input_hashes.items()):
        raise RuntimeError('Archived patient input changed during the experiment')


def prepare_fit(plan, cohort, report, contract, *, epochs):
    """Rebuild the archived fit cohort and the archived training schedule."""
    settings = plan['settings']
    seed = settings['seed']
    batch_size = settings['patient_batch_size']
    minimum = validate_config(full_config(report['model_kwargs']), 'feature_noise',
                              batch_size, settings['patch_chunk_size'])
    fit, (_, donor_ids) = reserve_reference_donors(cohort['train'], reference_donor_count(plan),
                                                   minimum, seed)
    fit_ids = set(fit['ids'])
    fit_rows = [i for i, patient in enumerate(cohort['train']['ids']) if patient in fit_ids]
    if len(fit_rows) != len(fit['ids']):
        raise ValueError('The fit subset and the fit row positions disagree')
    generator = torch.Generator().manual_seed(seed)
    source_epochs = settings['epochs']
    if type(epochs) is not int or epochs < source_epochs:
        raise ValueError('The new budget must cover all archived supervision epochs')
    schedules = [patient_batches(torch.randperm(len(fit_rows), generator=generator), batch_size, minimum)
                 for _ in range(epochs)]
    ordered_rows = [[ix.tolist() for ix in batch] for batch in schedules]
    train_bags = [BudgetedPatientBag(bag, settings['num_patches'], 'eval', seed) for bag in fit['bags']]
    val_bags = [BudgetedPatientBag(bag, settings['num_patches'], 'eval', seed)
                for bag in cohort['val']['bags']]
    observed = {
        'train_fit_patients': len(fit_rows),
        'donor_patients': len(donor_ids),
        'train_fit_ids_sha256': json_hash(fit['ids']),
        'donor_ids_sha256': json_hash(donor_ids),
        'training_sampling_sha256': json_hash([bag._rows for bag in train_bags]),
        'training_schedule_sha256': json_hash(ordered_rows[:source_epochs]),
        'batch_sizes': [[len(ix) for ix in batch] for batch in schedules[:source_epochs]],
    }
    for key, value in observed.items():
        if value != contract[key]:
            raise ValueError(f'Fit cohort or schedule differs from the source run: {key}')
    observed.update(archived_schedule_epochs=source_epochs,
                    archived_schedule_sha256=observed['training_schedule_sha256'],
                    supervised_epochs=epochs,
                    training_schedule_sha256=json_hash(ordered_rows),
                    batch_sizes=[[len(ix) for ix in batch] for batch in schedules])
    return fit, fit_rows, train_bags, val_bags, schedules, observed, minimum


@torch.no_grad()
def extract_cls(model, train_bags, val_bags, rna, settings, device):
    """Frozen MIIB read-outs under the legacy BF16 Flash Attention protocol."""
    out = {}
    for split, bags in (('train', train_bags), ('val', val_bags)):
        joint, rna_only, wsi_only = [], [], []
        rna_split = rna[split]
        for i in range(len(bags)):
            patches = load_patches(bags, torch.tensor([i]), settings['patch_chunk_size'], device)
            rna_row = rna_split[i:i+1].to(device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
                joint.append(model.fused(patches, rna_row).float().cpu())
                rna_only.append(model.fusion(model.rna_input(rna_row)).float().cpu())
                wsi_only.append(model.path_readout(
                    model.fusion, [p + model.path_type for p in patches], None).float().cpu())
        out[split] = {'B': torch.cat(rna_only), 'C': torch.cat(wsi_only), 'D': torch.cat(joint)}
    return out


def train_probe(features, train_local, schedules, y, c, l2, plan, device, eval_hook=None):
    """Fit the zero-initialised linear discrete-hazard head on ``train_local``."""
    settings = plan['settings']
    probe = nn.Linear(features.shape[1], settings['n_bins']).to(device)
    nn.init.zeros_(probe.weight)
    nn.init.zeros_(probe.bias)
    optimizer = torch.optim.AdamW(probe.parameters(), lr=settings['lr'],
                                  weight_decay=settings['weight_decay'])
    y, c = y.to(device), c.to(device)
    curve = []
    for epoch, batches in enumerate(schedules, 1):
        for indices in batches:
            selection = train_local[indices.to(device)]
            optimizer.zero_grad(set_to_none=True)
            logits = probe(features[selection])
            loss = (discrete_nll(logits, y[selection], c[selection], settings['alpha_surv'])
                    + l2 * probe.weight.square().sum())
            if not torch.isfinite(loss):
                raise FloatingPointError('Readout training produced a nonfinite loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(probe.parameters(), float('inf'), error_if_nonfinite=True)
            optimizer.step()
        if eval_hook is not None:
            curve.append(eval_hook(probe, epoch))
    return probe, curve


def inner_folds(n, seed, folds=INNER_FOLDS):
    """Deterministic inner split of the fit patients (training patients only)."""
    generator = torch.Generator().manual_seed(seed)
    order = torch.randperm(n, generator=generator).tolist()
    size = n // folds
    assignment = []
    for k in range(folds):
        start = k * size
        stop = n if k == folds - 1 else (k + 1) * size
        assignment.append(order[start:stop])
    return assignment


def inner_schedules(rows, plan, minimum, seed, fold, epochs):
    """Build one inner-fold training schedule with the same shape as the outer one."""
    settings = plan['settings']
    generator = torch.Generator().manual_seed(seed + 7919 * (fold + 1))
    schedules = []
    for _ in range(epochs):
        order = torch.randperm(len(rows), generator=generator)
        schedules.append(patient_batches(order, settings['patient_batch_size'], minimum))
    return schedules


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--epochs', type=int, default=35)
    parser.add_argument('--reuse-features', type=Path, default=None,
                        help='Load the frozen read-outs from this file instead of re-extracting them')
    parser.add_argument('--smoke', action='store_true',
                        help='Shrink the L2 search only; the replay gates still run')
    args = parser.parse_args()
    if args.out.exists():
        parser.error('--out must be a new directory')
    args.out.mkdir(parents=True)

    archive = read_json(ARCHIVE)
    plan = read_json(ARCHIVE_RUN / PLAN)
    settings = plan['settings']
    device = torch.device(args.device)
    if device.type == 'cuda':
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.manual_seed(settings['seed'])
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    hashes = check_artifacts(ARCHIVE_RUN, archive)
    if (plan['protocol'] != archive['protocol'] or settings['epochs'] != archive['curve_epochs']
            or settings['loss_version'] != DISCRETE_NLL_VERSION):
        raise ValueError('Expected the archived 30-epoch BLCA fold0 protocol')

    implementation = dict(sources(), miib_unimodal_readout=digest(Path(__file__).resolve()))
    cohort, reference, edges, report, input_hashes = load_inputs(
        plan['manifest'], plan['survival_reference'], plan['reference_run'])
    try:
        if input_metadata(cohort, reference, edges, report, input_hashes) != plan['inputs']:
            raise ValueError('Patient inputs differ from the archived plan')
        miib = torch.load(ARCHIVE_RUN / MIIB_CHECKPOINT, map_location='cpu', weights_only=True)
        stage0 = torch.load(ARCHIVE_RUN / STAGE0_CHECKPOINT, map_location='cpu', weights_only=True)
        contract = stage0['contract']
        stage0_epochs = reference_stage0_epochs(plan)
        if (miib['architecture'] != 'FullQueryMIIB' or miib['plan_sha256'] != hashes[PLAN]
                or miib['epoch'] != settings['epochs'] or contract['plan_sha256'] != hashes[PLAN]
                or (stage0_epochs is not None and stage0['epoch'] != stage0_epochs)
                or contract['smoke_only']):
            raise ValueError('The checkpoints do not belong to the completed archived run')

        fit, fit_rows, train_bags, val_bags, schedules, observed, minimum = prepare_fit(
            plan, cohort, report, contract, epochs=args.epochs)

        model = FullQueryMIIB(**miib['model_kwargs']).to(device)
        model.load_state_dict(miib['model_state'], strict=True)
        model.eval().requires_grad_(False)

        scaler = {key: miib[key] for key in ('rna_mean', 'rna_scale', 'rna_mask')}
        scaler['rna_preprocessing'] = miib.get('rna_preprocessing', {'policy': 'none'})
        rna = {'train': fit['rna'], 'val': cohort['val']['rna']}
        transformed = {split: transform_rna(rna[split], scaler) for split in rna}

        print(json.dumps({'stage': 'extracting frozen read-outs', 'patients': len(fit_rows) + len(val_bags)}),
              flush=True)
        if args.reuse_features is not None:
            cached = torch.load(args.reuse_features, map_location='cpu', weights_only=True)
            if cached['fit_rows'] != fit_rows:
                raise ValueError('The cached feature rows do not match the rebuilt fit cohort')
            features = cached['features']
        else:
            cls = extract_cls(model, train_bags, val_bags, transformed, settings, device)
            features = {'train': {'A': transformed['train']}, 'val': {'A': transformed['val']}}
            for group in ('B', 'C', 'D'):
                features['train'][group] = cls['train'][group]
                features['val'][group] = cls['val'][group]
            torch.save(dict(fit_rows=fit_rows, features=features),
                       args.out / 'frozen_features.pt')

        labels = {split: torch.from_numpy(discretize_labels(t, edges))
                  for split, (t, _) in reference.items()}
        y_local = labels['train'][fit_rows]
        c_local = torch.as_tensor(1 - reference['train'][1])[fit_rows]
        times_local = reference['train'][0][fit_rows]
        events_local = reference['train'][1][fit_rows]
        n_local = len(fit_rows)

        def val_score(group, probe):
            with torch.no_grad():
                metrics, survival = evaluate_logits(probe(features['val'][group].to(device)).cpu(),
                                                    labels['val'], reference, edges)
            return metrics, survival

        # ---- gate 1: the archived arm-5 probe on the group D features ----
        archived5 = read_json(ARCHIVE_RUN / 'miib_full_query' / 'report.json')['last_validation']
        saved_probe = nn.Linear(miib['model_kwargs']['width'], settings['n_bins']).to(device)
        saved_probe.load_state_dict(miib['probe_state'], strict=True)
        saved_probe.eval().requires_grad_(False)
        replay5, _ = val_score('D', saved_probe)
        gate5 = {
            'gate': 'arm-5 archived probe on group D features',
            'observed_c_index': replay5['c_index'],
            'observed_validation_nll': replay5['validation_nll'],
            'archived_c_index': archived5['c_index'],
            'archived_validation_nll': archived5['validation_nll'],
            'delta_c_index': replay5['c_index'] - archived5['c_index'],
            'delta_validation_nll': replay5['validation_nll'] - archived5['validation_nll'],
            'bitwise_equal_c': replay5['c_index'] == archived5['c_index'],
            'bitwise_equal_nll': replay5['validation_nll'] == archived5['validation_nll'],
        }
        write_new(args.out / 'replay_check_arm5.json', gate5)
        if not (gate5['bitwise_equal_c'] and gate5['bitwise_equal_nll']):
            raise ValueError(f'Group D replay differs from the archive: {gate5}')

        # ---- gate 2: the archived arm-6 procedure on group D ----
        archived6 = next(row for row in read_json(ARM6_SUMMARY)['rows'] if row['arm'] == 6)
        archive_l2 = plan['miib_settings']['probe_l2']
        device_features = features['train']['D'].to(device)
        probe6, _ = train_probe(device_features, torch.arange(n_local, device=device), schedules,
                                y_local.to(device), c_local.to(device), archive_l2, plan, device)
        metrics6, _ = val_score('D', probe6)
        gate6 = {
            'gate': 'arm-6 procedure (35 epochs, probe_l2=0.05) on group D features',
            'observed_c_index': metrics6['c_index'],
            'observed_validation_nll': metrics6['validation_nll'],
            'archived_c_index': archived6['Harrell_C'],
            'archived_validation_nll': archived6['NLL'],
            'delta_c_index': metrics6['c_index'] - archived6['Harrell_C'],
            'delta_validation_nll': metrics6['validation_nll'] - archived6['NLL'],
            'bitwise_equal_c': metrics6['c_index'] == archived6['Harrell_C'],
            'bitwise_equal_nll': metrics6['validation_nll'] == archived6['NLL'],
        }
        write_new(args.out / 'replay_check_arm6.json', gate6)
        if not (gate6['bitwise_equal_c'] and gate6['bitwise_equal_nll']):
            raise ValueError(f'Group D does not reproduce the archived arm 6: {gate6}')

        # ---- inner L2 selection on training patients only ----
        assignment = inner_folds(n_local, settings['seed'],
                                 folds=2 if args.smoke else INNER_FOLDS)
        selection = {}
        for group in GROUPS:
            device_features = features['train'][group].to(device)
            device_y, device_c = y_local.to(device), c_local.to(device)
            grid = []
            for l2 in (L2_GRID[:2] if args.smoke else L2_GRID):
                oof_logits = torch.zeros(n_local, settings['n_bins'])
                for k, val_local in enumerate(assignment):
                    val_set = set(val_local)
                    train_local = [i for i in range(n_local) if i not in val_set]
                    inner_sched = inner_schedules(train_local, plan, minimum, settings['seed'],
                                                 k, args.epochs)
                    train_tensor = torch.tensor(train_local, device=device)
                    inner_probe, _ = train_probe(device_features, train_tensor, inner_sched,
                                                 device_y, device_c, l2, plan, device)
                    with torch.no_grad():
                        oof_logits[val_local] = inner_probe(device_features[val_local]).cpu()
                inner_reference = {'train': (times_local, events_local),
                                   'val': (times_local, events_local)}
                inner_labels = torch.from_numpy(discretize_labels(times_local, edges))
                metrics, _ = evaluate_logits(oof_logits, inner_labels, inner_reference, edges)
                grid.append({'l2': l2, 'inner_oof_c_index': metrics['c_index'],
                             'inner_oof_validation_nll': metrics['validation_nll']})
            best = max(grid, key=lambda row: (row['inner_oof_c_index'], -row['l2']))
            selection[group] = {'grid': grid, 'selected_l2': best['l2'],
                                'inner_oof_c_index': best['inner_oof_c_index']}
            print(json.dumps({'group': group, 'selection': selection[group]}), flush=True)

        # ---- final heads on the full fit cohort, reported at the fixed epoch ----
        rows = []
        for group in GROUPS:
            device_features = features['train'][group].to(device)
            device_y, device_c = y_local.to(device), c_local.to(device)
            selected_l2 = selection[group]['selected_l2']
            out = args.out / 'groups' / f'{group}_{GROUP_NAMES[group]}'
            out.mkdir(parents=True)
            group_rows = []
            for label, l2 in (('archived_l2', archive_l2), ('selected_l2', selected_l2)):
                curve = []

                def hook(probe, epoch, group=group, curve=curve):
                    metrics, _ = val_score(group, probe)
                    curve.append({'epoch': epoch, 'Harrell_C': metrics['c_index'],
                                  'NLL': metrics['validation_nll']})
                    return curve[-1]

                probe, curve = train_probe(device_features, torch.arange(n_local, device=device),
                                           schedules, device_y, device_c, l2, plan, device,
                                           eval_hook=hook)
                metrics, survival = val_score(group, probe)
                torch.save(dict(group=group, l2_setting=label, l2=l2, epoch=args.epochs,
                                input_dim=int(probe.in_features),
                                probe_state={k: v.detach().cpu()
                                             for k, v in probe.state_dict().items()},
                                miib_sha256=hashes[MIIB_CHECKPOINT], plan_sha256=hashes[PLAN]),
                           out / f'checkpoint_{label}.pt')
                save_predictions(out / f'val_predictions_{label}.csv',
                                 cohort['val']['ids'], survival)
                with (out / f'validation_curve_{label}.csv').open('x', newline='',
                                                                  encoding='utf-8') as handle:
                    writer = csv.DictWriter(handle, fieldnames=['epoch', 'Harrell_C', 'NLL'])
                    writer.writeheader()
                    writer.writerows(curve)
                group_rows.append({'l2_setting': label, 'l2': l2, 'epoch': args.epochs,
                                   'Harrell_C': metrics['c_index'], 'NLL': metrics['validation_nll'],
                                   'c_index_ipcw': metrics['c_index_ipcw'], 'brier': metrics['brier'],
                                   'ibs': metrics['ibs'], 'iauc': metrics['iauc'],
                                   'validation_curve': curve})
            primary = group_rows[-1]
            row = dict(group=group, model=GROUP_NAMES[group],
                       input_dim=int(features['train'][group].shape[1]),
                       trainable_parameters=(int(features['train'][group].shape[1])
                                             * settings['n_bins'] + settings['n_bins']),
                       optimizer_steps=sum(len(b) for b in schedules),
                       selected_l2=selected_l2,
                       Harrell_C=primary['Harrell_C'], NLL=primary['NLL'],
                       Harrell_C_archived_l2=group_rows[0]['Harrell_C'],
                       NLL_archived_l2=group_rows[0]['NLL'],
                       selection=selection[group])
            write_new(out / 'report.json', dict(
                **row,
                patientwise_discrete_nll_version=DISCRETE_NLL_VERSION,
                endpoint=settings['endpoint'], time_unit=settings['time_unit'],
                bin_edges=[str(edge) for edge in edges],
                train_fit_patients=observed['train_fit_patients'],
                donor_patients=observed['donor_patients'],
                validation_patients=len(cohort['val']['ids']),
                evaluation='BLCA fold 0 development validation fold; the outer test split is never read',
                rna_standardization='upstream whole-cohort z-score (rna_scale_policy=none); '
                                    'no train-fold refit',
                encoder='MIIB frozen; legacy attention execution protocol (BF16 Flash Attention replay)',
                implementation=implementation,
                results=group_rows))
            rows.append(row)
            print(json.dumps(row), flush=True)

        verify_archived_inputs(cohort, input_hashes)

        def paired(left, right, key):
            a = next(r for r in rows if r['group'] == left)
            b = next(r for r in rows if r['group'] == right)
            return {'comparison': f'{left} - {right}', 'metric': key,
                    left: a[key], right: b[key], 'delta': a[key] - b[key]}

        summary = dict(
            protocol=plan['protocol'], cancer='BLCA', fold=0,
            source_run=str(ARCHIVE_RUN), source_sha256=hashes,
            device=str(device),
            cuda_name=torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
            cublas_workspace_config=os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
            deterministic_algorithms='strict (warn_only=False)',
            torch_version=torch.__version__,
            endpoint=settings['endpoint'], time_unit=settings['time_unit'],
            loss_version=DISCRETE_NLL_VERSION,
            head='zero-initialised nn.Linear -> 4 discrete hazards',
            optimizer=f"AdamW(lr={settings['lr']}, weight_decay={settings['weight_decay']})",
            supervised_epochs=args.epochs, reported_epoch=args.epochs,
            selection_rule='prespecified last epoch (35); no validation-based epoch selection',
            l2_selection='deterministic 5-fold inner split of the 295 fit patients; '
                         'out-of-fold Harrell C at epoch 35; identical grid and budget for every group',
            l2_grid=list(L2_GRID),
            patients=dict(train_fit_patients=observed['train_fit_patients'],
                          donor_patients=observed['donor_patients'],
                          validation_patients=len(cohort['val']['ids'])),
            rna_standardization='upstream whole-cohort z-score (rna_scale_policy=none); '
                                'no train-fold refit',
            evaluation='BLCA fold 0 development validation fold (77 patients); '
                       'the outer test split is never read',
            implementation=implementation,
            replay_check_arm5=gate5, replay_check_arm6=gate6,
            rows=rows,
            paired_deltas=[paired(left, right, key)
                           for left, right in (('A', 'B'), ('B', 'D'), ('C', 'D'))
                           for key in ('Harrell_C', 'NLL')],
        )
        write_new(args.out / 'summary.json', summary)
        print(json.dumps(summary['paired_deltas']), flush=True)
    finally:
        close(cohort)


if __name__ == '__main__':
    main()
