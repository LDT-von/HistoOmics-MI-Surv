"""Replay the three frozen MIIB readouts on the archived BLCA fold 0."""
import argparse
import csv
import json
import math
import os
from pathlib import Path

import torch
from torch import nn

from cancer_parity import DISCRETE_NLL_VERSION, discrete_nll, discretize_labels
from cancer_parity_bag import BudgetedPatientBag
from comparison_batching import (patient_batches, reference_donor_count, reserve_reference_donors,
                                 validate_config)
from cancer_rna import transform_rna
from comparison_fold0 import (close, digest, evaluate_logits, full_config, input_metadata, json_hash,
                              load_inputs, save_predictions, sources, verify_run_inputs, write_new)
from comparison_miib import FullQueryMIIB, load_patches


ARCHIVE = Path(__file__).resolve().parent / 'results' / 'routed_five_arm_curves_fold0_20261130.json'
NEW_ARMS = (
    (6, 'miib_fusion_cls'),
    (7, 'miib_synergy_cls'),
    (8, 'miib_fusion_plus_synergy_cls'),
)
PLAN = 'plan.json'
MIIB_CHECKPOINT = 'miib_full_query/checkpoint_last.pt'


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def check_artifacts(source, archive):
    hashes = {name: digest(source / name) for name in (PLAN, MIIB_CHECKPOINT)}
    for name, sha in hashes.items():
        if sha != archive['artifact_sha256'][name]:
            raise ValueError(f'Source artifact differs from the published BLCA fold0 archive: {name}')
    return hashes


def prepare_fit(plan, cohort, report, archive, epochs):
    settings = plan['settings']
    seed = settings['seed']
    batch_size = settings['patient_batch_size']
    minimum = validate_config(full_config(report['model_kwargs']), 'feature_noise',
                              batch_size, settings['patch_chunk_size'])
    fit, (_, donor_ids) = reserve_reference_donors(cohort['train'], reference_donor_count(plan),
                                                   minimum, seed)
    fit_ids = set(fit['ids'])
    fit_rows = [i for i, patient in enumerate(cohort['train']['ids']) if patient in fit_ids]
    generator = torch.Generator().manual_seed(seed)
    schedules = [patient_batches(torch.randperm(len(fit_rows), generator=generator), batch_size, minimum)
                 for _ in range(max(epochs, settings['epochs']))]
    archived_schedule = schedules[:settings['epochs']]
    bags = {split: [BudgetedPatientBag(bag, settings['num_patches'], 'eval', seed) for bag in data['bags']]
            for split, data in (('train', fit), ('val', cohort['val']))}
    observed = {
        'train_fit_patients': len(fit_rows),
        'donor_patients': len(donor_ids),
        'train_fit_ids_sha256': json_hash(fit['ids']),
        'donor_ids_sha256': json_hash(donor_ids),
        'training_sampling_sha256': json_hash([bag._rows for bag in bags['train']]),
        'training_schedule_sha256': json_hash([[ix.tolist() for ix in batch] for batch in archived_schedule]),
        'batch_sizes': [[len(ix) for ix in batch] for batch in schedules[:epochs]],
    }
    for key in ('train_fit_patients', 'donor_patients',
                'training_sampling_sha256', 'training_schedule_sha256'):
        if observed[key] != archive[key]:
            raise ValueError(f'Fit cohort or schedule differs from the source run: {key}')
    return fit, fit_rows, bags, schedules[:epochs], observed


@torch.no_grad()
def extract_cls(model, bags, rna, settings, device):
    fused, synergy = [], []
    for i in range(len(bags)):
        patches = load_patches(bags, torch.tensor([i]), settings['patch_chunk_size'], device)
        rna_row = rna[i:i+1].to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            # The ordinary frozen-fusion path uses the same unprojected CLS.
            fused.append(model.fused(patches, rna_row).float().cpu())
            path = [p + model.path_type for p in patches]
            synergy.append(model.path_readout(model.synergy, path, model.rna_input(rna_row)).float().cpu())
    return torch.cat(fused), torch.cat(synergy)


def score_point(metrics, epoch):
    return dict(epoch=epoch, Harrell_C=metrics['c_index'], NLL=metrics['validation_nll'])


def check_replay(label, observed, expected_c, expected_nll):
    if (not math.isclose(observed['c_index'], expected_c, rel_tol=0, abs_tol=1e-9)
            or not math.isclose(observed['validation_nll'], expected_nll, rel_tol=0, abs_tol=1e-5)):
        raise ValueError(f'{label} replay differs from the archived scores. '
                         f'Observed C={observed["c_index"]}, NLL={observed["validation_nll"]}; '
                         f'expected C={expected_c}, NLL={expected_nll}. '
                         'Use the source run’s CUDA and Python environment.')


def fit_probe(train_features, val_features, target, schedules, plan, device, score):
    settings = plan['settings']
    probe = nn.Linear(train_features.shape[1], settings['n_bins']).to(device)
    nn.init.zeros_(probe.weight)
    nn.init.zeros_(probe.bias)
    optimizer = torch.optim.AdamW(probe.parameters(), lr=settings['lr'], weight_decay=settings['weight_decay'])
    train_features, val_features = train_features.to(device), val_features.to(device)
    y, c = (x.to(device) for x in target)
    history = []
    for epoch, batches in enumerate(schedules, 1):
        for indices in batches:
            indices = indices.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = probe(train_features[indices])
            nll = discrete_nll(logits, y[indices], c[indices], settings['alpha_surv'])
            loss = nll + plan['miib_settings']['probe_l2'] * probe.weight.square().sum()
            if not torch.isfinite(loss):
                raise FloatingPointError('Readout training produced a nonfinite loss')
            loss.backward()
            torch.nn.utils.clip_grad_norm_(probe.parameters(), float('inf'), error_if_nonfinite=True)
            optimizer.step()
        with torch.no_grad():
            metrics, survival = score(probe(val_features).cpu())
        history.append(score_point(metrics, epoch))
    return probe, history, metrics, survival


def run(source, destination, device, *, epochs=None):
    archive = read_json(ARCHIVE)
    hashes = check_artifacts(source, archive)
    plan = read_json(source / PLAN)
    settings = plan['settings']
    epochs = settings['epochs'] if epochs is None else epochs
    if type(epochs) is not int or epochs < 1:
        raise ValueError('Readout epochs must be positive')
    current_sources = sources()
    if (plan['protocol'] != archive['protocol'] or settings['epochs'] != archive['curve_epochs']
            or settings['loss_version'] != DISCRETE_NLL_VERSION):
        raise ValueError('Expected the archived 30-epoch BLCA fold0 protocol')
    torch.manual_seed(settings['seed'])
    # Strict determinism for the same reason as the training entry points.
    # The readout itself only fits a linear probe and replays frozen
    # checkpoints, so it never touches the attention backward; the switch is
    # kept so that this entry point cannot silently reintroduce a non
    # deterministic kernel if the readout is extended.
    # See MIIB_ATTENTION_NONDETERMINISM_20261201.md.
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    cohort, reference, edges, report, input_hashes = load_inputs(
        plan['manifest'], plan['survival_reference'], plan['reference_run'])
    try:
        if input_metadata(cohort, reference, edges, report, input_hashes) != plan['inputs']:
            raise ValueError('Patient inputs differ from the archived plan')
        verify_run_inputs(cohort, plan, source / PLAN, hashes[PLAN],
                          source_hashes=current_sources)
        miib = torch.load(source / MIIB_CHECKPOINT, map_location='cpu', weights_only=True)
        if (miib['architecture'] != 'FullQueryMIIB' or miib['plan_sha256'] != hashes[PLAN]
                or miib['epoch'] != settings['epochs']):
            raise ValueError('The checkpoint does not belong to the completed archived run')
        fit, fit_rows, bags, schedules, observed = prepare_fit(plan, cohort, report, archive, epochs)
        labels = {split: torch.from_numpy(discretize_labels(t, edges)) for split, (t, _) in reference.items()}
        target = labels['train'][fit_rows], torch.as_tensor(1 - reference['train'][1])[fit_rows]
        rna = {'train': fit['rna'], 'val': cohort['val']['rna']}

        def score(logits):
            return evaluate_logits(logits, labels['val'], reference, edges)

        model = FullQueryMIIB(**miib['model_kwargs']).to(device)
        model.load_state_dict(miib['model_state'], strict=True)
        model.eval().requires_grad_(False)
        destination.mkdir(parents=True, exist_ok=False)
        cls = {s: extract_cls(model, bags[s], transform_rna(rna[s], miib), settings, device) for s in bags}
        source_fusion = next(arm for arm in archive['arms'] if arm['model'] == 'miib_full_query')
        saved_probe = nn.Linear(miib['model_kwargs']['width'], settings['n_bins']).to(device)
        saved_probe.load_state_dict(miib['probe_state'], strict=True)
        with torch.no_grad():
            replayed, _ = score(saved_probe(cls['val'][0].to(device)).cpu())
        check_replay('Arm 5 Fusion CLS', replayed, source_fusion['Harrell_C'], source_fusion['NLL'])

        rows = []
        for (number, name), channel in zip(NEW_ARMS, (0, 1, None)):
            features = tuple(torch.cat(cls[s], dim=-1) if channel is None else cls[s][channel]
                             for s in ('train', 'val'))
            probe, curve, metrics, survival = fit_probe(
                *features, target, schedules, plan, device, score)
            out = destination / f'arm{number}_{name}'
            out.mkdir()
            torch.save(dict(model_id=name, arm=number, epoch=epochs, input_dim=probe.in_features,
                            probe_state={k: v.detach().cpu() for k, v in probe.state_dict().items()},
                            miib_sha256=hashes[MIIB_CHECKPOINT], plan_sha256=hashes[PLAN]), out / 'checkpoint_last.pt')
            save_predictions(out / 'val_predictions_last.csv', cohort['val']['ids'], survival)
            row = dict(arm=number, model=name, input_dim=probe.in_features,
                       trainable_parameters=sum(p.numel() for p in probe.parameters()),
                       optimizer_steps=sum(map(len, schedules)), **curve[-1])
            write_new(out / 'report.json', dict(**row, validation_curve=curve, last_validation=metrics))
            rows.append(row)
            print(json.dumps(row), flush=True)

        verify_run_inputs(cohort, plan, source / PLAN, hashes[PLAN],
                          source_hashes=current_sources)
        if check_artifacts(source, archive) != hashes:
            raise RuntimeError('Source artifacts changed during the experiment')
        refs = {5: source_fusion, 6: rows[0], 7: rows[1], 8: rows[2]}
        comparisons = [dict(arm=arm, reference=ref,
                            delta_Harrell_C=refs[arm]['Harrell_C'] - refs[ref]['Harrell_C'],
                            delta_NLL=refs[arm]['NLL'] - refs[ref]['NLL'])
                       for arm, ref in ((6, 5), (7, 6), (8, 6), (8, 7))]
        score_rows = [dict(arm=5, **{key: source_fusion[key]
                                   for key in ('model', 'epoch', 'Harrell_C', 'NLL')})]
        columns = (*score_rows[0], 'provenance')
        with (destination / 'scores.csv').open('x', newline='', encoding='utf-8') as handle:
            writer = csv.DictWriter(handle, fieldnames=columns, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(dict(**r, provenance='archived') for r in score_rows)
            writer.writerows(dict(**r, provenance='this_run') for r in rows)
        write_new(destination / 'summary.json', dict(
            protocol=plan['protocol'], source_run=str(source), source_sha256=hashes, device=str(device),
            runtime={'device': str(device),
                     'cuda_name': torch.cuda.get_device_name(device)
                     if device.type == 'cuda' else None,
                     'cublas_workspace_config': os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
                     'deterministic_algorithms': 'strict', 'tf32': False},
            patients=plan['inputs']['patients'], **observed, validation_selection='prespecified_last',
            probe=dict(optimizer='AdamW', lr=settings['lr'], weight_decay=settings['weight_decay'],
                       l2=plan['miib_settings']['probe_l2'], initialization='zeros', distillation=False),
            original_arm5_replay=score_point(replayed, miib['epoch']),
            archived_arms=score_rows, arms=rows, comparisons=comparisons,
            scope='One previously inspected BLCA development validation split.'))
    finally:
        close(cohort)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-run', type=Path, required=True, help='Completed archive with the MIIB checkpoint')
    parser.add_argument('--out', type=Path, required=True, help='New output directory')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--epochs', type=int)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('--out must be a new directory')
    run(args.source_run.resolve(), args.out.resolve(), torch.device(args.device), epochs=args.epochs)


if __name__ == '__main__':
    main()
