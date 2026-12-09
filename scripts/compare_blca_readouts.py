"""Compare two linear survival readouts on the same frozen MIIB encoder."""

import argparse
import csv
import os
from pathlib import Path
import sys

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from cancer_parity import (dct_bin_edges, discrete_nll, discrete_survival, discretize_labels,
                           parity_metrics)
from cancer_parity_bag import BudgetedPatientBag
from cancer_rna import fit_rna_scaler, transform_rna
from cancer_stream_data import load_stream_manifest, stream_cohort_fingerprint
from comparison_batching import patient_batches
from comparison_fold0 import close, digest, evaluate_logits, read_reference, save_predictions, write_new
from comparison_miib import FullQueryMIIB, MIIB_SETTINGS, PROBE_FEATURES, fit_frozen_probe, fit_miib

PATHOLOGY_WIDTHS = {'uni': 1024, 'uni2-h': 1536}


def likelihood(logits, targets):
    return discrete_nll(logits.double(), targets['label'], targets['censorship'].double(), alpha=.5)


def compare(args, device, cohort, input_hashes):
    reference = read_reference(args.survival_reference, cohort)
    edges = dct_bin_edges(*reference['train'], 4)
    train_labels, val_labels = [torch.from_numpy(discretize_labels(reference[split][0], edges))
                                for split in ('train', 'val')]
    scaler = fit_rna_scaler(cohort['train']['rna'], 'clamp')
    train_rna, val_rna = [transform_rna(cohort[split]['rna'], scaler) for split in ('train', 'val')]
    train_bags, val_bags = [[BudgetedPatientBag(bag, args.patches, 'eval', 3)
                            for bag in cohort[split]['bags']] for split in ('train', 'val')]
    training = dict(bags=train_bags, rna=train_rna, label=train_labels,
                    censorship=torch.from_numpy(1 - reference['train'][1]))
    plan = dict(settings=dict(patch_chunk_size=args.patches, n_bins=4, lr=.0005, weight_decay=.0005),
                miib_settings=dict(MIIB_SETTINGS, ssl_epochs=args.ssl_epochs),
                inputs=dict(path_dim=train_bags[0].feature_dim, rna_dim=train_rna.shape[1]))

    generator = torch.Generator().manual_seed(3)
    batches = [patient_batches(torch.randperm(len(train_bags), generator=generator), 8, minimum=2)
               for _ in range(max(args.ssl_epochs, args.probe_epochs))]
    probe_batches = batches[:args.probe_epochs]
    torch.manual_seed(args.seed)

    def validation_curve():
        def after_epoch(epoch, logits, _state):
            survival = discrete_survival(logits).numpy()
            metrics = parity_metrics(*reference['train'], *reference['val'], survival, edges)
            curve.append(dict(epoch=epoch, c_index=metrics['c_index'],
                              nll=float(discrete_nll(logits, val_labels, torch.tensor(1 - reference['val'][1]),
                                                    alpha=.5))))
        curve = []
        return curve, after_epoch

    print('Training MIIB and the Fusion CLS head', flush=True)
    fusion_curve, fusion_after_epoch = validation_curve()
    fusion, state, fusion_history, ssl, _, _ = fit_miib(
        plan, training, val_bags, val_rna, probe_batches, device, likelihood,
        ssl_schedules=batches[:args.ssl_epochs], after_epoch=fusion_after_epoch)

    kwargs = state['model_kwargs']
    frozen = FullQueryMIIB(**kwargs).to(device).eval().requires_grad_(False)
    frozen.load_state_dict(state['model_state'], strict=True)
    print('Training the four-CLS head on the same frozen encoder', flush=True)
    four_curve, four_after_epoch = validation_curve()
    four, four_state, four_history, _, _ = fit_frozen_probe(
        frozen, kwargs, plan, training, val_bags, val_rna, probe_batches, device, likelihood,
        readout='four', after_epoch=four_after_epoch)

    for group in cohort.values():
        for bag in group['bags']:
            bag.assert_unchanged()
    if (digest(args.manifest) != input_hashes['manifest']
            or digest(args.survival_reference) != input_hashes['survival_reference']):
        raise ValueError('The manifest or survival reference changed during training')

    results = {}
    for readout, logits, history, curve in [('fusion', fusion, fusion_history, fusion_curve),
                                           ('four', four, four_history, four_curve)]:
        metrics, survival = evaluate_logits(logits, val_labels, reference, edges)
        results[readout] = dict(Harrell_C=float(metrics['c_index']), NLL=float(metrics['validation_nll']),
                                feature_order=PROBE_FEATURES[readout], history=history,
                                validation_history=curve)
        save_predictions(args.out / f'{readout}_val_predictions.csv', cohort['val']['ids'], survival)

    checkpoint = args.out / 'checkpoint_last.pt'
    torch.save(dict(**state, four_probe_state=four_state['probe_state'], feature_order=PROBE_FEATURES,
                    rna_scaler=scaler, num_patches=args.patches, bin_edges=edges.tolist()), checkpoint)
    deltas = {metric: results['four'][metric] - results['fusion'][metric] for metric in ('Harrell_C', 'NLL')}
    report = dict(fold=args.fold_label, endpoint='DSS', pathology_features=args.pathology_features,
                  pathology_width=kwargs['width'], train_patients=len(train_bags),
                  validation_patients=len(val_bags), validation_events=int(reference['val'][1].sum()),
                  initialization_seed=args.seed, schedule_seed=3, patient_batch_size=8, patch_budget=args.patches,
                  rna_scaling='clamp', probe_epochs=args.probe_epochs, ssl=ssl,
                  bin_edges=[None, *edges[1:-1].tolist(), None], input_sha256=input_hashes,
                  source_commit=os.environ.get('HISTOOMICS_PAIR_COMMIT'),
                  device=str(device), torch=str(torch.__version__), checkpoint_sha256=digest(checkpoint),
                  results=results, four_minus_fusion=deltas)
    write_new(args.out / 'report.json', report)
    print(f'Report: {args.out / "report.json"}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True, type=Path)
    parser.add_argument('--survival-reference', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--fold-label', default='blca_fold0')
    parser.add_argument('--pathology-features', choices=PATHOLOGY_WIDTHS)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--seed', type=int, default=3)
    parser.add_argument('--patches', type=int, default=4096)
    parser.add_argument('--ssl-epochs', type=int, default=15)
    parser.add_argument('--probe-epochs', type=int, default=15)
    args = parser.parse_args()
    if min(args.patches, args.ssl_epochs, args.probe_epochs) < 1:
        parser.error('The patch and epoch budgets must be positive')
    if args.out.exists():
        parser.error(f'Choose a new output directory: {args.out}')
    device = torch.device(args.device)
    if device.type not in ('cpu', 'cuda') or (device.type == 'cuda' and not torch.cuda.is_available()):
        parser.error('Pass an available CUDA device or cpu')
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    input_hashes = dict(manifest=digest(args.manifest), survival_reference=digest(args.survival_reference))
    with args.manifest.open(encoding='utf-8-sig', newline='') as handle:
        if any(row['split'].strip().lower() not in ('train', 'val') for row in csv.DictReader(handle)):
            parser.error('The manifest must contain development train and val rows only')
    cohort = load_stream_manifest(args.manifest, 'single_view', include_test=False)
    try:
        width = cohort['train']['bags'][0].feature_dim
        if args.pathology_features and width != PATHOLOGY_WIDTHS[args.pathology_features]:
            parser.error(f'{args.pathology_features} requires {PATHOLOGY_WIDTHS[args.pathology_features]} '
                         f'feature columns, found {width}')
        input_hashes['cohort_input'] = stream_cohort_fingerprint(cohort, 'single_view')
        args.out.mkdir(parents=True, exist_ok=False)
        compare(args, device, cohort, input_hashes)
    finally:
        close(cohort)


if __name__ == '__main__':
    main()
