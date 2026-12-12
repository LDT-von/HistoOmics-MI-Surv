"""Train MIIB and a single frozen four-CLS survival head on a DSS fold."""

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
from comparison_miib import MIIB_SETTINGS, PROBE_EPOCHS, PROBE_FEATURES, fit_miib

PATHOLOGY_WIDTHS = {'uni': 1024, 'uni2-h': 1536}


def likelihood(logits, targets):
    return discrete_nll(logits.double(), targets['label'], targets['censorship'].double(), alpha=.5)


def train_fold(args, device, cohort, input_hashes):
    reference = read_reference(args.survival_reference, cohort)
    edges = dct_bin_edges(*reference['train'], 4)
    train_labels, val_labels = [torch.from_numpy(discretize_labels(reference[split][0], edges))
                                for split in ('train', 'val')]
    val_censor = torch.from_numpy(1 - reference['val'][1])
    scaler = fit_rna_scaler(cohort['train']['rna'], 'clamp')
    train_rna, val_rna = [transform_rna(cohort[split]['rna'], scaler) for split in ('train', 'val')]
    train_bags, val_bags = [[BudgetedPatientBag(bag, args.patches, 'eval', 3)
                            for bag in cohort[split]['bags']] for split in ('train', 'val')]
    training = dict(bags=train_bags, rna=train_rna, label=train_labels,
                    censorship=torch.from_numpy(1 - reference['train'][1]))
    plan = dict(settings=dict(patch_chunk_size=args.patches, n_bins=4, lr=.0005, weight_decay=.0005),
                miib_settings=dict(MIIB_SETTINGS, ssl_epochs=args.ssl_epochs,
                                   complementary_mask=getattr(args, 'complementary_mask', None)),
                inputs=dict(path_dim=train_bags[0].feature_dim, rna_dim=train_rna.shape[1]))

    generator = torch.Generator().manual_seed(3)
    batches = [patient_batches(torch.randperm(len(train_bags), generator=generator), 8, minimum=2)
               for _ in range(max(args.ssl_epochs, args.probe_epochs))]
    probe_batches = batches[:args.probe_epochs]
    torch.manual_seed(args.seed)

    curve = []
    best_point = None
    best_probe = None

    def after_epoch(epoch, logits, checkpoint_state):
        nonlocal best_point, best_probe
        survival = discrete_survival(logits).numpy()
        metrics = parity_metrics(*reference['train'], *reference['val'], survival, edges)
        point = dict(epoch=epoch, c_index=float(metrics['c_index']),
                     nll=float(discrete_nll(logits, val_labels, val_censor, alpha=.5)))
        curve.append(point)
        if best_point is None or point['c_index'] > best_point['c_index']:
            best_point = point
            best_probe = {key: value.detach().to('cpu', copy=True)
                          for key, value in checkpoint_state()['probe_state'].items()}

    print('Training MIIB and the frozen four-CLS survival head', flush=True)
    geometry_weight = getattr(args, 'geometry_weight', 0.)
    guided = getattr(args, 'prognosis_guided', False)
    logits, state, history, ssl, _, _ = fit_miib(
        plan, training, val_bags, val_rna, probe_batches, device, likelihood,
        ssl_schedules=batches[:args.ssl_epochs], after_epoch=after_epoch, prognosis_guided=guided,
        geometry_weight=geometry_weight)

    for group in cohort.values():
        for bag in group['bags']:
            bag.assert_unchanged()
    if (digest(args.manifest) != input_hashes['manifest']
            or digest(args.survival_reference) != input_hashes['survival_reference']):
        raise ValueError('The manifest or survival reference changed during training')

    metrics, survival = evaluate_logits(logits, val_labels, reference, edges)
    result = dict(Harrell_C=float(metrics['c_index']), NLL=float(metrics['validation_nll']),
                  feature_order=PROBE_FEATURES, history=history, validation_history=curve, best_c=best_point)
    save_predictions(args.out / 'four_val_predictions.csv', cohort['val']['ids'], survival)

    checkpoint = args.out / 'checkpoint_last.pt'
    state = dict(**state, rna_scaler=scaler, num_patches=args.patches, bin_edges=edges.tolist(),
                 epoch=args.probe_epochs, validation_point=curve[-1])
    if guided:
        state['stage_one_method'] = 'miib_with_train_dss'
    if geometry_weight:
        state['stage_one_method'] = 'miib_geometry_with_train_dss' if guided else 'miib_geometry'
        state['geometry_weight'] = geometry_weight
    torch.save(state, checkpoint)
    best_checkpoint = args.out / 'checkpoint_best_c.pt'
    torch.save(dict(state, probe_state=best_probe, epoch=best_point['epoch'], validation_point=best_point),
               best_checkpoint)
    report = dict(fold=args.fold_label, endpoint='DSS', pathology_features=args.pathology_features,
                  pathology_width=state['model_kwargs']['width'], train_patients=len(train_bags),
                  validation_patients=len(val_bags), validation_events=int(reference['val'][1].sum()),
                  initialization_seed=args.seed, schedule_seed=3, patient_batch_size=8, patch_budget=args.patches,
                  rna_scaling='clamp', probe_epochs=args.probe_epochs, ssl=ssl,
                  bin_edges=[None, *edges[1:-1].tolist(), None], input_sha256=input_hashes,
                  source_commit=os.environ.get('HISTOOMICS_SOURCE_COMMIT'),
                  device=str(device), torch=str(torch.__version__), checkpoint_sha256=digest(checkpoint),
                  best_checkpoint_sha256=digest(best_checkpoint), results={'four': result})
    if guided or geometry_weight:
        report['stage_one_method'] = state['stage_one_method']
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
    parser.add_argument('--ssl-epochs', type=int, default=MIIB_SETTINGS['ssl_epochs'])
    parser.add_argument('--probe-epochs', type=int, default=PROBE_EPOCHS)
    parser.add_argument('--geometry-weight', type=float, default=0.,
                        help='Optional training-only patient similarity loss on pre-projection CLS (try 1)')
    parser.add_argument('--prognosis-guided', action='store_true',
                        help='Research arm B: add training-fold DSS guidance during MIIB pretraining')
    parser.add_argument('--complementary-mask', type=float, default=None,
                        help='Prototype: fraction of real patches perturbed per view, with the two '
                             'views perturbing complementary sets (default: plain noise on every row)')
    args = parser.parse_args()
    if not 0 <= args.geometry_weight < float('inf'):
        parser.error('Use a nonnegative finite geometry weight')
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
        train_fold(args, device, cohort, input_hashes)
    finally:
        close(cohort)


if __name__ == '__main__':
    main()
