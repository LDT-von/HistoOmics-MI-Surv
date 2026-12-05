"""Procedure-matched permutation null for the four frozen read-out groups.

The earlier oracle null let the L2 coefficient be picked on the validation
fold, which inflates the null (the null run gets to peek at the answer).  This
script instead uses the L2 coefficient that the real run selected on the
training patients only, so the null and the real result go through the exact
same procedure.

Only the training-fold survival labels are permuted among the fit patients.
The validation labels are never permuted.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from cancer_parity import discrete_nll, discretize_labels
from cancer_pathway_stream import patient_batches
from comparison_fold0 import close, evaluate_logits, load_inputs
from comparison_miib import FullQueryMIIB
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


ARCHIVE_RUN = Path('/data1/decur_runs/ROUTED_FIVE_ARM_CURVES_FOLD0_20261130_154931_rtvT11')
FEATURES = Path('/data1/decur_runs/MIIB_UNIMODAL_READOUT_FOLD0_20261204/frozen_features.pt')
SELECTION = Path('/data1/decur_runs/MIIB_UNIMODAL_READOUT_FOLD0_20261204_GRID8/summary.json')
GROUPS = ('A', 'B', 'C', 'D')


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def train_probe(features, schedules, y, c, l2, plan, device):
    settings = plan['settings']
    probe = nn.Linear(features.shape[1], settings['n_bins']).to(device)
    nn.init.zeros_(probe.weight)
    nn.init.zeros_(probe.bias)
    optimizer = torch.optim.AdamW(probe.parameters(), lr=settings['lr'],
                                  weight_decay=settings['weight_decay'])
    y, c = y.to(device), c.to(device)
    for batches in schedules:
        for indices in batches:
            optimizer.zero_grad(set_to_none=True)
            logits = probe(features[indices.to(device)])
            loss = (discrete_nll(logits, y[indices.to(device)], c[indices.to(device)],
                                 settings['alpha_surv'])
                    + l2 * probe.weight.square().sum())
            if not torch.isfinite(loss):
                raise FloatingPointError('Permutation training produced a nonfinite loss')
            loss.backward()
            optimizer.step()
    return probe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--epochs', type=int, default=35)
    parser.add_argument('--repeats', type=int, default=30)
    args = parser.parse_args()

    plan = read_json(ARCHIVE_RUN / 'plan.json')
    settings = plan['settings']
    selected = {row['group']: row['selected_l2'] for row in read_json(SELECTION)['rows']}
    device = torch.device(args.device)
    torch.manual_seed(settings['seed'])
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    cohort, reference, edges, report, input_hashes = load_inputs(
        plan['manifest'], plan['survival_reference'], plan['reference_run'])
    try:
        cached = torch.load(FEATURES, map_location='cpu', weights_only=True)
        features = cached['features']
        fit_rows = cached['fit_rows']
        generator = torch.Generator().manual_seed(settings['seed'])
        schedules = [patient_batches(torch.randperm(len(fit_rows), generator=generator),
                                     settings['patient_batch_size'], 16)
                     for _ in range(args.epochs)]
        labels = {split: torch.from_numpy(discretize_labels(t, edges))
                  for split, (t, _) in reference.items()}
        y = labels['train'][fit_rows]
        c = torch.as_tensor(1 - reference['train'][1])[fit_rows]

        null_c = {group: [] for group in GROUPS}
        null_nll = {group: [] for group in GROUPS}
        for repeat in range(args.repeats):
            rng = np.random.default_rng(2000 + repeat)
            order = rng.permutation(len(fit_rows))
            for group in GROUPS:
                probe = train_probe(features['train'][group].to(device), schedules,
                                    y[order], c[order], selected[group], plan, device)
                with torch.no_grad():
                    logits = probe(features['val'][group].to(device)).cpu()
                metrics, _ = evaluate_logits(logits, labels['val'], reference, edges)
                null_c[group].append(metrics['c_index'])
                null_nll[group].append(metrics['validation_nll'])
            print(json.dumps({'repeat': repeat,
                              **{g: null_c[g][-1] for g in GROUPS}}), flush=True)

        result = {'repeats': args.repeats,
                  'selected_l2': selected,
                  'note': 'training-fold labels permuted among the fit patients; '
                          'the validation labels are never permuted; the L2 coefficient is the '
                          'one the real run selected on the training patients, so the null and '
                          'the real result follow the identical procedure',
                  'null_c_index': {group: {'values': null_c[group],
                                          'mean': float(np.mean(null_c[group])),
                                          'max': float(np.max(null_c[group]))}
                                   for group in GROUPS},
                  'null_validation_nll': {group: {'mean': float(np.mean(null_nll[group])),
                                                 'max': float(np.max(null_nll[group]))}
                                          for group in GROUPS}}
        args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        print(json.dumps(result['null_c_index'], indent=2), flush=True)
    finally:
        close(cohort)


if __name__ == '__main__':
    main()
