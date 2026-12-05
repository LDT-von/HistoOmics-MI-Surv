"""Paired bootstrap over the four BLCA fold 0 frozen read-out groups.

The comparison is paired: the same 77 validation patients are scored by every
group, so the bootstrap resamples patients (not predictions) and each resample
recomputes every group on the same patient set.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sksurv.metrics import concordance_index_censored
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


RUN = Path('/data1/decur_runs/MIIB_UNIMODAL_READOUT_FOLD0_20261204')
GROUPS = {
    'A': 'A_raw_rna_linear_head',
    'B': 'B_rna_only_fusion_cls',
    'C': 'C_wsi_only_fusion_cls',
    'D': 'D_joint_fusion_cls',
}
PAIRS = (('A', 'B'), ('B', 'D'), ('C', 'D'))


def read_predictions(path):
    with path.open(encoding='utf-8', newline='') as handle:
        rows = list(csv.DictReader(handle))
    return ([row['patient_id'] for row in rows],
            np.array([float(row['risk']) for row in rows]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--setting', default='selected_l2')
    parser.add_argument('--bootstrap', type=int, default=10000)
    parser.add_argument('--seed', type=int, default=20261204)
    args = parser.parse_args()

    survival_reference = Path('/data1/decur_runs/PARITY_DCT_FOLD0/survival_reference.csv')
    reference = {}
    with survival_reference.open(encoding='utf-8-sig', newline='') as handle:
        for row in csv.DictReader(handle):
            if row['split'].strip() != 'val':
                continue
            reference[row['patient_id'].strip()] = (float(row['time']), float(row['event']))

    risks, ids = {}, None
    for group, folder in GROUPS.items():
        group_ids, group_risk = read_predictions(
            RUN / 'groups' / folder / f'val_predictions_{args.setting}.csv')
        if ids is None:
            ids = group_ids
        elif ids != group_ids:
            raise ValueError('The groups do not share the same validation patient order')
        risks[group] = group_risk
    times = np.array([reference[p][0] for p in ids])
    events = np.array([reference[p][1] for p in ids]).astype(bool)

    def c_index(risk, index):
        mask = events[index]
        if mask.sum() < 2 or (~mask).sum() < 1:
            return None
        value = concordance_index_censored(mask, times[index], risk[index], tied_tol=1e-8)[0]
        return float(value)

    point = {group: c_index(risks[group], np.arange(len(ids))) for group in GROUPS}

    generator = np.random.default_rng(args.seed)
    deltas = {pair: [] for pair in PAIRS}
    counts = {pair: 0 for pair in PAIRS}
    for _ in range(args.bootstrap):
        index = generator.integers(0, len(ids), len(ids))
        values = {group: c_index(risks[group], index) for group in GROUPS}
        if any(value is None for value in values.values()):
            continue
        for pair in PAIRS:
            deltas[pair].append(values[pair[0]] - values[pair[1]])
            counts[pair] += 1

    result = {
        'setting': args.setting,
        'patients': len(ids),
        'bootstrap_resamples': args.bootstrap,
        'valid_resamples': {f'{a}-{b}': counts[(a, b)] for a, b in PAIRS},
        'point_estimates': point,
        'paired_deltas': {},
    }
    for pair in PAIRS:
        samples = np.array(deltas[pair])
        left, right = pair
        delta = point[left] - point[right]
        result['paired_deltas'][f'{left}-{right}'] = {
            'delta_c_index': delta,
            'bootstrap_mean': float(samples.mean()),
            'ci95_low': float(np.percentile(samples, 2.5)),
            'ci95_high': float(np.percentile(samples, 97.5)),
            'p_delta_le_zero': float((samples <= 0).mean()),
            'fraction_delta_gt_zero': float((samples > 0).mean()),
        }
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
