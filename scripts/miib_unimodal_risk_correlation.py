"""Paired risk correlations between the four BLCA fold 0 frozen read-out groups.

A paired rank correlation says whether two groups rank the same 77 validation
patients the same way.  It separates "this read-out carries the same prognosis
signal" from "this read-out carries a different signal".
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


RUN = Path('/data1/decur_runs/MIIB_UNIMODAL_READOUT_FOLD0_20261204')
GROUPS = {
    'A': 'A_raw_rna_linear_head',
    'B': 'B_rna_only_fusion_cls',
    'C': 'C_wsi_only_fusion_cls',
    'D': 'D_joint_fusion_cls',
}


def read_risk(path):
    with path.open(encoding='utf-8', newline='') as handle:
        rows = list(csv.DictReader(handle))
    return ([row['patient_id'] for row in rows],
            np.array([float(row['risk']) for row in rows]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--setting', default='selected_l2')
    args = parser.parse_args()

    risks, ids = {}, None
    for group, folder in GROUPS.items():
        group_ids, group_risk = read_risk(
            RUN / 'groups' / folder / f'val_predictions_{args.setting}.csv')
        if ids is None:
            ids = group_ids
        elif ids != group_ids:
            raise ValueError('The groups do not share the same validation patient order')
        risks[group] = group_risk

    result = {'setting': args.setting, 'patients': len(ids), 'spearman': {}, 'pearson': {}}
    names = sorted(GROUPS)
    for i, left in enumerate(names):
        for right in names[i+1:]:
            key = f'{left}-{right}'
            result['spearman'][key] = float(spearmanr(risks[left], risks[right]).statistic)
            result['pearson'][key] = float(np.corrcoef(risks[left], risks[right])[0, 1])
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
