"""Paired bootstrap for the frozen vs unfrozen-Fusion continuation arms.

The two arms score the same 77 development validation patients, so the
bootstrap resamples patients and recomputes both arms on the same patient set.
The arm's own run-to-run spread (from repeated identical runs) is reported next
to the effect, because that spread is the noise floor the effect has to beat.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sksurv.metrics import concordance_index_censored
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


SURVIVAL_REFERENCE = Path('/data1/decur_runs/PARITY_DCT_FOLD0/survival_reference.csv')
ARMS = ('frozen', 'unfrozen_fusion')


def read_predictions(path):
    with path.open(encoding='utf-8', newline='') as handle:
        rows = list(csv.DictReader(handle))
    return ([row['patient_id'] for row in rows],
            np.array([float(row['risk']) for row in rows]))


def load_reference():
    reference = {}
    with SURVIVAL_REFERENCE.open(encoding='utf-8-sig', newline='') as handle:
        for row in csv.DictReader(handle):
            if row['split'].strip() != 'val':
                continue
            reference[row['patient_id'].strip()] = (float(row['time']), float(row['event']))
    return reference


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--bootstrap', type=int, default=10000)
    parser.add_argument('--seed', type=int, default=20261205)
    args = parser.parse_args()

    summary = json.loads((args.run / 'summary.json').read_text(encoding='utf-8'))
    reference = load_reference()
    repeats = summary['repeats_detail']

    per_repeat = []
    for record in repeats:
        risks, ids = {}, None
        for arm in ARMS:
            arm_ids, arm_risk = read_predictions(
                args.run / f"repeat{record['repeat']}" / arm / 'val_predictions_last.csv')
            if ids is None:
                ids = arm_ids
            elif ids != arm_ids:
                raise ValueError('The arms do not share the same validation patient order')
            risks[arm] = arm_risk
        times = np.array([reference[p][0] for p in ids])
        events = np.array([reference[p][1] for p in ids]).astype(bool)

        def c_index(risk, index):
            mask = events[index]
            if mask.sum() < 2 or (~mask).sum() < 1:
                return None
            return float(concordance_index_censored(mask, times[index], risk[index],
                                                     tied_tol=1e-8)[0])

        point = {arm: c_index(risks[arm], np.arange(len(ids))) for arm in ARMS}
        generator = np.random.default_rng(args.seed + record['repeat'])
        deltas = []
        for _ in range(args.bootstrap):
            index = generator.integers(0, len(ids), len(ids))
            values = {arm: c_index(risks[arm], index) for arm in ARMS}
            if any(value is None for value in values.values()):
                continue
            deltas.append(values['frozen'] - values['unfrozen_fusion'])
        samples = np.array(deltas)
        per_repeat.append({
            'repeat': record['repeat'],
            'frozen_c_index': point['frozen'],
            'unfrozen_c_index': point['unfrozen_fusion'],
            'delta_c_index_frozen_minus_unfrozen': point['frozen'] - point['unfrozen_fusion'],
            'bootstrap_mean': float(samples.mean()),
            'ci95_low': float(np.percentile(samples, 2.5)),
            'ci95_high': float(np.percentile(samples, 97.5)),
            'p_delta_le_zero': float((samples <= 0).mean()),
        })
        print(json.dumps(per_repeat[-1]), flush=True)

    result = {
        'run': str(args.run),
        'attention': summary['attention'],
        'supervised_epochs': summary['supervised_epochs'],
        'patients': 77,
        'bootstrap_resamples': args.bootstrap,
        'per_repeat': per_repeat,
        'frozen_c_index_mean': summary['frozen_c_index_mean'],
        'unfrozen_c_index_mean': summary['unfrozen_c_index_mean'],
        'frozen_c_index_spread': summary['frozen_c_index_spread'],
        'unfrozen_c_index_spread': summary['unfrozen_c_index_spread'],
        'delta_c_index_per_repeat': summary['delta_c_index_per_repeat'],
        'note': 'the frozen arm is the reference; a positive delta means freezing is better. '
                'Compare |delta| against unfrozen_c_index_spread, the arm\'s own run-to-run '
                'noise floor.',
    }
    args.out.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
