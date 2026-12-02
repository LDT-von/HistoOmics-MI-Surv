"""Accept or reject the four fifth-arm retrains of BLCA fold 0.

The acceptance has two independent properties.

**Reproducibility.** Two runs with the same initialization seed must agree bit
for bit: the model weights, the survival head weights, the per-epoch losses
and the per-patient predictions.  This is the property that the explicit
float32 attention was introduced for, and it is checked on the artifacts that
the runs actually produced, not on a proxy.

**Seed robustness.** Every run must reach the acceptance threshold on the
Harrell concordance of its **final** epoch.  The final epoch is used because
the protocol selects ``prespecified_last``; picking the best epoch would
introduce a selection over the very quantity that is being checked.

The threshold is a property of this experiment, not of the method.  The
archived permissive-mode run reached 0.702060 and the strict-mode run reached
0.616482 on the same data, so a threshold has to be stated in advance rather
than derived after the fact.

The script reports; it does not delete, retrain or overwrite anything.  Every
run, including the ones below the threshold, is kept and reported separately.

Usage::

    python scripts/check_miib_arm5_retrain.py \
        --root /data1/decur_runs/ARM5_RETRAIN_20261202 --out results/...
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

# The threshold that the four runs must reach on the final epoch.
DEFAULT_THRESHOLD = 0.68

# The runs that are expected, in order.  The two seed-3 runs are the
# reproducibility pair.
EXPECTED_SEEDS = (3, 3, 17, 29)


def digest_tensor(tensor):
    """A stable digest of a tensor's exact bit pattern."""
    import torch
    data = tensor.detach().float().cpu().contiguous().numpy().tobytes()
    return hashlib.sha256(data).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def compare_checkpoints(left, right):
    """Return whether two checkpoints agree bit for bit on every tensor."""
    import torch
    a = torch.load(left, map_location='cpu', weights_only=False)
    b = torch.load(right, map_location='cpu', weights_only=False)
    differences = []
    for section in ('model_state', 'probe_state'):
        if section not in a or section not in b:
            differences.append(f'{section}: missing in one of the two checkpoints')
            continue
        keys_a, keys_b = set(a[section]), set(b[section])
        if keys_a != keys_b:
            differences.append(f'{section}: different parameter sets')
            continue
        for key in sorted(keys_a):
            first, second = a[section][key], b[section][key]
            if not torch.equal(first, second):
                gap = (first.float() - second.float()).abs().max().item()
                differences.append(f'{section}.{key}: max abs difference {gap:.6e}')
    return differences


def compare_predictions(left, right):
    """Return whether two prediction files agree on every patient risk."""
    with Path(left).open(encoding='utf-8', newline='') as handle:
        first = list(csv.DictReader(handle))
    with Path(right).open(encoding='utf-8', newline='') as handle:
        second = list(csv.DictReader(handle))
    if len(first) != len(second):
        return [f'different row counts: {len(first)} and {len(second)}']
    differences = []
    for row_a, row_b in zip(first, second):
        if row_a['patient_id'] != row_b['patient_id']:
            differences.append('the patient order differs')
            break
        if row_a['risk'] != row_b['risk']:
            differences.append(f"risk differs for one patient: {row_a['risk']} and {row_b['risk']}")
            break
    return differences


def compare_histories(left, right):
    """Return whether two per-epoch loss histories agree bit for bit."""
    differences = []
    for section in ('ssl_pretrain', 'history'):
        first = left[section].get('history') if section == 'ssl_pretrain' else left.get('history')
        second = right[section].get('history') if section == 'ssl_pretrain' else right.get('history')
        if first is None or second is None:
            continue
        if len(first) != len(second):
            differences.append(f'{section}: different lengths')
            continue
        for row_a, row_b in zip(first, second):
            for key in row_a:
                if key in row_b and row_a[key] != row_b[key]:
                    differences.append(f"{section} epoch {row_a.get('epoch')}: {key} differs")
    return differences


def collect(root):
    """Read every finished run under the root."""
    runs = []
    for directory in sorted(Path(root).glob('seed*_run*')):
        report = directory / 'report.json'
        if not report.is_file():
            continue
        data = read_json(report)
        runs.append({'directory': directory, 'report': data})
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--threshold', type=float, default=DEFAULT_THRESHOLD)
    args = parser.parse_args()

    runs = collect(args.root)
    if not runs:
        raise SystemExit(f'No finished run found under {args.root}')

    rows = []
    for run in runs:
        report = run['report']
        metrics = report.get('last_validation') or {}
        curve = report.get('validation_curve') or []
        final = curve[-1] if curve else {}
        rows.append({
            'run': run['directory'].name,
            'init_seed': (report.get('settings') or {}).get('init_seed'),
            'protocol_seed': (report.get('settings') or {}).get('seed'),
            'epochs': report.get('epochs_completed'),
            'final_epoch': final.get('epoch'),
            'Harrell_C': metrics.get('c_index'),
            'NLL': metrics.get('validation_nll'),
            'curve_best_C': max((row['Harrell_C'] for row in curve), default=None),
            'meets_threshold': (metrics.get('c_index') is not None
                                and metrics['c_index'] >= args.threshold),
            'deterministic_algorithms': (report.get('runtime') or {}).get('deterministic_algorithms'),
            'plan_sha256': report.get('plan_sha256'),
        })

    # The reproducibility pair is the two runs with the same initialization seed.
    by_seed = {}
    for run in runs:
        by_seed.setdefault((run['report'].get('settings') or {}).get('init_seed'), []).append(run)
    pairs = []
    for seed, group in sorted(by_seed.items(), key=lambda item: (item[0] is None, item[0])):
        if len(group) < 2:
            continue
        first, second = group[0], group[1]
        differences = []
        differences += compare_checkpoints(first['directory'] / 'checkpoint_last.pt',
                                           second['directory'] / 'checkpoint_last.pt')
        differences += compare_predictions(first['directory'] / 'val_predictions_last.csv',
                                           second['directory'] / 'val_predictions_last.csv')
        differences += compare_histories(first['report'], second['report'])
        pairs.append({'init_seed': seed,
                      'runs': [first['directory'].name, second['directory'].name],
                      'bit_identical': not differences,
                      'differences': differences})

    reproducible = all(pair['bit_identical'] for pair in pairs) if pairs else False
    every_run_passes = all(row['meets_threshold'] for row in rows)
    accepted = reproducible and every_run_passes and len(rows) == len(EXPECTED_SEEDS)

    summary = {
        'threshold': args.threshold,
        'threshold_meaning': 'Harrell concordance of the final epoch; the protocol selects '
                             'prespecified_last, so the best epoch is not used.',
        'expected_seeds': list(EXPECTED_SEEDS),
        'runs': rows,
        'reproducibility_pairs': pairs,
        'reproducible': reproducible,
        'every_run_meets_threshold': every_run_passes,
        'accepted': accepted,
        'scope': 'BLCA fold 0 validation concordance on one split. Not an independent test '
                 'estimate and not a multi fold estimate.',
        'interpretation': 'The archived permissive-mode run reached 0.702060 and the strict-mode '
                           'run reached 0.616482 on this same split, so the threshold states a '
                           'level and does not claim to reproduce the archived number.',
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    for row in rows:
        print(f"{row['run']}: init_seed={row['init_seed']} "
              f"final_C={row['Harrell_C']} NLL={row['NLL']} "
              f"passes={row['meets_threshold']}")
    for pair in pairs:
        print(f"pair seed {pair['init_seed']}: bit_identical={pair['bit_identical']}")
    print(f'accepted={accepted}')
    return 0 if accepted else 1


if __name__ == '__main__':
    raise SystemExit(main())
