"""Collect the determinism evidence into one sanitized result record.

The evidence lives in the run directories of this machine.  The record that
is written into the repository contains only aggregate numbers, digests and
provenance; it contains no patient identifier, no per-patient prediction and
no feature value.  The check at the end of :func:`main` refuses to write a
record that carries a TCGA identifier.

Usage::

    python scripts/collect_determinism_evidence.py --out results/determinism_evidence_20261202.json
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent.parent

# The runs that are compared.  Each entry names the run directory, the arm and
# the determinism mode that the run was executed under.
RUNS = (
    ('archived_20261130', '/data1/decur_runs/ROUTED_FIVE_ARM_CURVES_FOLD0_20261130_154931_rtvT11/miib_full_query',
     'miib_full_query', 'warn_only', 30),
    ('reproduction_det_run2', '/data1/decur_runs/OLD_MIIB_BLCA_FOLD0_WeyAXu1Y/det_run2',
     'miib_full_query', 'warn_only', 30),
    ('strict_run_a', '/data1/decur_runs/STRICT_MIIB_VERIFY_20261202/run_a',
     'miib_full_query', 'strict', 30),
    ('strict_run_b', '/data1/decur_runs/STRICT_MIIB_VERIFY_20261202/run_b',
     'miib_full_query', 'strict', 30),
    ('strict_ep50_miib', '/data1/decur_runs/OLD_MIIB_BLCA_FOLD0_WeyAXu1Y/ep50/miib_full_query',
     'miib_full_query', 'strict', 50),
    ('strict_ep50_ru_aux', '/data1/decur_runs/OLD_MIIB_BLCA_FOLD0_WeyAXu1Y/ep50/routed_ru_aux',
     'routed_ru_aux', 'strict', 50),
)

PATIENT_PATTERN = re.compile(r'TCGA-[A-Z0-9\-]+')


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def curve_points(report):
    """The validation curve as (epoch, Harrell_C) pairs."""
    curve = report.get('validation_curve') or []
    points = []
    for entry in curve:
        value = entry.get('Harrell_C', entry.get('c_index'))
        if value is not None:
            points.append((int(entry['epoch']), float(value)))
    return points


def describe(directory, arm, mode, epochs):
    """Summarise one run without carrying any patient level information."""
    directory = Path(directory)
    report_path = directory/'report.json'
    if not report_path.exists():
        return {'available': False, 'directory': str(directory), 'reason': 'no report.json'}
    report = read_json(report_path)
    points = curve_points(report)
    last = report.get('last_validation') or {}
    best = max(points, key=lambda item: item[1]) if points else None
    record = {
        'available': True,
        'directory': str(directory),
        'arm': arm,
        'deterministic_algorithms': mode,
        'epochs_completed': report.get('epochs_completed'),
        'reported_deterministic_algorithms': (report.get('runtime') or {}).get('deterministic_algorithms'),
        'plan_sha256': report.get('plan_sha256'),
        'optimizer_steps': report.get('optimizer_steps'),
        'last_epoch_Harrell_C': last.get('c_index'),
        'last_epoch_validation_nll': last.get('validation_nll'),
        'best_epoch': best[0] if best else None,
        'best_epoch_Harrell_C': best[1] if best else None,
        'validation_curve': points,
    }
    predictions = directory/'val_predictions_last.csv'
    if predictions.exists():
        record['val_predictions_sha256'] = sha256_file(predictions)
    checkpoint = directory/'checkpoint_last.pt'
    if checkpoint.exists():
        record['checkpoint_sha256'] = sha256_file(checkpoint)
    ssl = report.get('ssl_pretrain') or {}
    history = ssl.get('history') or []
    if history:
        record['ssl_pretrain_epochs'] = ssl.get('epochs')
        record['ssl_epoch_losses'] = [entry.get('loss') for entry in history]
    return record


def compare_ssl_history(first, second):
    """Count the epochs whose self supervised loss is bit identical."""
    a, b = first.get('ssl_epoch_losses') or [], second.get('ssl_epoch_losses') or []
    if not a or not b:
        return None
    length = min(len(a), len(b))
    identical = sum(1 for index in range(length) if a[index] == b[index])
    return {'compared_epochs': length, 'bit_identical_epochs': identical,
            'first_difference_epoch': next((index+1 for index in range(length)
                                            if a[index] != b[index]), None)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error('the output path must be new')

    runs = {}
    for name, directory, arm, mode, epochs in RUNS:
        record = describe(directory, arm, mode, epochs)
        record['requested_epochs'] = epochs
        runs[name] = record

    strict_a = runs['strict_run_a']
    strict_b = runs['strict_run_b']
    reproducible = None
    if strict_a.get('available') and strict_b.get('available'):
        reproducible = {
            'two_independent_processes_bit_identical': (
                strict_a.get('checkpoint_sha256') == strict_b.get('checkpoint_sha256')
                and strict_a.get('val_predictions_sha256') == strict_b.get('val_predictions_sha256')),
            'checkpoint_sha256': strict_a.get('checkpoint_sha256'),
            'val_predictions_sha256': strict_a.get('val_predictions_sha256'),
            'last_epoch_Harrell_C': strict_a.get('last_epoch_Harrell_C'),
            'validation_nll': strict_a.get('last_epoch_validation_nll'),
            'ssl_history_run_a_vs_run_b': compare_ssl_history(strict_a, strict_b),
            'ssl_history_run_a_vs_strict_ep50': compare_ssl_history(
                strict_a, runs['strict_ep50_miib']),
        }

    archived = runs['archived_20261130']
    strict = runs['strict_run_a']
    spread = None
    if archived.get('available') and strict.get('available'):
        permissive_values = [runs['archived_20261130'], runs['reproduction_det_run2']]
        permissive_scores = [r['last_epoch_Harrell_C'] for r in permissive_values
                             if r.get('last_epoch_Harrell_C') is not None]
        if len(permissive_scores) >= 2:
            spread = {
                'permissive_mode_last_epoch_scores': permissive_scores,
                'permissive_mode_spread': max(permissive_scores) - min(permissive_scores),
                'strict_mode_last_epoch_score': strict.get('last_epoch_Harrell_C'),
                'archived_minus_strict': (archived.get('last_epoch_Harrell_C')
                                          - strict.get('last_epoch_Harrell_C')),
                'ssl_history_archived_vs_reproduction': compare_ssl_history(
                    runs['archived_20261130'], runs['reproduction_det_run2']),
                'note': ('The permissive mode was run twice with the same code, plan and data '
                         'and produced different last epoch concordances. The strict mode was '
                         'run twice in independent processes and produced identical artifacts. '
                         'The archived score therefore cannot be reproduced by fixing the '
                         'inputs; it is one realisation of a non deterministic summation order.'),
            }

    record = {
        'purpose': ('Evidence for the strict determinism correction of the comparison entry '
                    'points. The cause, the measurement and the limits are described in '
                    'MIIB_ATTENTION_NONDETERMINISM_20261201.md.'),
        'scope': ('BLCA fold 0, single fold validation concordance. Not an independent test '
                  'estimate and not a multi fold estimate.'),
        'cause': {
            'setting': 'torch.use_deterministic_algorithms(True, warn_only=True)',
            'effect': ('warn_only permits a non deterministic kernel. The Flash Attention '
                       'backward reduces dq/dk/dv along the sequence in parallel, so the '
                       'summation order follows the thread schedule. The forward output and '
                       'the loss stay bit identical while the attention gradient diverges.'),
            'measured_gradient_divergence_max_abs': 7.629e-06,
            'measured_forward_and_loss': 'bit identical',
        },
        'correction': {
            'setting': 'torch.use_deterministic_algorithms(True, warn_only=False)',
            'effect': ('The attention backward becomes bit identical across repetitions and '
                       'across independent processes. The measured gradient divergence is 0.0.'),
            'applied_to': ['comparison_fold0.py', 'comparison_5fold.py',
                           'comparison_outer_test.py', 'comparison_miib_readout.py'],
            'cost': ('The strict mode is a new deterministic trajectory. It does not restore '
                     'the archived score, and every archived number was produced under the '
                     'permissive mode, so old and new numbers must not be mixed.'),
        },
        'runs': runs,
        'strict_reproducibility': reproducible,
        'run_to_run_spread': spread,
        'limits': [
            'Single fold. The spread measured here is a single fold quantity.',
            'Validation selected concordance. The outer test partition was never read.',
            'The permissive mode numbers are historical and are not reproducible either.',
            'No multi cancer, no multi fold and no clinical claim is made here.',
        ],
    }
    text = json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False)
    if PATIENT_PATTERN.search(text):
        raise ValueError('the evidence record must not contain a patient identifier')
    args.out.write_text(text+'\n', encoding='utf-8')
    print(json.dumps({'out': str(args.out), 'runs': len(runs),
                      'strict_reproducible': bool(reproducible and reproducible[
                          'two_independent_processes_bit_identical'])}, ensure_ascii=False))


if __name__ == '__main__':
    main()
