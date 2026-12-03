"""Live view of the multi-cancer five-fold queue.

Prints the per fold progress and, for any fold that has already produced a
summary, the per arm scores.  The reference run writes one JSON line per
epoch, so the epoch count is read from there.  The five arms report their
per epoch validation metrics in their own logs, so a running arm shows its
latest epoch as well.

This script only reads files.  It never starts, stops or alters a run.
"""
import argparse
import json
from pathlib import Path
import re
import sys

ARMS = ('routed_ru_nll', 'routed_ru_aux', 'routed_s_nll', 'routed_s_miib',
        'miib_full_query')

def read_json_lines(path):
    rows = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding='utf-8', errors='replace').splitlines():
        line = line.strip()
        if line.startswith('{') and line.endswith('}'):
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def reference_progress(run_dir):
    rows = read_json_lines(run_dir / 'reference.log')
    if not rows:
        return None
    latest = rows[-1]
    return {'stage': 'reference', 'epochs': len(rows),
            'epoch': latest.get('epoch'), 'c_index': latest.get('c_index'),
            'nll': latest.get('validation_nll')}


def arm_progress(run_dir, arm):
    rows = read_json_lines(run_dir / f'{arm}.log')
    if not rows:
        return None
    validated = [row for row in rows if 'Harrell_C' in row]
    if not validated:
        return None
    latest = validated[-1]
    best = max(validated, key=lambda row: row.get('Harrell_C'))
    return {'stage': arm, 'epoch': latest.get('epoch'),
            'c_index': latest.get('Harrell_C'),
            'nll': latest.get('NLL'),
            'best_c': best.get('Harrell_C'),
            'best_epoch': best.get('epoch'),
            'epochs_done': len(validated)}


def miib_stage_progress(run_dir):
    """Report how far the MIIB arm got in its self-supervised phase.

    The two budgets are read from the fold's own plan, because the
    supervised budget is a plan property and the self-supervised budget
    lives in the plan's MIIB settings.  They are not the same number and
    neither is hard coded here.
    """
    plan_path = run_dir / 'plan.json'
    ssl_budget = probe_budget = None
    if plan_path.exists():
        try:
            plan = json.loads(plan_path.read_text(encoding='utf-8'))
            ssl_budget = (plan.get('miib_settings') or {}).get('ssl_epochs')
            probe_budget = plan.get('settings', {}).get('epochs')
        except (OSError, json.JSONDecodeError):
            pass
    rows = read_json_lines(run_dir / 'miib_full_query.log')
    ssl = [row for row in rows if row.get('stage') == 'miib_ssl']
    probe = [row for row in rows if row.get('stage') == 'miib_probe']
    if not ssl:
        return None
    parts = []
    if ssl:
        parts.append(f"SSL {len(ssl)}/{ssl_budget}" if ssl_budget else f"SSL {len(ssl)}")
    if probe:
        parts.append(f"probe {len(probe)}/{probe_budget}" if probe_budget else f"probe {len(probe)}")
    return ' '.join(parts)


def summarize(run_dir):
    path = run_dir / 'summary.json'
    if not path.exists():
        return None
    summary = json.loads(path.read_text(encoding='utf-8'))
    if summary.get('arm') == 'miib_full_query':
        fold = summary.get('fold') or {}
        return {'miib_full_query': {
            'last': {'Harrell_C': fold.get('Harrell_C'), 'NLL': fold.get('NLL'),
                     'epoch': fold.get('last_epoch')},
            'best': {'Harrell_C': fold.get('best_Harrell_C'),
                     'epoch': fold.get('best_epoch')}}}
    out = {}
    for row in summary.get('rows', []):
        out.setdefault(row['model'], {})[row.get('selection', 'last')] = {
            'Harrell_C': row.get('Harrell_C'), 'NLL': row.get('NLL'),
            'epoch': row.get('epoch')}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', default='/data1/decur_runs/MULTICANCER_5FOLD_RUNS')
    parser.add_argument('--all', action='store_true',
                        help='List every fold, including the ones not started yet.')
    args = parser.parse_args()

    root = Path(args.root)
    queue = root / 'logs' / 'queue.log'
    if queue.exists():
        print('=== queue ===')
        for line in queue.read_text(encoding='utf-8').splitlines()[-12:]:
            print(' ', line)
        print()

    fold_dirs = sorted(root.glob('*_fold*'))
    completed = 0
    for run_dir in fold_dirs:
        if not run_dir.is_dir():
            continue
        reference = reference_progress(run_dir)
        summary = summarize(run_dir)
        if summary:
            completed += 1
            print(f'=== {run_dir.name}  COMPLETE ===')
            for arm, selections in summary.items():
                best = selections.get('best', {})
                last = selections.get('last', {})
                print(f'  {arm:18s} best C={best.get("Harrell_C")} '
                      f'(ep{best.get("epoch")})  last C={last.get("Harrell_C")} '
                      f'(ep{last.get("epoch")})')
            print()
            continue
        if reference is None:
            if args.all:
                print(f'=== {run_dir.name}  not started ===')
            continue
        print(f'=== {run_dir.name}  running ===')
        print(f"  reference: epoch {reference['epoch']}/30  "
              f"C={reference['c_index']}  NLL={reference['nll']}")
        for arm in ARMS:
            progress = arm_progress(run_dir, arm)
            if progress:
                print(f"  {arm:18s} epoch {progress['epoch']}/30  "
                      f"C={progress['c_index']:.4f}  NLL={progress['nll']:.4f}  "
                      f"best={progress['best_c']:.4f}@ep{progress['best_epoch']}")
        miib_stage = miib_stage_progress(run_dir)
        if miib_stage:
            print(f"  miib stage: {miib_stage}")
        print()

    print(f'complete folds: {completed}/{len(fold_dirs)}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
