#!/usr/bin/env python3
"""Monitor the BLCA fold0 arms 6-14 suite: per-arm progress, extrema and contrasts.

The suite prints one JSON object per supervised epoch to ``<out>.log``.  This
script reads that log, keeps the trajectory of every arm, and prints the same
things the final report will contain:

  * how many of the 35 epochs each arm has finished,
  * the latest C-index and NLL,
  * the highest C and the lowest NLL so far, each with its epoch,
  * the contrasts the study is designed around, as soon as both sides exist.

It also picks up the published artefacts (``summary_curves.csv``,
``score_extrema.csv``, ``arm10_scores.csv``, ``summary.json``) once the suite
has written them, so the final numbers can be read back from the run
directory without re-deriving anything.

The script is read-only.  It never writes to the run directory.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

EPOCHS = 35
ARM_ORDER = (10, 6, 7, 8, 9, 11, 12, 13, 14)
ARM_NAMES = {
    6: 'Fusion CLS',
    7: 'Synergy CLS',
    8: 'Both CLS',
    9: 'Stage-0 R/U + S',
    10: 'Frozen S + adapters',
    11: 'Trainable S',
    12: 'Cut cross-side aux grads',
    13: 'No MIIB S loss',
    14: 'Additive readout',
}
# The contrasts the study is designed around: (arm, reference, what it answers).
CONTRASTS = (
    (11, 10, 'unfreeze the Synergy block'),
    (11, 12, 'the two cross-side auxiliary gradients'),
    (11, 13, 'the MIIB Synergy objective'),
    (11, 14, 'joint vs additive risk correction'),
)
FROZEN_RU = {'Harrell_C': 0.6711568938193344, 'NLL': 1.9370309114456177}


def read_log(path):
    """Return {arm: [(epoch, C, NLL), ...]} from a possibly incomplete log."""
    curves = {}
    if not path.exists():
        return curves
    with path.open(encoding='utf-8', errors='replace') as handle:
        for line in handle:
            line = line.strip()
            if not line.startswith('{'):
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue  # A partially flushed final line.
            arm, epoch = row.get('arm'), row.get('epoch')
            c, nll = row.get('Harrell_C'), row.get('NLL')
            if arm is None or epoch is None or c is None or nll is None:
                continue
            curves.setdefault(int(arm), []).append((int(epoch), float(c), float(nll)))
    for arm in curves:
        curves[arm].sort()
    return curves


def extrema(points):
    """Highest C and lowest NLL, earliest epoch wins an exact tie."""
    if not points:
        return None, None
    highest_c = max(points, key=lambda p: (p[1], -p[0]))
    lowest_nll = min(points, key=lambda p: (p[2], p[0]))
    return highest_c, lowest_nll


def fmt(value, width=9, digits=6):
    return f'{value:>{width}.{digits}f}'


def print_progress(curves):
    print(f'{"arm":>4}  {"name":<26} {"done":>6}  {"latest C":>9} {"latest NLL":>10}  '
          f'{"highest C":>9} {"@":>3}  {"lowest NLL":>10} {"@":>3}')
    print('-' * 100)
    for arm in ARM_ORDER:
        points = curves.get(arm, [])
        name = ARM_NAMES.get(arm, '?')
        if not points:
            print(f'{arm:>4}  {name:<26} {"":>6}  {"":>9} {"":>10}  {"":>9} {"":>3}  '
                  f'{"":>10} {"":>3}   (not started)')
            continue
        epoch, c, nll = points[-1]
        high_c, low_nll = extrema(points)
        print(f'{arm:>4}  {name:<26} {len(points):>3}/{EPOCHS}  {fmt(c)} {fmt(nll, 10)}  '
              f'{fmt(high_c[1])} {high_c[0]:>3}  {fmt(low_nll[2], 10)} {low_nll[0]:>3}')


def print_contrasts(curves):
    print()
    print('Contrasts at the final epoch (C is higher better, NLL lower better):')
    print(f'{"contrast":<16} {"dC":>11} {"dNLL":>11}   what it answers')
    print('-' * 100)
    for arm, reference, question in CONTRASTS:
        a, b = curves.get(arm, []), curves.get(reference, [])
        if not a or not b:
            print(f'{f"{arm} vs {reference}":<16} {"":>11} {"":>11}   pending '
                  f'(arm {arm}: {len(a)}, arm {reference}: {len(b)})')
            continue
        # Compare at the epoch both arms have reached.
        epoch = min(a[-1][0], b[-1][0])
        a_point = next(p for p in a if p[0] == epoch)
        b_point = next(p for p in b if p[0] == epoch)
        print(f'{f"{arm} vs {reference}":<16} {fmt(a_point[1] - b_point[1], 11)} '
              f'{fmt(a_point[2] - b_point[2], 11)}   {question} (epoch {epoch})')

    frozen = curves.get(10, [])
    if frozen:
        epoch, c, nll = frozen[-1]
        print()
        print(f'Arm 10 vs its frozen routed_ru_aux base (archive epoch 30: '
              f'C={FROZEN_RU["Harrell_C"]:.6f}, NLL={FROZEN_RU["NLL"]:.6f}):')
        print(f'  arm 10 at epoch {epoch}: C={c:.6f}  NLL={nll:.6f}')
        print(f'  delta: dC={c - FROZEN_RU["Harrell_C"]:+.6f}  '
              f'dNLL={nll - FROZEN_RU["NLL"]:+.6f}')


def print_artifacts(out):
    """Show the published tables once the suite has written them."""
    summary = out / 'summary.json'
    curves_csv = out / 'summary_curves.csv'
    extrema_csv = out / 'score_extrema.csv'
    arm10_csv = out / 'arm10_scores.csv'
    if not summary.exists():
        return
    print()
    print('Published artefacts:')
    for path in (curves_csv, extrema_csv, arm10_csv, summary):
        if path.exists():
            print(f'  {path.name:<22} {path.stat().st_size:>9} bytes')
    if curves_csv.exists():
        with curves_csv.open(encoding='utf-8', newline='') as handle:
            rows = list(csv.DictReader(handle))
        print(f'  summary_curves.csv holds {len(rows)} data rows '
              f'(expected {EPOCHS * len(ARM_ORDER)})')
        per_arm = {}
        for row in rows:
            per_arm[row['model']] = per_arm.get(row['model'], 0) + 1
        for model, count in per_arm.items():
            print(f'    {model:<34} {count} rows')
    if extrema_csv.exists():
        print()
        print('Score extrema:')
        with extrema_csv.open(encoding='utf-8', newline='') as handle:
            rows = list(csv.DictReader(handle))
        print(f'  {"arm":>4}  {"point":<12} {"epoch":>5} {"Harrell_C":>10} {"NLL":>12}')
        for row in rows:
            print(f'  {row["arm"]:>4}  {row["point"]:<12} {row["epoch"]:>5} '
                  f'{fmt(float(row["Harrell_C"]), 10)} {fmt(float(row["NLL"]), 12)}')
    data = json.loads(summary.read_text(encoding='utf-8'))
    focus = data.get('focus_arm10') or {}
    if focus:
        print()
        print('Arm 10 against the frozen complete routed_ru_aux base:')
        print(f'  frozen base : C={focus["frozen_ru_reference"]["Harrell_C"]:.6f}  '
              f'NLL={focus["frozen_ru_reference"]["NLL"]:.6f}')
        print(f'  arm 10 last : C={focus["last"]["Harrell_C"]:.6f}  '
              f'NLL={focus["last"]["NLL"]:.6f}')
        print(f'  delta       : dC={focus["delta_Harrell_C"]:+.6f}  '
              f'dNLL={focus["delta_NLL"]:+.6f}')
    if data.get('comparisons'):
        print()
        print('Report contrasts:')
        for row in data['comparisons']:
            print(f'  arm {row["arm"]} vs {row["reference"]}: '
                  f'dC={row["delta_Harrell_C"]:+.6f}  dNLL={row["delta_NLL"]:+.6f}  '
                  f'({row["factor"]})')


def alive(pid):
    if pid is None:
        return None
    try:
        os.kill(pid, 0)
    except (OSError, ProcessLookupError):
        return False
    return True


def find_suite_pid():
    """Locate the running suite process, so the liveness column works without --pid."""
    for entry in Path('/proc').iterdir():
        if not entry.name.isdigit():
            continue
        try:
            cmdline = (entry / 'cmdline').read_bytes().decode('utf-8', 'replace')
        except OSError:
            continue
        if 'comparison_ru_miib_suite.py' in cmdline:
            return int(entry.name)
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('out', type=Path, help='Suite output directory (the .log sits beside it)')
    parser.add_argument('--follow', action='store_true', help='Keep refreshing until the suite exits')
    parser.add_argument('--interval', type=float, default=30.0, help='Seconds between refreshes')
    parser.add_argument('--pid', type=int, help='Suite process id, to report whether it is alive')
    args = parser.parse_args()

    out = args.out.resolve()
    log = out.with_suffix('.log')
    if not log.exists() and not out.exists():
        parser.error(f'No run directory or log at {out}')

    pid = args.pid if args.pid is not None else find_suite_pid()

    while True:
        curves = read_log(log)
        finished = sum(1 for points in curves.values() if len(points) >= EPOCHS)
        total = sum(len(points) for points in curves.values())
        running = alive(pid)
        state = 'running' if running else ('finished' if finished == len(ARM_ORDER) else 'not running')
        print(f'== {out.name} | {state} | {total}/{EPOCHS * len(ARM_ORDER)} epoch records '
              f'| {finished}/{len(ARM_ORDER)} arms complete | {time.strftime("%H:%M:%S")}')
        print()
        print_progress(curves)
        print_contrasts(curves)
        print_artifacts(out)
        if not args.follow:
            return 0
        print()
        print(f'Refreshing every {args.interval:.0f}s. Ctrl-C to stop.')
        sys.stdout.flush()
        try:
            time.sleep(args.interval)
        except KeyboardInterrupt:
            return 0


if __name__ == '__main__':
    raise SystemExit(main())
