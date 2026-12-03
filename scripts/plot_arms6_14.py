#!/usr/bin/env python3
"""Plot the validation curves of the BLCA fold0 arms 6-14 suite.

Reads the per-epoch JSON lines the suite writes to ``<out>.log`` and draws
one figure per metric (Harrell C-index, patientwise NLL) with one line per
arm.  The archive's ``routed_ru_aux`` and ``miib_full_query`` curves are drawn
as reference lines so the new arms can be read against the published ones.

The figure is written next to the run directory.  It never writes into the
run directory itself.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.ticker import MaxNLocator

ARM_NAMES = {
    6: '6 Fusion CLS',
    7: '7 Synergy CLS',
    8: '8 Both CLS',
    9: '9 Stage-0 R/U + S',
    10: '10 Frozen S + adapters',
    11: '11 Trainable S',
    12: '12 Cut cross-side aux grads',
    13: '13 No MIIB S loss',
    14: '14 Additive readout',
}
ARM_COLORS = {
    6: '#0072B2', 7: '#009E73', 8: '#9467BD', 9: '#999933', 10: '#333333',
    11: '#D55E00', 12: '#CC79A7', 13: '#E69F00', 14: '#56B4E9',
}
ARCHIVE = Path('/data1/decur_runs/ROUTED_FIVE_ARM_CURVES_FOLD0_20261130_154931_rtvT11')


def read_log(path):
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
                continue
            arm, epoch = row.get('arm'), row.get('epoch')
            c, nll = row.get('Harrell_C'), row.get('NLL')
            if arm is None or epoch is None or c is None or nll is None:
                continue
            curves.setdefault(int(arm), {})[int(epoch)] = (float(c), float(nll))
    return curves


def read_archive():
    curves = {}
    csv_path = ARCHIVE / 'summary_curves.csv'
    if not csv_path.exists():
        return curves
    import csv as csv_module
    with csv_path.open(encoding='utf-8', newline='') as handle:
        for row in csv_module.DictReader(handle):
            curves.setdefault(row['model'], {})[int(row['epoch'])] = (float(row['Harrell_C']),
                                                                     float(row['NLL']))
    return curves


def panel(ax, curves, archive, metric, selection, label, arms):
    for arm in arms:
        points = curves.get(arm) or {}
        if not points:
            continue
        epochs = sorted(points)
        values = [points[e][metric] for e in epochs]
        ax.plot(epochs, values, label=ARM_NAMES.get(arm, str(arm)),
                color=ARM_COLORS.get(arm), linewidth=1.9, marker='o', markersize=2.6)
        best = max(epochs, key=lambda e: (points[e][metric], -e)) if metric == 0 else \
            min(epochs, key=lambda e: (points[e][metric], e))
        ax.plot([best], [points[best][metric]], marker='*', markersize=11,
                color=ARM_COLORS.get(arm), zorder=5)
    for name, style in (('routed_ru_aux', (0, (4, 2))), ('miib_full_query', (0, (1, 1.6)))):
        points = archive.get(name)
        if not points:
            continue
        epochs = sorted(points)
        values = [points[e][metric] for e in epochs]
        ax.plot(epochs, values, label=f'archive {name}', linewidth=1.3, linestyle=style,
                color='#888888', alpha=.85)
    ax.set_xlabel('Epoch')
    ax.set_ylabel(label)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=7, integer=True))
    ax.grid(axis='y', alpha=.25)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path, help='Suite output directory')
    parser.add_argument('--arms', default='6,7,8,9,10,11',
                        help='Comma separated arm numbers to draw (default 6,7,8,9,10,11)')
    parser.add_argument('--png', type=Path, help='Output PNG path (default beside the run log)')
    args = parser.parse_args()

    out = args.out.resolve()
    log = out.with_suffix('.log')
    arms = [int(a) for a in args.arms.split(',') if a.strip()]

    curves = read_log(log)
    archive = read_archive()
    if not curves:
        raise SystemExit(f'No per-epoch records in {log}')

    fig = Figure(figsize=(12, 5.6), dpi=150)
    canvas = FigureCanvasAgg(fig)
    axes = fig.subplots(1, 2, sharex=True)
    panel(axes[0], curves, archive, 0, 'highest_C', 'Harrell C-index (higher is better)', arms)
    panel(axes[1], curves, archive, 1, 'lowest_NLL', 'Patientwise NLL (lower is better)', arms)
    axes[0].legend(loc='upper left', fontsize=8, frameon=False)
    axes[1].legend(loc='upper left', fontsize=8, frameon=False)
    fig.suptitle('BLCA fold 0 development validation - arms 6-14, 35 epochs')
    fig.tight_layout(rect=(0, 0, 1, .96))

    png = args.png or out.with_name(out.name + '_curves_arms6_11.png')
    canvas.print_png(str(png))
    print(f'wrote {png}')
    for arm in arms:
        points = curves.get(arm) or {}
        if not points:
            print(f'  arm {arm}: no records')
            continue
        epochs = sorted(points)
        print(f'  arm {arm:>2} ({ARM_NAMES.get(arm)}): {len(epochs)} epochs, '
              f'last epoch {epochs[-1]} C={points[epochs[-1]][0]:.6f} NLL={points[epochs[-1]][1]:.6f}')


if __name__ == '__main__':
    main()
