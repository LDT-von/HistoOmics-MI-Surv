"""Plot the fifth arm validation curves of BLCA fold 0.

The point of the figure is to compare the four trajectories that this fold
produced, because they differ in kind and not only in value.

The archived permissive run reached 0.702060 on the final epoch and held
its curve on a plateau between 0.700 and 0.722 from epoch 2 onwards.  The
strict mode run and the explicit float32 run do not have that shape: their
curves oscillate inside a band roughly 0.05 wide.  A plateau and an
oscillation are different behaviours of the same configuration, so a single
number per curve hides the difference that matters.

The horizontal line is the acceptance threshold.  The marker on each curve
is the final epoch, because the protocol selects ``prespecified_last``; the
maximum of each curve is also marked, and it is marked separately because a
maximum over thirty validation epochs is a selection over the quantity
under test.

Usage::

    python scripts/plot_miib_arm5_curves.py --out results/...
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# The trajectories that are compared.  Each entry is a label, the run
# directory and a short note about what produced it.
TRAJECTORIES = (
    ('archived permissive (0.702060)',
     '/data1/decur_runs/ROUTED_FIVE_ARM_CURVES_FOLD0_20261130_154931_rtvT11/miib_full_query',
     'warn_only, Flash Attention'),
    ('archived permissive queue (0.659271)',
     '/data1/decur_runs/MULTICANCER_5FOLD_RUNS/blca_fold0/miib_full_query',
     'warn_only, Flash Attention'),
    ('strict mode (0.616482)',
     '/data1/decur_runs/STRICT_MIIB_VERIFY_20261202/run_a',
     'warn_only=False, Flash Attention'),
    ('explicit float32, init seed 3 (0.659271)',
     '/data1/decur_runs/ARM5_RETRAIN_20261202/seed3_run1',
     'warn_only=False, explicit float32 attention'),
    ('explicit float32, init seed 17 (0.593502)',
     '/data1/decur_runs/ARM5_RETRAIN_20261202/seed17_run3',
     'warn_only=False, explicit float32 attention'),
    ('explicit float32, init seed 29 (0.572900)',
     '/data1/decur_runs/ARM5_RETRAIN_20261202/seed29_run4',
     'warn_only=False, explicit float32 attention'),
)

COLORS = ('#2E5C8A', '#7A9BB8', '#8A8A8A', '#B5341F', '#D4703A', '#E0A030')


def read_curve(directory):
    report = Path(directory) / 'report.json'
    if not report.is_file():
        return None
    data = json.loads(report.read_text(encoding='utf-8'))
    curve = data.get('validation_curve')
    if not curve:
        return None
    return ([row['epoch'] for row in curve],
            [row['Harrell_C'] for row in curve],
            [row['NLL'] for row in curve])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--threshold', type=float, default=0.68)
    args = parser.parse_args()

    figure, (left, right) = plt.subplots(1, 2, figsize=(15, 6), sharey=True)

    for (label, directory, note), color in zip(TRAJECTORIES, COLORS):
        curves = read_curve(directory)
        if curves is None:
            print(f'skipped, no report: {directory}')
            continue
        epochs, concordance, nll = curves
        for axis, values, title in ((left, concordance, 'Harrell C'),
                                    (right, nll, 'validation NLL')):
            axis.plot(epochs, values, marker='o', markersize=3.5, linewidth=1.4,
                      color=color, label=label)
            final = values[-1]
            axis.plot([epochs[-1]], [final], marker='*', markersize=17,
                      color=color, zorder=5)
            best_index = max(range(len(values)), key=lambda i: values[i])
            if title == 'Harrell C':
                axis.plot([epochs[best_index]], [values[best_index]], marker='o',
                          markersize=9, markerfacecolor='none', markeredgewidth=2,
                          color=color, zorder=5)
        print(f'{label}: final={concordance[-1]:.6f} '
              f'best_ep={epochs[max(range(len(concordance)), key=lambda i: concordance[i])]} '
              f'best={max(concordance):.6f}')

    for axis in (left, right):
        axis.set_xlabel('epoch')
        axis.grid(alpha=.3)
    left.set_ylabel('Harrell C')
    right.set_ylabel('validation NLL')
    left.axhline(args.threshold, color='#B5341F', linestyle='--', linewidth=1.2,
                 alpha=.7, label=f'threshold {args.threshold}')
    left.set_title('BLCA fold 0, fifth arm: Harrell C per epoch')
    right.set_title('BLCA fold 0, fifth arm: validation NLL per epoch')
    left.legend(fontsize=8, loc='lower right')
    figure.suptitle('Fifth arm validation trajectories. Star marks the final epoch '
                    '(prespecified_last); the ring marks the best epoch, which is a '
                    'selection over the quantity under test.', fontsize=10)
    figure.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.out, dpi=150)
    print(f'wrote {args.out}')


if __name__ == '__main__':
    main()
