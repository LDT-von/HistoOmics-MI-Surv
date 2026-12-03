"""Aggregate the multi-cancer five-fold MIIB full-query results.

The multi-cancer queue runs only the MIIB full-query arm, which is the
strongest arm of the five-arm comparison on the validated BLCA fold 0
reference.  The general comparison summary refuses a single arm, because it
compares arms against each other and expects the full set.  This aggregator
reads the per fold MIIB report directly instead, so it reports the same
per epoch validation curve and the same final epoch metrics without
requiring the other arms.

The aggregation averages fold level values with equal weight per fold and
never pools patients, so a fold with a larger validation cohort does not
receive more weight.
"""
import argparse
import csv
import json
from pathlib import Path
import statistics
import sys


def mean_sd(values):
    values = [v for v in values if v is not None]
    if not values:
        return None, None
    if len(values) == 1:
        return float(values[0]), 0.0
    return float(statistics.fmean(values)), float(statistics.stdev(values))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True,
                        help='Run root holding <cancer>_fold<N>/miib_full_query/report.json')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()

    root = Path(args.root)
    reports = sorted(root.glob('*_fold*/miib_full_query/report.json'))
    if not reports:
        print(f'No MIIB fold reports under {root}', file=sys.stderr)
        return 1

    fold_rows = []
    curve_rows = []
    for path in reports:
        report = json.loads(path.read_text(encoding='utf-8'))
        label = path.parent.parent.name
        cancer, _, fold = label.rpartition('_fold')
        curve = report.get('validation_curve') or []
        last = report.get('last_validation') or {}
        # The final validation block names the concordance c_index, while the
        # per epoch curve names the same quantity Harrell_C.
        row = {
            'cancer': cancer,
            'fold': int(fold) if fold.isdigit() else fold,
            'protocol': report.get('protocol'),
            'epochs_completed': report.get('epochs_completed'),
            'last_epoch': report.get('last_epoch'),
            'selection': report.get('selection'),
            'Harrell_C': last.get('c_index'),
            'NLL': last.get('validation_nll'),
            'IPCW_C': last.get('c_index_ipcw'),
            'IBS': last.get('ibs'),
            'AUC': last.get('iauc'),
            'optimizer_steps': report.get('optimizer_steps'),
            'ssl_epochs': (report.get('ssl_pretrain') or {}).get('epochs'),
            'wall_seconds': report.get('wall_seconds'),
            'best_Harrell_C': max((c.get('Harrell_C') for c in curve
                                   if c.get('Harrell_C') is not None), default=None),
            'best_epoch': max(curve, key=lambda c: (c.get('Harrell_C')
                                                     if c.get('Harrell_C') is not None
                                                     else float('-inf')),
                               default={}).get('epoch'),
        }
        fold_rows.append(row)
        for point in curve:
            curve_rows.append({'cancer': cancer, 'fold': row['fold'],
                               'epoch': point.get('epoch'),
                               'Harrell_C': point.get('Harrell_C'),
                               'NLL': point.get('NLL')})

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fold_fields = list(fold_rows[0].keys())
    with out.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fold_fields)
        writer.writeheader()
        writer.writerows(fold_rows)
    curve_path = out.with_name(out.stem + '_curves.csv')
    with curve_path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['cancer', 'fold', 'epoch',
                                                    'Harrell_C', 'NLL'])
        writer.writeheader()
        writer.writerows(curve_rows)

    # Each fold also gets its own summary, so the queue can use it as the
    # marker that the fold is complete and a restart can skip it.
    for path, row in zip(reports, fold_rows):
        fold_summary = path.parent.parent / 'summary.json'
        fold_summary.write_text(json.dumps(
            {'arm': 'miib_full_query', 'fold': row, 'curve': [
                point for point in curve_rows
                if point['cancer'] == row['cancer'] and point['fold'] == row['fold']]},
            indent=1, ensure_ascii=False) + '\n', encoding='utf-8')

    cancers = sorted({row['cancer'] for row in fold_rows})
    per_cancer = []
    for cancer in cancers:
        subset = [row for row in fold_rows if row['cancer'] == cancer]
        c_mean, c_sd = mean_sd([row['Harrell_C'] for row in subset])
        n_mean, n_sd = mean_sd([row['NLL'] for row in subset])
        per_cancer.append({'cancer': cancer, 'folds': len(subset),
                           'Harrell_C_mean': c_mean, 'Harrell_C_sd': c_sd,
                           'NLL_mean': n_mean, 'NLL_sd': n_sd,
                           'Harrell_C_values': [row['Harrell_C'] for row in subset],
                           'NLL_values': [row['NLL'] for row in subset]})

    overall_c, overall_sd = mean_sd([row['Harrell_C'] for row in fold_rows])
    overall_n, overall_nsd = mean_sd([row['NLL'] for row in fold_rows])

    summary = {
        'arm': 'miib_full_query',
        'source_root': str(root.resolve()),
        'selection': f"prespecified final epoch ({fold_rows[0]['epochs_completed']}) per fold",
        'aggregation_note': ('Fold level values are averaged with equal weight per fold; '
                             'patients are never pooled, so a fold with a larger validation '
                             'cohort does not receive more weight. The per fold rows and the '
                             'per epoch curves are kept so any aggregate can be recomputed.'),
        'folds_found': len(fold_rows),
        'per_cancer': per_cancer,
        'overall': {'folds': len(fold_rows),
                    'Harrell_C_mean': overall_c, 'Harrell_C_sd': overall_sd,
                    'NLL_mean': overall_n, 'NLL_sd': overall_nsd},
        'caveats': [
            'The RNA matrices were z-scored upstream over the whole cohort matrix, so the '
            'validation fold contributes to the input statistics. The effect is an input side '
            'transduction leak, it is shared by every arm, and it does not affect the ranking '
            'inside one cancer.',
            'Only the MIIB full-query arm was run for the multi-cancer folds. The ranking '
            'against the other four arms is taken from the validated BLCA fold 0 comparison '
            'and does not hold for the other cohorts.',
            'The pathology input is a single view of the cached UNI v1 features, not a '
            'dual view of two different image transformations.',
            'KIRC, HNSC and SKCM cache exactly 2048 patches per slide while the protocol '
            'budget is 4096, so the shortfall is zero padded.',
        ],
    }
    summary_path = out.with_suffix('.summary.json')
    summary_path.write_text(json.dumps(summary, indent=1, ensure_ascii=False) + '\n',
                            encoding='utf-8')

    print(f'{"cancer":8s} {"folds":>5s} {"C mean":>9s} {"C sd":>8s} '
          f'{"NLL mean":>9s} {"NLL sd":>8s}   folds')
    for row in per_cancer:
        print(f"{row['cancer']:8s} {row['folds']:5d} {row['Harrell_C_mean']:9.6f} "
              f"{row['Harrell_C_sd']:8.6f} {row['NLL_mean']:9.6f} {row['NLL_sd']:8.6f}   "
              f"{[round(v, 4) for v in row['Harrell_C_values']]}")
    print(f"\noverall: {len(fold_rows)} folds  C={overall_c:.6f}±{overall_sd:.6f}  "
          f"NLL={overall_n:.6f}±{overall_nsd:.6f}")
    print(f'wrote {out}, {curve_path} and {summary_path}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
