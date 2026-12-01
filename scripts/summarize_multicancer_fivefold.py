"""Aggregate the multi-cancer five-fold routed comparison.

Reads every completed fold summary under a run root and reports, per cancer
and per arm, the mean and standard deviation of the fold-level Harrell C and
the patientwise NLL, together with the number of folds that contributed.

The aggregation is deliberately simple: it averages fold-level values and
never pools patients, so a fold with more validation patients does not get
more weight.  The per-fold rows stay in the output so any aggregate can be
recomputed from them.
"""
import argparse
import csv
import json
from pathlib import Path
import statistics
import sys

ARMS = ('routed_ru_nll', 'routed_ru_aux', 'routed_s_nll', 'routed_s_miib',
        'miib_full_query')


def mean_sd(values):
    if not values:
        return None, None
    if len(values) == 1:
        return float(values[0]), 0.0
    return float(statistics.fmean(values)), float(statistics.stdev(values))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True,
                        help='Run root holding <cancer>_fold<N>/summary.json')
    parser.add_argument('--out', required=True)
    parser.add_argument('--cancers', nargs='*', default=None)
    args = parser.parse_args()

    root = Path(args.root)
    summaries = sorted(root.glob('*_fold*/summary.json'))
    if not summaries:
        print(f'No fold summaries under {root}', file=sys.stderr)
        return 1

    rows = []
    for path in summaries:
        summary = json.loads(path.read_text(encoding='utf-8'))
        fold = summary.get('fold')
        cancer = summary.get('cancer') or path.parent.name.rsplit('_fold', 1)[0]
        for row in summary.get('rows', []):
            rows.append({'cancer': cancer, 'fold': fold,
                         'model': row['model'], 'selection': row.get('selection'),
                         'epoch': row.get('epoch'),
                         'Harrell_C': row.get('Harrell_C'), 'NLL': row.get('NLL'),
                         'IPCW_C': row.get('IPCW_C'),
                         'optimizer_steps': row.get('optimizer_steps')})

    if not rows:
        print('No arm rows in the fold summaries', file=sys.stderr)
        return 1

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fields = ['cancer', 'fold', 'model', 'selection', 'epoch', 'Harrell_C', 'NLL',
              'IPCW_C', 'optimizer_steps']
    with out.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    cancers = args.cancers or sorted({r['cancer'] for r in rows})
    table = []
    for cancer in cancers:
        for arm in ARMS:
            subset = [r for r in rows if r['cancer'] == cancer and r['model'] == arm]
            if not subset:
                continue
            c_mean, c_sd = mean_sd([r['Harrell_C'] for r in subset
                                     if r['Harrell_C'] is not None])
            n_mean, n_sd = mean_sd([r['NLL'] for r in subset if r['NLL'] is not None])
            table.append({'cancer': cancer, 'model': arm, 'folds': len(subset),
                          'Harrell_C_mean': c_mean, 'Harrell_C_sd': c_sd,
                          'NLL_mean': n_mean, 'NLL_sd': n_sd,
                          'Harrell_C_values': [r['Harrell_C'] for r in subset],
                          'NLL_values': [r['NLL'] for r in subset]})

    summary = {'source_root': str(root.resolve()),
               'selection': 'prespecified last epoch per fold',
               'aggregation_note': ('Fold-level values are averaged with equal weight per fold; '
                                    'patients are never pooled, so a fold with a larger '
                                    'validation cohort does not receive more weight.'),
               'folds_found': len(summaries),
               'arms': list(ARMS),
               'per_cancer': table}
    summary_path = out.with_suffix('.summary.json')
    summary_path.write_text(json.dumps(summary, indent=1, ensure_ascii=False) + '\n',
                            encoding='utf-8')

    print(f'{"cancer":8s} {"arm":18s} {"folds":>5s} {"C mean":>9s} {"C sd":>8s} '
          f'{"NLL mean":>9s} {"NLL sd":>8s}')
    for row in table:
        print(f"{row['cancer']:8s} {row['model']:18s} {row['folds']:5d} "
              f"{row['Harrell_C_mean']:9.6f} {row['Harrell_C_sd']:8.6f} "
              f"{row['NLL_mean']:9.6f} {row['NLL_sd']:8.6f}")
    print(f'\nwrote {out} and {summary_path}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
