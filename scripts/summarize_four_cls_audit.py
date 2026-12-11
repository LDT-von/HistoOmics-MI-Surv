"""Summarize the 15 UNI audits at SSL epoch 20, keeping the matched epoch-15 BLCA run separate."""

import argparse
import json
import math
import re
from pathlib import Path
from statistics import mean


CANCERS = ('blca', 'brca', 'coadread')
ARMS = ('original', 'train_mean_centered', 'raw_with_train_bias', 'centered_with_train_bias')


def load_records(directory):
    records = {}
    expected = {(c, f, 20) for c in CANCERS for f in range(5)} | {('blca', 0, 15)}
    for path in sorted(directory.glob('*.json')):
        record = json.loads(path.read_text(encoding='utf-8-sig'))
        match = re.fullmatch(r'(blca|brca|coadread)[_ /-]+fold[_ -]?([0-4])', record['fold'].lower())
        if not match or record['pathology_features'] != 'uni':
            raise ValueError(f'{path}: expected an explicit UNI cancer and fold label')
        key = (match[1], int(match[2]), record['ssl_epochs'])
        if key not in expected or key in records:
            raise ValueError(f'{path}: unexpected or duplicate cancer/fold/SSL budget {key}')
        for arm in ARMS:
            curve = record[arm]
            if [row['epoch'] for row in curve] != list(range(1, 16)):
                raise ValueError(f'{path}: missing or unordered head epochs for {arm}')
            if not all(math.isfinite(row['val'][m]) for row in curve for m in ('c_index', 'nll')):
                raise ValueError(f'{path}: invalid validation metric for {arm}')
        records[key] = record
    if expected != records.keys():
        raise ValueError(f'Missing records: {sorted(expected - records.keys())}')
    fingerprints = {r['input_sha256']['cohort_input'] for key, r in records.items() if key[2] == 20}
    if len(fingerprints) != 15:
        raise ValueError('Expected 15 distinct ordered cohorts for the 20-epoch runs')
    return records


def wins(deltas):
    return f"{sum(d > 0 for d in deltas)}/{sum(d == 0 for d in deltas)}/{sum(d < 0 for d in deltas)}"


def summarize(records):
    print('UNI, SSL 20, head epoch 15. Delta = arm minus original. W/T/L = better/equal/worse.')
    print('cancer  arm                      folds  mean_C  mean_NLL   delta_C  delta_NLL  C_W/T/L  NLL_W/T/L')
    for cancer in CANCERS:
        folds = [records[cancer, f, 20] for f in range(5)]
        for arm in ARMS:
            vals = [r[arm][-1]['val'] for r in folds]
            refs = [r['original'][-1]['val'] for r in folds]
            dc = [v['c_index'] - ref['c_index'] for v, ref in zip(vals, refs)]
            dn = [v['nll'] - ref['nll'] for v, ref in zip(vals, refs)]
            print(f"{cancer:8}{arm:25} 5   {mean(v['c_index'] for v in vals):.5f}   "
                  f"{mean(v['nll'] for v in vals):.5f}  {mean(dc):+.5f}   {mean(dn):+.5f}   "
                  f"{wins(dc):8} {wins([-d for d in dn])}")

    print('\nUNI, SSL 20, original head. Fixed-epoch five-fold means.')
    for cancer in CANCERS:
        for epoch in (1, 5, 10, 14, 15):
            vals = [records[cancer, f, 20]['original'][epoch - 1]['val'] for f in range(5)]
            print(f"{cancer:8} e{epoch:2}   C {mean(v['c_index'] for v in vals):.5f}"
                  f"   NLL {mean(v['nll'] for v in vals):.5f}")

    old, new = records['blca', 0, 15], records['blca', 0, 20]
    print('\nBLCA fold 0 only. Input hash matches for SSL 15 versus 20:',
          {name: value == new['input_sha256'][name] for name, value in old['input_sha256'].items()})
    for arm in ARMS:
        a, b = [r[arm][-1]['val'] for r in (old, new)]
        print(f"{arm:25} SSL15 {a['c_index']:.5f}/{a['nll']:.5f}   SSL20 {b['c_index']:.5f}/{b['nll']:.5f}")
    print('\nReconstruction only: SSL20 five BLCA folds plus SSL15 fold 0 (6 runs).')
    six = [records['blca', f, 20] for f in range(5)] + [old]
    print('original: C', round(mean(r['original'][-1]['val']['c_index'] for r in six), 5),
          'NLL', round(mean(r['original'][-1]['val']['nll'] for r in six), 5))

    print('\nPeak-to-last diagnostic, SSL20 only. Each pair = validation C/NLL.')
    print('cancer fold epoch    early head       last head       early mean + last deviations    last mean + early deviations')
    for cancer in CANCERS:
        for f in range(5):
            r = records[cancer, f, 20]
            swap = r['descriptive_peak_to_last_swap']
            if swap is None:
                print(f'{cancer:8} {f}    no stored swap')
                continue
            e = swap['earlier_epoch']
            values = [r['original'][e - 1]['val'], r['original'][-1]['val'],
                      swap['early_mean_last_deviation'], swap['last_mean_early_deviation']]
            print(f"{cancer:8} {f}    {e:2}       " + "       ".join(f"{v['c_index']:.5f}/{v['nll']:.5f}" for v in values))
    print('\nMaximum original replay survival error:', max(r['replay_max_survival_error'] for r in records.values()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('json_directory', type=Path)
    summarize(load_records(parser.parse_args().json_directory))
