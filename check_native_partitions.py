"""Server-side, read-only fold and concordance check. Export counts only."""
import csv
from collections import Counter
from decimal import Decimal
import hashlib
import json
import math
from pathlib import Path
import sys


ROOT = Path('/data1/decur_runs/UNI2H_W5_native_10C5F_B32_P4096_E60_Every1_01')
SHA = '396aed4a638bfa303139015f6a9f479f92ca55a02849b59ec6852ad380348f45'
CANCERS = 'skcm hnsc lusc luad coadread stad kirc ucec blca brca'.split()


def require(ok, kind):
    if not ok:
        raise ValueError(kind)


def records(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def manual_c(cases, scores):
    # An event precedes a censor at the same observed time. Two tied events
    # are not comparable. A higher risk for the earlier event is concordant.
    points = list(zip(cases, scores, strict=True))
    require(all(math.isfinite(risk) for _, risk in points), 'risk')
    wins = ties = total = 0
    for (t1, e1), r1 in points:
        if not e1:
            continue
        for (t2, e2), r2 in points:
            if t1 > t2 or (t1 == t2 and e2):
                continue
            total += 1
            if abs(r1 - r2) <= 1e-8:
                ties += 1
            elif r1 > r2:
                wins += 1
    require(total > 0, 'comparable')
    return (wins + ties / 2) / total, total


def label(row):
    t, e = Decimal(row['time']), Decimal(row['event'])
    require(t.is_finite() and t >= 0 and e in (0, 1), 'label')
    return t, int(e)


def verify_cohort(cancer, counts, complete):
    folder = ROOT / cancer
    metadata = [json.loads((ROOT.parent / 'UNI2H_5FOLD_INPUTS' / f'{cancer}_fold{k}' /
                            'metadata.json').read_bytes()) for k in range(5)]
    for name in ('clinical_sha256', 'rna_sha256', 'gene_count', 'gene_order_sha256'):
        require(len({m[name] for m in metadata}) == 1, 'cohort-sources')
    patients = {}
    slides = {}
    rna = {}
    gene_files = {}
    check_bytes = complete or '--rna-bytes' in sys.argv
    val_uses = Counter()
    preds = 0
    n_folds = 0
    events = 0
    all_ids = None
    for k in range(5):
        inputs = folder / 'inputs' / f'fold{k}'
        mf = records(inputs / 'manifest.csv')
        ref = records(inputs / 'survival_reference.csv')
        require(len(mf) == len(ref) == sum(counts[k][:2]), 'size')
        ids = set()
        valid = {}
        tr_ev = 0
        for entry, reference in zip(mf, ref, strict=True):
            pid = entry['patient_id']
            part = entry['split']
            require(pid and pid not in ids and reference['patient_id'] == pid, 'unique')
            ids.add(pid)
            require(part in ('train', 'val') and part == reference['split'], 'roles')
            t, e = label(reference)
            tm, em = label(entry)
            require(e == em and math.isclose(float(t), float(tm), rel_tol=2e-7, abs_tol=2e-6), 'endpoint')
            image_paths = tuple(json.loads(entry['wsi_pt']))
            feature = entry['rna_npy']
            require(feature and image_paths and len(set(image_paths)) == len(image_paths), 'inputs')
            # The native source exports a separate .npy for each fold. Its
            # filename is not a cross-fold identity key. Check file contents
            # on final verification and reject paths shared by distinct IDs.
            info = (t, e, image_paths)
            require(patients.setdefault(pid, info) == info, 'identity')
            for path in image_paths:
                require(slides.setdefault(path, pid) == pid, 'shared-slide')
            require(rna.setdefault(feature, pid) == pid, 'shared-RNA')
            if check_bytes:
                with Path(feature).open('rb') as stream:
                    digest = hashlib.file_digest(stream, 'sha256').digest()
                require(gene_files.setdefault(pid, digest) == digest, 'RNA-content')
            if part == 'val':
                valid[pid] = (t, e)
                val_uses[pid] += 1
                events += e
            else:
                tr_ev += e
        require([len(ids)-len(valid), len(valid), tr_ev, sum(e for _,e in valid.values())] == counts[k], 'events')
        if all_ids is None:
            all_ids = ids
        require(all_ids == ids, 'cohort')
        dest = folder / f'fold{k}'
        if not (dest / 'report.json').exists():
            require(not complete, 'incomplete')
            continue
        report = json.loads((dest / 'report.json').read_bytes())
        require(report['key']['bundle'] == SHA and report['key']['cancer'] == cancer
                and report['key']['fold'] == k, 'lineage')
        result = report['result']
        curve = records(dest / 'curve.csv')
        require([int(r['epoch']) for r in curve] == list(range(1, 61)), 'curve')
        best = max(range(60), key=lambda i: Decimal(curve[i]['c_index']))
        require(result['ssl']['selected_epoch'] == best + 1, 'selection')
        for prefix, record, index in [('', result['scores'], best), ('e60_', result['final']['scores'], 59)]:
            outputs = records(dest / (prefix + 'validation.csv'))
            require([r['patient_id'] for r in outputs] == list(valid), 'prediction-set')
            ci, pairs = manual_c(valid.values(), [float(r['risk']) for r in outputs])
            require(pairs == record['pairs'] and ci == record['c'] == float(curve[index]['c_index']), 'direction-or-pairs')
            preds += 1
        n_folds += 1
    require(val_uses == Counter({pid: 1 for pid in all_ids}), 'validation-coverage')
    return all_ids, dict(cancer=cancer, cohort=len(all_ids), events=events,
                         rna_compared=len(gene_files), rna_distinct=len(set(gene_files.values())),
                         folds=n_folds, checked_scores=preds)


def main(complete):
    plan = json.loads((ROOT / 'plan.json').read_bytes())
    require(plan['bundle'] == SHA and set(plan['counts']) == set(CANCERS), 'plan')
    cfg = plan['config']
    require(cfg['endpoint'] == 'DSS' and cfg['arm'] == 'W5' and cfg['split_source'] == 'native'
            and cfg['encoder'] == 'uni2-h' and not cfg['test_evaluated'], 'config')
    seen = set()
    rows = []
    for c in CANCERS:
        ids, row = verify_cohort(c, plan['counts'][c], complete)
        seen.update(ids)
        rows.append(row)
    result = {k:sum(row[k] for row in rows) for k in
              ('cohort', 'events', 'folds', 'checked_scores', 'rna_compared', 'rna_distinct')}
    require(result['cohort'] == 4760 and result['events'] == 1117, 'totals')
    require(result['checked_scores'] == result['folds'] * 2, 'checks')
    require(not complete or result['rna_compared'] == result['cohort'], 'RNA-coverage')
    result['distinct_across_cohorts'] = len(seen)
    result['passed'] = True
    result['cohorts'] = rows
    print(json.dumps(result, separators=(',', ':')))


if __name__ == '__main__':
    try:
        main('--complete' in sys.argv)
    except Exception as exc:
        import traceback
        frames = traceback.extract_tb(exc.__traceback__)
        print('audit failed', type(exc).__name__, [(x.name, x.lineno) for x in frames[-3:]], file=sys.stderr)
        raise SystemExit(1)
