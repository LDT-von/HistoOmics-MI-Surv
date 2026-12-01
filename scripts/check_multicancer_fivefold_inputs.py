"""Pre-flight check for the multi-cancer five-fold inputs.

Every fold manifest is loaded through the real comparison loader, without
training anything.  The check confirms that each cohort and fold yields
unique patient identifiers per split, disjoint train and validation sets,
consistent RNA and patch feature dimensions, and at least one event in
each split.  A fold that cannot be loaded is reported as a failure rather
than being allowed to fail later inside a training job.
"""
import argparse
from pathlib import Path
import sys
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import comparison_fold0 as compare


def check_fold(manifest_path):
    cohort = compare.load_stream_manifest(manifest_path, 'single_view',
                                          include_test=False)
    problems = []
    for split in ('train', 'val'):
        if split not in cohort:
            problems.append(f'missing split {split}')
            continue
        data = cohort[split]
        ids = list(data['ids'])
        if len(ids) != len(set(ids)):
            problems.append(f'{split} has duplicate patient identifiers')
        if int(data['event'].sum()) < 1:
            problems.append(f'{split} has no events')
        if not ids:
            problems.append(f'{split} is empty')
    if 'train' in cohort and 'val' in cohort:
        overlap = set(cohort['train']['ids']) & set(cohort['val']['ids'])
        if overlap:
            problems.append(f'{len(overlap)} patients appear in both splits')
    if 'train' in cohort and 'val' in cohort:
        if cohort['train']['rna'].shape[1] != cohort['val']['rna'].shape[1]:
            problems.append('train and val RNA dimensions differ')
        if cohort['train']['bags'][0].feature_dim != cohort['val']['bags'][0].feature_dim:
            problems.append('train and val patch feature dimensions differ')
    return cohort, problems


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', required=True,
                        help='Directory holding <cancer>_fold<N>/manifest.csv')
    parser.add_argument('--report', default=None)
    args = parser.parse_args()

    root = Path(args.inputs)
    manifests = sorted(root.glob('*_fold*/manifest.csv'))
    if not manifests:
        print(f'No fold manifests under {root}', file=sys.stderr)
        return 1

    results = []
    failures = 0
    for manifest in manifests:
        label = manifest.parent.name
        try:
            cohort, problems = check_fold(manifest)
        except Exception:
            problems = ['load failed']
            traceback.print_exc()
            cohort = {}
        status = 'ok' if not problems else 'FAILED'
        if problems:
            failures += 1
        if 'train' in cohort and 'val' in cohort:
            detail = (f"train={len(cohort['train']['ids'])} "
                      f"val={len(cohort['val']['ids'])} "
                      f"events={int(cohort['train']['event'].sum())}/"
                      f"{int(cohort['val']['event'].sum())}")
        else:
            detail = 'not loaded'
        print(f'{label:16s} {status:7s} {detail}')
        for problem in problems:
            print(f'{"":16s}   - {problem}')
        results.append({'fold': label, 'status': status, 'problems': problems,
                        'train_patients': len(cohort.get('train', {}).get('ids', [])),
                        'val_patients': len(cohort.get('val', {}).get('ids', []))})

    print(f'\n{len(manifests) - failures}/{len(manifests)} folds load cleanly')
    if args.report:
        import json
        report = Path(args.report)
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(json.dumps({'inputs_root': str(root.resolve()),
                                      'folds_checked': len(manifests),
                                      'failures': failures,
                                      'results': results}, indent=1) + '\n',
                          encoding='utf-8')
        print(f'wrote {report}')
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
