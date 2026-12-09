"""Run paired Fusion/four-CLS comparisons with UNI and UNI2-h on matching DSS folds."""

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys


CANCERS = ('blca', 'kirc', 'luad', 'hnsc', 'skcm')
ENCODERS = ('uni', 'uni2-h')
UNI2_NAMES = ('uni2', 'uni2h', 'uni2-h', 'uni2_h', 'uni_v2')
SUMMARY_FIELDS = ('fold', 'features', 'status', 'fusion_c', 'four_c', 'delta_c',
                  'fusion_nll', 'four_nll', 'delta_nll', 'log')


def remap_manifest(manifest, args, cancer):
    with manifest.open(encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames
        rows = list(reader)
    required = {'patient_id', 'split', 'wsi_pt', 'rna_npy', 'time', 'event'}
    if not fields or not required.issubset(fields) or {row['split'] for row in rows} != {'train', 'val'}:
        raise ValueError(f'{manifest} must contain explicit train and val rows with WSI, RNA and DSS labels')

    original_slides = []
    for row in rows:
        cell = row['wsi_pt'].strip()
        slides = json.loads(cell) if cell.startswith('[') else [cell]
        originals = [(manifest.parent / slide).resolve(strict=True) for slide in slides]
        original_slides.append(originals)
        row['rna_npy'] = str((manifest.parent / row['rna_npy']).resolve(strict=True))

    names = {slide.name for slides in original_slides for slide in slides}
    if args.uni2_dir_template:
        candidates = [Path(args.uni2_dir_template.format(cancer=cancer))]
    else:
        root = args.feature_root / cancer
        candidates = [child / 'pt_files' for child in root.iterdir()
                      if child.name.casefold() in UNI2_NAMES] if root.is_dir() else []
    candidates = sorted({folder.resolve() for folder in candidates if folder.is_dir()})
    complete = [folder for folder in candidates if all((folder / name).is_file() for name in names)]
    if len(complete) != 1:
        checked = ', '.join(f'{folder} ({sum((folder / name).is_file() for name in names)}/{len(names)} slides)'
                            for folder in candidates) or 'no candidate directory found'
        raise ValueError(f'{cancer}: expected one UNI2-h folder with matching .pt slide names. '
                         f'Checked {checked}. Set --uni2-dir-template to the correct location.')

    source = complete[0]
    for row, originals in zip(rows, original_slides):
        replacements = [(source / slide.name).resolve() for slide in originals]
        if any(replacement.samefile(original) for replacement, original in zip(replacements, originals)):
            raise ValueError(f'{cancer}: the UNI2-h folder points to an original UNI slide file')
        row['wsi_pt'] = json.dumps([str(slide) for slide in replacements])
    print(f'{cancer} fold {args.fold}: {len(rows)} patients, {len(names)} matching slides, UNI2-h at {source}',
          flush=True)
    return fields, rows


def run_job(args, label, encoder, manifest, reference):
    destination = args.out / label / encoder
    log_path = args.out / f'{label}_{encoder}.log'
    command = [sys.executable, '-B', '-u', str(Path(__file__).with_name('compare_blca_readouts.py')),
               '--manifest', str(manifest), '--survival-reference', str(reference),
               '--fold-label', label, '--pathology-features', encoder,
               '--device', args.device, '--seed', str(args.seed), '--out', str(destination),
               '--patches', '4096', '--ssl-epochs', '15', '--probe-epochs', '15']
    print(f'Running {label} {encoder}. Log: {log_path}', flush=True)
    with log_path.open('x', encoding='utf-8') as log:
        process = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
    row = dict(fold=label, features=encoder, log=log_path.name)
    if process.returncode:
        print(f'{label} {encoder} failed with exit code {process.returncode}. See {log_path}', file=sys.stderr,
              flush=True)
        return dict(row, status=f'failed ({process.returncode})')
    report = json.loads((destination / 'report.json').read_text(encoding='utf-8'))
    fusion, four = (report['results'][readout] for readout in ('fusion', 'four'))
    delta = report['four_minus_fusion']
    return dict(row, status='complete', fusion_c=fusion['Harrell_C'], four_c=four['Harrell_C'],
                delta_c=delta['Harrell_C'], fusion_nll=fusion['NLL'], four_nll=four['NLL'], delta_nll=delta['NLL'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fold', type=int, choices=range(5), default=0)
    parser.add_argument('--cancers', nargs='+', choices=CANCERS, default=CANCERS)
    parser.add_argument('--input-root', type=Path, default=Path('/data1/decur_runs/MULTICANCER_5FOLD_INPUTS'))
    parser.add_argument('--feature-root', type=Path, default=Path('/data/CPathPatchFeature'))
    parser.add_argument('--uni2-dir-template', help='Exact UNI2-h .pt directory with {cancer} expanded per job')
    parser.add_argument('--prepare-only', action='store_true', help='Check paths and slide coverage before training')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--seed', type=int, default=3)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    args.out = (args.out or Path('/data1/decur_runs') /
                f'HISTOOMICS_UNI_UNI2H_FOLD{args.fold}_{datetime.now():%Y%m%d_%H%M%S}').resolve()
    jobs = {}
    errors = []
    for cancer in dict.fromkeys(args.cancers):
        label = f'{cancer}_fold{args.fold}'
        source = args.input_root / label
        try:
            manifest = (source / 'manifest.csv').resolve(strict=True)
            reference = (source / 'survival_reference.csv').resolve(strict=True)
            fields, rows = remap_manifest(manifest, args, cancer)
        except (OSError, ValueError, KeyError) as error:
            errors.append(str(error))
            continue
        jobs[label] = (manifest, reference, fields, rows)
    if errors:
        parser.error('\n'.join(errors))
    if args.prepare_only:
        return 0

    args.out.mkdir(parents=True, exist_ok=False)
    summary = args.out / 'summary.csv'
    print(f'Summary: {summary}', flush=True)
    failed = False
    with summary.open('x', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        for label, (manifest, reference, fields, rows) in jobs.items():
            alternative = args.out / label / 'uni2-h_manifest.csv'
            alternative.parent.mkdir()
            with alternative.open('x', encoding='utf-8', newline='') as target:
                manifest_writer = csv.DictWriter(target, fieldnames=fields)
                manifest_writer.writeheader()
                manifest_writer.writerows(rows)
            for encoder, selected in zip(ENCODERS, (manifest, alternative)):
                result = run_job(args, label, encoder, selected, reference)
                writer.writerow(result)
                handle.flush()
                failed = failed or result['status'] != 'complete'
    return int(failed)


if __name__ == '__main__':
    sys.exit(main())
