"""Build the parity inputs: reference splits, reference endpoint, ordered RNA.

The script reads the reference split table, the reference clinical table and
the reference RNA matrix, then writes the explicit patient manifest that the
streaming trainer consumes.  It reproduces the reference rules:

* the split membership is taken verbatim from the reference split CSV;
* the endpoint is the reference disease-specific survival column and the
  event indicator is ``1 - censorship``;
* the RNA vector keeps the row order of the RNA matrix, because the pathway
  tokenizer indexes that order;
* no validation or test outcome influences any fitted quantity here.

A metadata file records the hash of every source file and the exact counts.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def build(clinical_csv, split_csv, rna_csv, feature_dir, out_dir, endpoint='dss',
          split_columns=('train', 'val'), feature_suffix='.pt',
          drop_patients_without_features=False, exclude_patients=()):
    out = Path(out_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f'{out} already exists and is not empty')
    (out / 'rna').mkdir(parents=True, exist_ok=True)
    clinical = pd.read_csv(clinical_csv)
    rna = pd.read_csv(rna_csv, index_col=0)
    split = pd.read_csv(split_csv)
    missing_columns = set(split_columns) - set(split.columns)
    if missing_columns:
        raise ValueError(f'Split file is missing columns {sorted(missing_columns)}')
    label_column = f'survival_months_{endpoint}'
    censor_column = f'censorship_{endpoint}'
    for column in (label_column, censor_column):
        if column not in clinical.columns:
            raise ValueError(f'Clinical table is missing {column}')
    # The patient key is called "patient_id" in some cohort tables and "case
    # id" in others, and a few tables carry a "patient_id" column that is
    # entirely empty.  The split files and the RNA matrix both key on the
    # case identifier, so the key is resolved from "case id" whenever the
    # declared "patient_id" column is absent or empty.  The chosen source is
    # recorded in the metadata so the provenance is explicit.
    if 'patient_id' not in clinical.columns:
        patient_key_source = 'case id'
    elif clinical['patient_id'].isna().all() or not clinical['patient_id'].astype(str).str.strip().ne('').any():
        patient_key_source = 'case id'
    else:
        patient_key_source = 'patient_id'
    if patient_key_source == 'case id' and 'case id' not in clinical.columns:
        raise ValueError('Clinical table has neither a usable patient_id nor a case id column')
    clinical['patient_id'] = clinical[patient_key_source].astype(str)
    if clinical['patient_id'].str.strip().eq('').any():
        raise ValueError('Clinical table contains an empty patient identifier')
    genes = list(rna.index.astype(str))
    patients = rna.columns.astype(str)

    # Some reference split tables store the validation cohort padded to the
    # width of the training column, so the same patient appears several times
    # in the validation column while the cohort itself is unchanged.  The
    # repeated entries are collapsed to one per patient, preserving the
    # original order, and the number of collapsed duplicates is recorded so
    # the padding is visible in the metadata instead of silent.
    groups = {}
    padded_duplicates = {}
    for name in split_columns:
        members = [p for p in split[name].dropna().astype(str)]
        unique = list(dict.fromkeys(members))
        padded_duplicates[name] = len(members) - len(unique)
        groups[name] = unique
    overlap = set()
    names = list(groups)
    for i, first in enumerate(names):
        for second in names[i+1:]:
            overlap |= set(groups[first]) & set(groups[second])
    if overlap:
        raise ValueError(f'Split columns overlap on {len(overlap)} patients')
    # The reference clinical table is reduced by dropping rows with a missing
    # label or censor flag, so a patient without an outcome never enters a
    # cohort.  The same reduction is applied here and recorded below.
    clinical = clinical.dropna(subset=[label_column, censor_column, 'wsi'])
    clinical = clinical.drop_duplicates(subset=['case id'], keep='first')
    known = set(clinical['patient_id'].astype(str))
    # A patient can be excluded on purpose, for example when a cached patch
    # feature file exists but cannot be read because the archive is truncated.
    # Such a patient is removed from every split, exactly like a patient
    # without features, and the exclusion is recorded so the reason stays
    # visible in the metadata instead of being silent.
    excluded = {str(patient).strip() for patient in exclude_patients
                if str(patient).strip()}
    present_exclusions = sorted(excluded & known)
    absent_exclusions = sorted(excluded - known)
    if absent_exclusions:
        raise ValueError(f'Excluded patients are not in the clinical table: {absent_exclusions}')
    if excluded:
        known -= excluded
    # A patient can lack the cached patch features for every slide they own.
    # Such a patient cannot enter a multimodal cohort at all, because there is
    # no pathology input to pair with the RNA.  The default keeps the original
    # fail-loud behaviour; the multi-cancer driver opts into dropping them and
    # records exactly which patients were dropped and why.
    missing_features = {}
    if drop_patients_without_features:
        still_known = set()
        for patient in known:
            slides = [s.strip().removesuffix('.svs')
                      for s in str(clinical.loc[clinical['patient_id'].astype(str) == patient, 'wsi'].iloc[0]).split(',')
                      if s.strip()]
            absent = [s for s in slides
                      if not (Path(feature_dir) / f'{s}{feature_suffix}').is_file()]
            if absent:
                missing_features[patient] = absent
                continue
            still_known.add(patient)
        known = still_known
    dropped = {name: [p for p in members if p not in known]
               for name, members in groups.items()}
    groups = {name: [p for p in members if p in known] for name, members in groups.items()}
    for name, members in groups.items():
        if not members:
            raise ValueError(f'The {name} split is empty after the label reduction')

    rows = []
    stats = {name: {'patients': 0, 'slides': 0, 'events': 0} for name in split_columns}
    for name, members in groups.items():
        for patient in members:
            if patient not in clinical['patient_id'].astype(str).values:
                raise ValueError(f'{patient} is not in the clinical table')
            if patient not in patients:
                raise ValueError(f'{patient} has no RNA vector')
            time = float(clinical.loc[clinical['patient_id'].astype(str) == patient, label_column].iloc[0])
            censored = float(clinical.loc[clinical['patient_id'].astype(str) == patient, censor_column].iloc[0])
            if not np.isfinite(time) or time < 0:
                raise ValueError(f'{patient} has an invalid follow-up time')
            event = 1 - int(censored)
            slides = [s.strip().removesuffix('.svs')
                      for s in str(clinical.loc[clinical['patient_id'].astype(str) == patient, 'wsi'].iloc[0]).split(',')
                      if s.strip()]
            if not slides:
                raise ValueError(f'{patient} has no slides')
            paths = []
            for slide in slides:
                source = Path(feature_dir) / f'{slide}{feature_suffix}'
                if not source.is_file():
                    raise FileNotFoundError(source)
                paths.append(str(source))
            vector = rna[patient].to_numpy(dtype=np.float32)
            if not np.isfinite(vector).all():
                raise ValueError(f'{patient} RNA is not finite')
            np.save(out / 'rna' / f'{patient}.npy', vector)
            rows.append({'patient_id': patient, 'split': name,
                         'wsi_pt': json.dumps(paths), 'rna_npy': f'rna/{patient}.npy',
                         'time': f'{time:.6f}', 'event': event,
                         'time_exact': repr(float(time))})
            stats[name]['patients'] += 1
            stats[name]['slides'] += len(slides)
            stats[name]['events'] += event

    manifest = out / 'manifest.csv'
    with manifest.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=['patient_id', 'split', 'wsi_pt',
                                                    'rna_npy', 'time', 'event'],
                                extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    # The reference pipeline fits the survival bins and the censoring
    # distribution on the clinical values at double precision, while the
    # model input is a float32 tensor.  Keeping the double-precision values
    # in a separate file preserves that distinction exactly.
    reference = out / 'survival_reference.csv'
    with reference.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['patient_id', 'split', 'time', 'event'])
        for row in rows:
            writer.writerow([row['patient_id'], row['split'],
                             row['time_exact'], int(row['event'])])
    genes_file = out / 'genes.txt'
    genes_file.write_text('\n'.join(genes)+'\n', encoding='utf-8')

    metadata = {
        'purpose': 'reference-protocol parity inputs for a like-for-like comparison',
        'endpoint': f'{endpoint.upper()} (disease-specific survival)',
        'event_definition': f'event = 1 - censorship_{endpoint}',
        'clinical_source': str(Path(clinical_csv).resolve()),
        'clinical_sha256': sha256_file(clinical_csv),
        'split_source': str(Path(split_csv).resolve()),
        'split_sha256': sha256_file(split_csv),
        'split_columns': list(split_columns),
        'split_padded_duplicate_entries': {name: count for name, count
                                            in padded_duplicates.items() if count},
        'split_padding_note': ('Reference split tables may pad the validation column to the '
                                'width of the training column. The repeated entries are collapsed '
                                'to one per patient in the original order; the cohort itself is '
                                'unchanged.'),
        'patient_key_source': patient_key_source,
        'patient_key_note': ('The patient key is read from "patient_id" when that column is '
                              'present and non-empty, otherwise from "case id". The split files '
                              'and the RNA matrix both key on the case identifier.'),
        'patients_dropped_for_missing_labels': {name: len(values)
                                                 for name, values in dropped.items() if values},
        'patients_dropped_for_missing_features': {
            'count': len(missing_features),
            'patients': {patient: slides for patient, slides in sorted(missing_features.items())},
            'note': ('These patients have clinical outcomes and RNA but no cached patch '
                     'features for their slides, so they cannot enter a multimodal cohort. '
                     'They are dropped from every split and are not counted as censored.'),
        },
        'patients_excluded_by_request': {
            'count': len(present_exclusions),
            'patients': present_exclusions,
            'note': ('These patients were excluded on purpose by the caller, for example '
                     'because a cached patch feature file exists but cannot be read. '
                     'They are removed from every split and are not counted as censored.'),
        },
        'rna_source': str(Path(rna_csv).resolve()),
        'rna_sha256': sha256_file(rna_csv),
        'gene_count': len(genes),
        'gene_order_file': 'genes.txt',
        'gene_order_sha256': sha256_file(genes_file),
        'feature_source': str(Path(feature_dir).resolve()),
        'feature_note': 'external patch features; encoder provenance is unverified',
        'manifest': str(manifest.resolve()),
        'manifest_sha256': sha256_file(manifest),
        'survival_reference': str(reference.resolve()),
        'survival_reference_sha256': sha256_file(reference),
        'survival_reference_note': ('double-precision clinical follow-up times and event '
                                   'indicators, used for the bin edges, the censoring '
                                   'reference and the metric time grid'),
        'counts': stats,
    }
    (out / 'metadata.json').write_text(json.dumps(metadata, indent=2, ensure_ascii=False),
                                        encoding='utf-8')
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--clinical', required=True)
    parser.add_argument('--split', required=True)
    parser.add_argument('--rna', required=True)
    parser.add_argument('--feature-dir', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--endpoint', default='dss', choices=['dss', 'os', 'pfs', 'dfs'])
    parser.add_argument('--split-columns', nargs='+', default=['train', 'val'])
    parser.add_argument('--feature-suffix', default='.pt')
    parser.add_argument('--drop-patients-without-features', action='store_true',
                        help='Drop patients whose cached patch features are absent instead of '
                             'failing. The dropped patients and their missing slides are '
                             'recorded in the metadata.')
    parser.add_argument('--exclude-patients', nargs='*', default=[],
                        help='Patient identifiers to remove from every split on purpose, for '
                             'example when a cached patch feature file exists but cannot be '
                             'read. The excluded patients are recorded in the metadata.')
    args = parser.parse_args()
    metadata = build(args.clinical, args.split, args.rna, args.feature_dir, args.out,
                     args.endpoint, tuple(args.split_columns), args.feature_suffix,
                     args.drop_patients_without_features, tuple(args.exclude_patients))
    print(json.dumps(metadata, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
