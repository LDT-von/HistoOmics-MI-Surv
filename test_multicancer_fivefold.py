"""Contract tests for the multi-cancer five-fold inputs and protocol identity.

These tests are synthetic: they build small temporary manifests, split tables
and RNA matrices and check the builder's behaviour, so no patient data and no
GPU are required.
"""
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import comparison_fold0 as compare

REPO = Path(compare.__file__).parent
BUILDER = REPO / 'scripts' / 'build_parity_manifest.py'


def write_split(path, train, val):
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(['train', 'val'])
        for index in range(max(len(train), len(val))):
            writer.writerow([train[index] if index < len(train) else '',
                              val[index] if index < len(val) else ''])


def write_clinical(path, ids, key='case id', extra=''):
    fields = [key, 'survival_months_dss', 'censorship_dss', 'wsi']
    if extra:
        fields.insert(0, extra)
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        for index, ident in enumerate(ids):
            row = [ident, 10.0 + index, 0, f'{ident}-01Z-00-DX1.slide']
            if extra:
                row.insert(0, '')
            writer.writerow(row)


def write_rna(path, ids):
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow([''] + list(ids))
        for gene in ('G1', 'G2'):
            writer.writerow([gene] + [0.5] * len(ids))


def make_features(directory, ids):
    directory.mkdir(parents=True, exist_ok=True)
    for ident in ids:
        (directory / f'{ident}-01Z-00-DX1.slide.pt').write_bytes(b'x')


class MultiCancerManifestTest(unittest.TestCase):
    def build(self, root, *, clinical_key='case id', clinical_extra='',
              train=('P1', 'P2'), val=('P3',), feature_ids=None):
        ids = list(train) + list(val)
        feature_ids = feature_ids if feature_ids is not None else ids
        clinical = root / 'clinical.csv'
        split = root / 'split.csv'
        rna = root / 'rna.csv'
        features = root / 'features'
        write_clinical(clinical, ids, key=clinical_key, extra=clinical_extra)
        write_split(split, list(train), list(val))
        write_rna(rna, ids)
        make_features(features, feature_ids)
        out = root / 'out'
        subprocess.run([sys.executable, str(BUILDER),
                        '--clinical', str(clinical), '--split', str(split),
                        '--rna', str(rna), '--feature-dir', str(features),
                        '--out', str(out)], check=True, capture_output=True)
        return out

    def test_case_id_is_used_when_patient_id_is_absent(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = self.build(Path(tmp))
            meta = json.loads((out / 'metadata.json').read_text(encoding='utf-8'))
            self.assertEqual(meta['patient_key_source'], 'case id')
            manifest = list(csv.DictReader((out / 'manifest.csv').open(encoding='utf-8')))
            self.assertEqual([r['patient_id'] for r in manifest], ['P1', 'P2', 'P3'])

    def test_empty_patient_id_column_falls_back_to_case_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = self.build(Path(tmp), clinical_key='case id', clinical_extra='patient_id')
            meta = json.loads((out / 'metadata.json').read_text(encoding='utf-8'))
            self.assertEqual(meta['patient_key_source'], 'case id')
            manifest = list(csv.DictReader((out / 'manifest.csv').open(encoding='utf-8')))
            self.assertEqual(len(manifest), 3)

    def test_populated_patient_id_column_is_preferred(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ids = ['P1', 'P2', 'P3']
            clinical = root / 'clinical.csv'
            split = root / 'split.csv'
            rna = root / 'rna.csv'
            features = root / 'features'
            with clinical.open('w', encoding='utf-8', newline='') as handle:
                writer = csv.writer(handle)
                writer.writerow(['patient_id', 'case id', 'survival_months_dss',
                                 'censorship_dss', 'wsi'])
                for index, ident in enumerate(ids):
                    writer.writerow([ident, ident, 10.0 + index, 0,
                                     f'{ident}-01Z-00-DX1.slide'])
            write_split(split, ['P1', 'P2'], ['P3'])
            write_rna(rna, ids)
            make_features(features, ids)
            out = root / 'out'
            subprocess.run([sys.executable, str(BUILDER),
                            '--clinical', str(clinical), '--split', str(split),
                            '--rna', str(rna), '--feature-dir', str(features),
                            '--out', str(out)], check=True, capture_output=True)
            meta = json.loads((out / 'metadata.json').read_text(encoding='utf-8'))
            self.assertEqual(meta['patient_key_source'], 'patient_id')

    def test_padded_validation_column_is_collapsed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clinical = root / 'clinical.csv'
            split = root / 'split.csv'
            rna = root / 'rna.csv'
            features = root / 'features'
            ids = ['P1', 'P2', 'P3', 'P4', 'P5', 'P6']
            write_clinical(clinical, ids)
            # The validation cohort is padded to the width of the training
            # column, so P5 and P6 are each repeated in the val column.
            write_split(split, ['P1', 'P2', 'P3', 'P4'], ['P5', 'P6', 'P5', 'P6'])
            write_rna(rna, ids)
            make_features(features, ids)
            out = root / 'out'
            subprocess.run([sys.executable, str(BUILDER),
                            '--clinical', str(clinical), '--split', str(split),
                            '--rna', str(rna), '--feature-dir', str(features),
                            '--out', str(out)], check=True, capture_output=True)
            meta = json.loads((out / 'metadata.json').read_text(encoding='utf-8'))
            self.assertEqual(meta['split_padded_duplicate_entries'], {'val': 2})
            manifest = list(csv.DictReader((out / 'manifest.csv').open(encoding='utf-8')))
            self.assertEqual(len(manifest), 6)
            self.assertEqual(len({r['patient_id'] for r in manifest}), 6)

    def test_missing_features_fail_loudly_by_default(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clinical = root / 'clinical.csv'
            split = root / 'split.csv'
            rna = root / 'rna.csv'
            features = root / 'features'
            ids = ['P1', 'P2', 'P3']
            write_clinical(clinical, ids)
            write_split(split, ['P1', 'P2'], ['P3'])
            write_rna(rna, ids)
            make_features(features, ['P1', 'P2'])  # P3 has no features
            out = root / 'out'
            result = subprocess.run([sys.executable, str(BUILDER),
                                      '--clinical', str(clinical), '--split', str(split),
                                      '--rna', str(rna), '--feature-dir', str(features),
                                      '--out', str(out)], capture_output=True)
            self.assertNotEqual(result.returncode, 0)

    def test_missing_features_are_dropped_when_requested(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clinical = root / 'clinical.csv'
            split = root / 'split.csv'
            rna = root / 'rna.csv'
            features = root / 'features'
            ids = ['P1', 'P2', 'P3', 'P4']
            write_clinical(clinical, ids)
            write_split(split, ['P1', 'P2'], ['P3', 'P4'])
            write_rna(rna, ids)
            # P4 has no cached features; P3 keeps the validation split usable.
            make_features(features, ['P1', 'P2', 'P3'])
            out = root / 'out'
            subprocess.run([sys.executable, str(BUILDER),
                            '--clinical', str(clinical), '--split', str(split),
                            '--rna', str(rna), '--feature-dir', str(features),
                            '--out', str(out), '--drop-patients-without-features'],
                           check=True, capture_output=True)
            meta = json.loads((out / 'metadata.json').read_text(encoding='utf-8'))
            self.assertEqual(meta['patients_dropped_for_missing_features']['count'], 1)
            manifest = list(csv.DictReader((out / 'manifest.csv').open(encoding='utf-8')))
            self.assertEqual([r['patient_id'] for r in manifest], ['P1', 'P2', 'P3'])

    def test_excluded_patient_is_removed_and_recorded(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clinical = root / 'clinical.csv'
            split = root / 'split.csv'
            rna = root / 'rna.csv'
            features = root / 'features'
            ids = ['P1', 'P2', 'P3']
            write_clinical(clinical, ids)
            write_split(split, ['P1', 'P2'], ['P3'])
            write_rna(rna, ids)
            make_features(features, ids)
            out = root / 'out'
            subprocess.run([sys.executable, str(BUILDER),
                            '--clinical', str(clinical), '--split', str(split),
                            '--rna', str(rna), '--feature-dir', str(features),
                            '--out', str(out), '--exclude-patients', 'P2'],
                           check=True, capture_output=True)
            meta = json.loads((out / 'metadata.json').read_text(encoding='utf-8'))
            self.assertEqual(meta['patients_excluded_by_request']['patients'], ['P2'])
            manifest = list(csv.DictReader((out / 'manifest.csv').open(encoding='utf-8')))
            self.assertEqual([r['patient_id'] for r in manifest], ['P1', 'P3'])

    def test_excluding_an_unknown_patient_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clinical = root / 'clinical.csv'
            split = root / 'split.csv'
            rna = root / 'rna.csv'
            features = root / 'features'
            ids = ['P1', 'P2', 'P3']
            write_clinical(clinical, ids)
            write_split(split, ['P1', 'P2'], ['P3'])
            write_rna(rna, ids)
            make_features(features, ids)
            out = root / 'out'
            result = subprocess.run([sys.executable, str(BUILDER),
                                      '--clinical', str(clinical), '--split', str(split),
                                      '--rna', str(rna), '--feature-dir', str(features),
                                      '--out', str(out), '--exclude-patients', 'NOPE'],
                                     capture_output=True)
            self.assertNotEqual(result.returncode, 0)


class CohortProtocolTest(unittest.TestCase):
    def test_protocol_follows_the_cohort_and_keeps_blca_fold0(self):
        blca = {'protocol': {'split': '5fold/blca/fold_0 (legacy_val)'}}
        self.assertEqual(compare.cohort_protocol(blca, None),
                         'blca_fold0_full_dense_patientwise_v3')
        self.assertEqual(compare.cohort_identity(blca, None), ('blca', 0))
        kirc = {'protocol': {'split': '5fold/kirc/fold_2 (legacy_val)'}}
        self.assertEqual(compare.cohort_protocol(kirc, None),
                         'kirc_fold2_full_dense_patientwise_v3')
        self.assertEqual(compare.cohort_identity(kirc, None), ('kirc', 2))

    def test_unknown_split_keeps_the_historical_identifier(self):
        report = {'protocol': {}}
        self.assertEqual(compare.cohort_protocol(report, None), compare.PROTOCOL)
        self.assertEqual(compare.cohort_identity(report, None), (None, None))

    def test_summary_refuses_an_invented_protocol_identifier(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / 'run'
            run.mkdir()
            report = {'model_id': 'mdecur_full_dense', 'plan_sha256': 'same',
                      'protocol': 'totally_made_up',
                      'loss_version': compare.SETTINGS['loss_version'],
                      'settings': dict(compare.SETTINGS)}
            (run / 'report.json').write_text(json.dumps(report), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'protocol/loss versions'):
                compare.summarize([run], root / 'refused.json')

    def test_summary_refuses_two_different_cohorts(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first, second = root / 'a', root / 'b'
            first.mkdir()
            second.mkdir()
            base = {'model_id': 'mdecur_full_dense', 'plan_sha256': 'same',
                    'loss_version': compare.SETTINGS['loss_version'],
                    'settings': dict(compare.SETTINGS)}
            (first / 'report.json').write_text(json.dumps(
                {**base, 'protocol': 'blca_fold0_full_dense_patientwise_v3'}), encoding='utf-8')
            (second / 'report.json').write_text(json.dumps(
                {**base, 'protocol': 'kirc_fold0_full_dense_patientwise_v3'}), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'same protocol identifier'):
                compare.summarize([first, second], root / 'refused.json')


if __name__ == '__main__':
    unittest.main()
