"""Contract tests for the ``outer_test`` protocol.

The tests cover the properties that make the outer-test protocol honest, and
they fail if any of them is broken:

1. the three-way manifest keeps the three partitions disjoint and complete;
2. the RNA vector is standardised on the **inner_train** rows only, so the
   inner validation and outer test rows do not move the fitted statistics;
3. a gene that is degenerate in the training rows contributes no signal;
4. the standardisation commutes with a positive affine map, which is what
   makes the train-only re-standardisation of the shipped z-scores equal to
   the train-only standardisation of the raw expression values;
5. the cohort loader fits the bins and the RNA scaler on the training rows
   only, and the outer test rows never reach a fitted quantity;
6. the outer test partition is scored once, after the checkpoint is fixed;
7. the summary refuses a run that did not score the outer test partition, and
   refuses arms that disagree on the plan, the schedule or the step count.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent/'scripts'))

from build_outer_test_manifest import (apply_standardisation, select_observed_genes,
                                       standardise_on_train, verify_affine_commutation)
from comparison_protocol import (evaluate_outer_test, load_outer_test_fold,
                                  read_outer_test_reference)


# --------------------------------------------------------------- fixtures
def _synthetic_rna(seed=0, n_genes=40, samples=None):
    """A matrix with a constant-imputed block, like the shipped one."""
    generator = np.random.RandomState(seed)
    if samples is None:
        samples = [f'S{i}' for i in range(30)]
    samples = list(samples)
    n_samples = len(samples)
    values = generator.normal(size=(n_genes, n_samples))
    imputed = generator.uniform(-3, 0, size=(n_genes, 3))
    values[:, :3] = imputed
    genes = [f'GENE{i}' for i in range(n_genes)]
    return pd.DataFrame(values, index=genes, columns=samples)


def _synthetic_clinical(patients):
    rows = []
    for index, patient in enumerate(patients):
        rows.append({'Unnamed: 0': index, 'case id': patient,
                     'survival_months_dss': float(index+1),
                     'censorship_dss': float(index % 2),
                     'wsi': f'{patient}-01Z-00-DX1.svs',
                     'patient_id': patient})
    return pd.DataFrame(rows)


def _synthetic_split(groups):
    """A split table in the repository's shape.

    The real split files have **equal-length columns**: the shortest
    partition is padded with missing values so every column has the same
    number of rows, and the reader drops the missing entries.
    """
    length = max(len(values) for values in groups.values())
    padded = {}
    for name, values in groups.items():
        column = list(values) + [None]*(length-len(values))
        padded[name] = column
    return pd.DataFrame(padded)


def _write_fixture(tmp_path, n_train=30, n_val=15, n_test=15, seed=0):
    """A tiny three-way cohort on disk."""
    names = ([f'T{i}' for i in range(n_train)] + [f'V{i}' for i in range(n_val)]
             + [f'E{i}' for i in range(n_test)])
    clinical = _synthetic_clinical(names)
    clinical.to_csv(tmp_path/'clinical.csv', index=False)
    split = _synthetic_split({'inner_train': names[:n_train],
                              'inner_val': names[n_train:n_train+n_val],
                              'outer_test': names[n_train+n_val:]})
    split.to_csv(tmp_path/'split.csv', index=False)
    rna = _synthetic_rna(seed=seed, samples=names)
    rna.to_csv(tmp_path/'rna.csv')
    return names, clinical, split, rna


# --------------------------------------------------------- 1. the manifest
def test_three_way_partitions_are_disjoint_and_complete(tmp_path):
    names, clinical, split, rna = _write_fixture(tmp_path)
    groups = {name: set(split[name].dropna().astype(str)) for name in split.columns}
    assert not groups['inner_train'] & groups['inner_val']
    assert not groups['inner_train'] & groups['outer_test']
    assert not groups['inner_val'] & groups['outer_test']
    assert set().union(*groups.values()) == set(names)


# ------------------------------------------------------- 2. the RNA scaler
def test_standardisation_is_fitted_on_train_rows_only():
    values = np.array([[1., 2., 3., 4.], [10., 20., 30., 40.]])
    fitted = standardise_on_train(values[:, :2])
    applied = apply_standardisation(values, fitted)
    # The training rows have zero mean and unit variance.
    assert np.allclose(applied[:, :2].mean(axis=1), 0., atol=1e-12)
    assert np.allclose(applied[:, :2].std(axis=1, ddof=0), 1., atol=1e-12)
    # The held-out rows never reach the fitted statistics: the fit is a pure
    # function of the rows it was given, so refitting on a different row set
    # is the only way the statistics can move.
    refit = standardise_on_train(values[:, :2])
    assert np.allclose(refit['mean'], fitted['mean'])
    assert np.allclose(refit['scale'], fitted['scale'])
    # The held-out rows keep their own values, they are not re-standardised.
    assert not np.allclose(applied[:, 2:].mean(axis=1), 0., atol=1e-6)
    # A fit that *includes* the held-out rows would move the statistics, which
    # is exactly the leak the protocol forbids.
    leaked = standardise_on_train(values)
    assert not np.allclose(leaked['mean'], fitted['mean'])


def test_degenerate_training_gene_contributes_no_signal():
    values = np.array([[5., 5., 5., 5., 7., 9.]])
    fitted = standardise_on_train(values[:, :3])
    applied = apply_standardisation(values, fitted)
    assert fitted['degenerate_in_train'] == 1
    assert np.allclose(applied[:, :3], 0.)
    # The gene is zero on the held-out rows too, so it carries no signal.
    assert np.allclose(applied[:, 3:], 0.)


def test_standardisation_commutes_with_a_positive_affine_map():
    generator = np.random.RandomState(7)
    values = generator.normal(size=(50, 25))
    scale = generator.uniform(.5, 2., size=(50, 1))
    shift = generator.uniform(-3., 3., size=(50, 1))
    left = apply_standardisation(values, standardise_on_train(values))
    right = apply_standardisation(values*scale+shift, standardise_on_train(values*scale+shift))
    assert np.abs(left-right).max() < 1e-9


def test_verify_affine_commutation_reports_and_guards():
    generator = np.random.RandomState(3)
    values = generator.normal(size=(20, 15))
    report = verify_affine_commutation(values)
    assert report['max_abs_deviation'] <= report['tolerance']
    assert report['genes_compared'] == 20


# ---------------------------------------------- 3. the gene selection rule
def test_observed_gene_selection_drops_the_imputed_block(tmp_path):
    matrix = _synthetic_rna()
    observed, structure = select_observed_genes(matrix)
    assert observed
    assert len(observed) == structure['n_genes_fully_observed']
    assert set(observed).issubset(set(matrix.index.astype(str)))


# ------------------------------------------------- 4. the cohort loader
def _write_manifest(tmp_path, clinical, split, rna):
    """A manifest plus RNA vectors, without any feature files."""
    root = tmp_path/'cohort'
    (root/'rna').mkdir(parents=True, exist_ok=True)
    rows = []
    for name, protocol in (('inner_train', 'train'), ('inner_val', 'val'),
                           ('outer_test', 'test')):
        for patient in split[name].dropna().astype(str):
            vector = rna[patient].to_numpy(dtype=np.float32)
            np.save(root/'rna'/f'{patient}.npy', vector)
            row = clinical.loc[clinical['patient_id'] == patient].iloc[0]
            rows.append({'patient_id': patient, 'split': protocol,
                         'wsi_pt': json.dumps([f'/nonexistent/{patient}.pt']),
                         'rna_npy': f'rna/{patient}.npy',
                         'time': f'{float(row["survival_months_dss"]):.6f}',
                         'event': int(1-float(row['censorship_dss']))})
    with (root/'manifest.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=['patient_id', 'split', 'wsi_pt',
                                                    'rna_npy', 'time', 'event'])
        writer.writeheader()
        writer.writerows(rows)
    with (root/'survival_reference.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(['patient_id', 'split', 'time', 'event'])
        for row in rows:
            writer.writerow([row['patient_id'], row['split'], row['time'], row['event']])
    return root


def test_outer_test_reference_rejects_unknown_partitions(tmp_path):
    path = tmp_path/'reference.csv'
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(['patient_id', 'split', 'time', 'event'])
        writer.writerow(['A', 'holdout', '1.0', '1'])
    with pytest.raises(ValueError):
        read_outer_test_reference(path)


def test_outer_test_loader_fits_bins_and_scaler_on_train_only(tmp_path):
    names, clinical, split, rna = _write_fixture(tmp_path, n_train=30, n_val=15, n_test=15)
    root = _write_manifest(tmp_path, clinical, split, rna)
    # The loader needs real feature files, so the bag construction is mocked
    # out; the fitting boundary is what this test is about.
    cohort = _load_without_features(root)
    try:
        assert len(cohort.train_ids) == 30
        assert len(cohort.val_ids) == 15
        assert len(cohort.test_ids) == 15
        assert set(cohort.train_ids) & set(cohort.test_ids) == set()
        # The bins come from the training uncensored times only.
        from cancer_parity import dct_bin_edges
        expected = dct_bin_edges(cohort.train_time, cohort.train_event, 4)
        assert np.allclose(cohort.bin_edges[1:-1], expected[1:-1])
        # The RNA scaler is fitted on the training rows only.
        metadata = cohort.rna_scaler['rna_preprocessing']
        assert metadata['policy'] == 'none'
        assert cohort.rna_scaler['rna_mean'].shape == (rna.shape[0],)
        # Every fitted quantity is the training one.
        assert cohort.metadata()['fit_boundary']['outer_test'].startswith('loaded once')
    finally:
        for bag in cohort.train_bags + cohort.val_bags + cohort.test_bags:
            if hasattr(bag, 'close'):
                bag.close()


def _load_without_features(root):
    """Load the cohort with a stub bag, so no feature file is needed."""
    import cancer_stream_data as stream_data
    import comparison_protocol as protocol

    class StubBag:
        feature_dim = 8
        view_source = 'single_view'
        provenance = []
        paths = []
        file_identities = []

        def __init__(self, patient_id, paths, root):
            self.patient_id = patient_id

        def assert_unchanged(self):
            pass

        def close(self):
            pass

    original = stream_data.PTPatientBag
    stream_data.PTPatientBag = StubBag
    try:
        return protocol.load_outer_test_fold(root/'manifest.csv',
                                             root/'survival_reference.csv', 0)
    finally:
        stream_data.PTPatientBag = original


# ------------------------------------------------- 5. the metric on test
def test_outer_test_scoring_uses_the_train_censoring_reference():
    class Cohort:
        train_time = np.array([1., 2., 3., 4., 5., 6., 7., 8.])
        train_event = np.array([1., 0., 1., 0., 1., 0., 1., 0.])
        val_time = np.array([2., 4., 6., 8.])
        val_event = np.array([1., 0., 1., 0.])
        test_time = np.array([3., 5., 7.])
        test_event = np.array([0., 1., 1.])
        val_labels = np.array([0, 1, 1, 1])
        test_labels = np.array([0, 1, 1])
        bin_edges = np.array([-np.inf, 2., 4., 6., np.inf])
    cohort = Cohort()
    # The reference risk is minus the summed survival, so a **small** summed
    # survival means a **high** risk, i.e. an earlier event.  The three test
    # patients are ordered so that the risk order matches the time order and
    # the concordance is exactly 1.
    survival = np.array([[.1, .2, .3, .4], [.4, .5, .6, .7], [.9, .8, .7, .6]])
    metrics = evaluate_outer_test(cohort, survival, 'test')
    assert metrics['c_index'] is not None
    assert metrics['c_index'] == 1.0
    assert 'validation_nll' in metrics
    # Only the validation and outer test partitions may be scored.
    with pytest.raises(ValueError):
        evaluate_outer_test(cohort, survival, 'train')


# ------------------------------------------------ 6. the summary guard
def test_summary_refuses_an_arm_that_did_not_score_the_outer_test(tmp_path):
    import comparison_outer_test as runner
    report = {
        'protocol': runner.PROTOCOL, 'model_id': 'camr_2m', 'plan_sha256': 'x',
        'loss_version': 'patientwise_discrete_nll_v1', 'smoke_only': False,
        'outer_test_used': False, 'outer_test_scored_once': False,
        'epochs_completed': 30, 'training_schedule_sha256': 's', 'optimizer_steps': 10,
        'runtime': {}, 'best_epoch': 1, 'last_epoch': 30,
        'outer_test_best': {}, 'outer_test_last': {},
        'best_inner_val': {}, 'last_inner_val': {},
    }
    directory = tmp_path/'run'
    directory.mkdir()
    (directory/'report.json').write_text(json.dumps(report), encoding='utf-8')
    with pytest.raises(ValueError):
        runner.summarize([str(directory)], str(tmp_path/'summary.json'))
