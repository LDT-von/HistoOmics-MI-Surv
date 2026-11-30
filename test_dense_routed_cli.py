"""The normal parity command fits and replays all three arms on a generated image cache."""
import io
import json
import sys
from contextlib import redirect_stdout
from unittest.mock import patch

import numpy as np
import pytest
import torch

import train_pathway_parity as runner
from cancer_parity import discrete_nll, parity_metrics
from comparison_synthetic import write_synthetic_cohort
from test_three_branch_cached_cli import SyntheticSlide, encode_fixture, read_csv
from test_uni_views import RECIPE, fixture, write_csv
from uni_views.core import extract_slide, inspect_slides


@pytest.mark.parametrize("source,beta", [("image_d4", .2), ("feature_noise", 1.)])
def test_routed_train_and_reference_only_replay(tmp_path, source, beta):
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        _run_paired(tmp_path, source, beta)
    finally:
        torch.set_num_threads(threads)


def _run_paired(root, source, beta):
    data = write_synthetic_cohort(root, patients=40, feature_dim=4, rna_dim=6, seed=81)
    manifest = data['manifest']
    if source == 'image_d4':
        rows = read_csv(manifest)
        for i, row in enumerate(rows):
            slides, errors = inspect_slides([fixture(root, f'C{i}', row['patient_id'])])
            assert not errors
            cache = root / f'C{i}.h5'
            extract_slide(slides[0], RECIPE, encode_fixture, SyntheticSlide, cache, 'unit', 'generated',
                          batch_size=2, include_reference=True, distinct_views=True)
            del row['wsi_pt']
            row['wsi_h5'] = cache.name
        manifest = root / 'paired.csv'
        write_csv(manifest, rows)
    out = root / 'routed'
    argv = ['train_pathway_parity.py', '--manifest', str(manifest), '--survival-reference',
            str(data['survival_reference']), '--genes', str(data['genes']), '--pathways', str(data['gmt']),
            '--endpoint', 'generated', '--time-unit', 'months', '--split-name', 'generated',
            '--dense-routed-synergy', '--routed-baseline-epochs', '1', '--routed-teacher-epochs', '1',
            '--epochs', '2', '--routed-donors', '3', '--patient-batch-size', '8', '--n-bins', '3',
            '--routed-beta', str(beta), '--routed-path-views', source,
            '--num-patches', '6', '--patch-chunk-size', '3', '--rna-scale-policy', 'mask', '--out', str(out)]
    with patch.object(sys, 'argv', argv), redirect_stdout(io.StringIO()):
        runner.main()
    report = json.loads((out/'report.json').read_text(encoding='utf-8'))
    assert report['patients'] == {'model_fit': 27, 'reference': 3, 'validation': 10}
    assert set(report['validation']) == {'ru', 's_nll', 's_miib'}
    assert report['controls']['miib_weights'] == [.05, .005, .0005]
    assert report['controls']['beta'] == beta
    assert report['controls']['three_branch_path_views'] == source
    assert len(report['history']['ru'][0]['batches']) == 4
    assert report['teacher_mean_coordinate_variance'] > 0
    cached = source == 'image_d4'
    cohort = runner.load_stream_manifest(manifest, path_views='cached_uni' if cached else 'single_view',
                                         include_test=False)
    validation = cohort['val']
    # Simulate deployment where only reference rows are accessible.
    method = 'read_feature_rows' if cached else 'read_rows'
    original = getattr(type(validation['bags'][0]), method)
    calls = []

    def reference_only(bag, indices, names=None):
        if not cached:
            assert names is None
            calls.append(None)
            return original(bag, indices)
        calls.append(tuple(names))
        assert tuple(names) == ('features_reference',)
        return original(bag, indices, names)

    checkpoints = {arm: torch.load(out / f'checkpoint_{arm}.pt', weights_only=True)
                   for arm in report['validation']}
    with patch.object(type(validation['bags'][0]), method, reference_only):
        base = runner.predict_parity_checkpoint(checkpoints['ru'], validation)['logits']
        for arm, chk in checkpoints.items():
            assert chk['baseline_sha256'] == report['baseline_sha256']
            assert chk['selection'] == 'prespecified_last'
            assert chk['student_kwargs']['beta'] == beta
            assert 'teacher_state' not in chk
            pred = runner.predict_parity_checkpoint(chk, validation)
            torch.testing.assert_close(pred['additive_logits'], base, rtol=0, atol=0)
            rows = read_csv(out / f'val_predictions_{arm}.csv')
            assert [r['patient_id'] for r in rows] == validation['ids']
            saved = [[float(r[f'survival_bin_{i}']) for i in range(3)] for r in rows]
            np.testing.assert_allclose(pred['survival'].numpy(), saved, atol=0, rtol=0)
            torch.testing.assert_close(torch.cumprod(1-pred['hazards'], dim=1), pred['survival'])
            replay_nll = discrete_nll(pred['logits'], torch.tensor([int(r['bin_label']) for r in rows]),
                                      1-validation['event'], alpha=chk['alpha_surv']).item()
            assert replay_nll == report['validation'][arm]['validation_nll']
            if arm != 'ru':
                only = runner.predict_parity_checkpoint(chk, validation, additive_only=True)
                assert torch.equal(only['logits'], base)
                mixed = runner.predict_parity_checkpoint(chk, validation,
                                                         interaction_rna_order=torch.arange(len(base)).roll(1))
                assert torch.equal(mixed['additive_logits'], base)
                assert not torch.equal(mixed['logits'], pred['logits'])
            assert pred['global_common_mask'].shape == (len(base), 8)
            assert pred['dense_common_mask'].shape == (len(base), len(chk['pathway_mapping']['pathways']), 8)
            cindex = parity_metrics(cohort['train']['time'], cohort['train']['event'], validation['time'],
                                    validation['event'], pred['survival'].numpy(), [float(v) for v in chk['bin_edges']])
            assert cindex['c_index'] == report['validation'][arm]['c_index']
    assert calls
    teacher = torch.load(out/'teacher_training_only.pt', weights_only=True)
    assert teacher['baseline_sha256'] == report['baseline_sha256']
    assert teacher['teacher_sha256'] == report['teacher_sha256']
    with patch.object(sys, 'argv', argv), pytest.raises(FileExistsError):
        runner.main()
