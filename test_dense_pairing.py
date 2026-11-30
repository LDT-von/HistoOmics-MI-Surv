"""Known-answer checks and checkpoint replay for adaptive Dense decomposition."""

import csv
import io
import json
import sys
from contextlib import redirect_stdout
from unittest.mock import patch

import numpy as np
import pytest
import torch

from comparison_synthetic import write_synthetic_cohort
from cancer_pathway_stream import pathway_stream_forward
from dense_calibration_protocol import split_pairing_reference
from dense_pairing import (PairingReference, _patient_key, cross_view_search, decompose_pair,
                           excess_gate, joint_pathway_gate, pathway_pairing_scores)
import train_pathway_parity as runner


def test_decomposition_conserves_each_modality_and_handles_ties():
    path, rna = torch.randn(2, 3, 5), torch.randn(2, 3, 5)
    observed = torch.tensor([[.95, .6, .4], [.7, .3, .4]])
    donors = torch.tensor([[[.75, .6, .8], [.98, .7, .9]], [[.2, .1, .2], [.5, .3, .1]]])
    gate, _ = excess_gate(observed, donors, torch.tensor([[True, False], [False, False]]))
    assert torch.count_nonzero(gate).item() == 1
    torch.testing.assert_close(gate[0, 0], torch.tensor(.8), atol=6e-6, rtol=0)
    common, path_rest, rna_rest = decompose_pair(path, rna, gate, 2)
    torch.testing.assert_close(torch.cat((path_rest[..., :2] + common, path_rest[..., 2:]), -1), path)
    torch.testing.assert_close(torch.cat((rna_rest[..., :2] + common, rna_rest[..., 2:]), -1), rna)


def test_identical_search_for_observed_and_reference_and_two_view_symmetry():
    rng = torch.Generator().manual_seed(9)
    left, right = (torch.randn(20, 4, generator=rng) for _ in range(2))
    candidates = torch.randn(7, 4, generator=rng)
    scores = cross_view_search(left, right, candidates, .2)
    order = torch.tensor([3, 6, 1, 2, 0, 4, 5])
    torch.testing.assert_close(cross_view_search(right, left, candidates[order], .2), scores[order])
    independent = torch.stack([cross_view_search(left, right, row[None, :], .2)[0] for row in candidates])
    torch.testing.assert_close(scores, independent)


def test_multiscale_is_candidate_equivariant_and_normalizes_within_pathway():
    rng = torch.Generator().manual_seed(19)
    left, right = (torch.randn(36, 4, generator=rng) for _ in range(2))
    candidates = torch.randn(2, 7, 4, generator=rng)
    score = cross_view_search(left, right, candidates, .2, scorer='multiscale')
    ix = torch.tensor([2, 0, 6, 4, 3, 5, 1])
    torch.testing.assert_close(cross_view_search(right, left, candidates[:, ix], .2, scorer='multiscale'), score[:, ix])
    torch.testing.assert_close(cross_view_search(left, right, candidates[0], .2, scorer='multiscale'), score[0])


def test_joint_gate_targets_the_whole_donor_and_preserves_fallbacks():
    # Each row represents a whole candidate RNA patient across the same pathways.
    scores = torch.tensor([[.96, .60, .40], [.63, .57, .90], [.55, .10, .20], [.52, .15, .30]])
    donor_mask = torch.ones(len(scores) - 1, dtype=torch.bool)
    local, _ = excess_gate(scores[0], scores[1:], donor_mask)
    joint, background = joint_pathway_gate(scores)
    assert local.gt(0).tolist() == [True, True, False]
    assert joint.gt(0).tolist() == [True, False, False]
    assert (joint <= local).all()
    batch_gate, batch_background = joint_pathway_gate(scores[None].expand(3, -1, -1))
    torch.testing.assert_close(batch_gate, joint.expand_as(batch_gate))
    torch.testing.assert_close(batch_background, background.expand_as(batch_background))
    assert not joint_pathway_gate(scores[:1])[0].any()
    assert not joint_pathway_gate(torch.ones_like(scores))[0].any()
    one_path, _ = joint_pathway_gate(scores[:, :1])
    torch.testing.assert_close(one_path, local[:1], rtol=0, atol=0)


def test_joint_gate_has_at_most_one_winning_candidate_per_family():
    scores = torch.randn((83, 9, 24), generator=torch.Generator().manual_seed(67), dtype=torch.float64)
    gate_by_candidate = []
    for anchor in range(scores.shape[1]):
        reordered = scores.roll(-anchor, dims=1)
        gate, _ = joint_pathway_gate(reordered)
        new_order = torch.arange(scores.shape[2] - 1, -1, -1)
        reversed_gate, _ = joint_pathway_gate(reordered[:, :, new_order])
        torch.testing.assert_close(gate[:, new_order], reversed_gate)
        gate_by_candidate.append(gate.gt(0).any(1))
    assert torch.stack(gate_by_candidate).sum(0).eq(1).all()


@pytest.mark.parametrize('scorer', ['single_scale', 'multiscale'])
def test_pairing_score_blocks_match_whole_probe(scorer):
    rng = torch.Generator().manual_seed(37)
    left, right = (torch.randn(131, 4, generator=rng) for _ in range(2))
    observed = torch.randn(7, 4, generator=rng)
    donors = torch.randn(5, 7, 4, generator=rng)
    full = pathway_pairing_scores(left, right, observed, donors, .2, scorer=scorer)
    blocked = pathway_pairing_scores(left, right, observed, donors, .2, scorer=scorer,
                                     block_elements=2 * len(left) * (len(donors) + 1))
    torch.testing.assert_close(blocked, full)


def test_probe_cap_changes_search_rows_without_changing_fallback_readout():
    from scripts.check_full_dense_independent_synthetic import GeneratedBag

    rng = torch.Generator().manual_seed(59)
    known = GeneratedBag('known', torch.randn(173, 5, generator=rng))
    unknown = GeneratedBag('unknown', torch.randn(173, 5, generator=rng))
    known.pairing_stratum = 'A'
    unknown.pairing_stratum = 'unseen'
    rna = torch.randn(2, 6, generator=rng)
    model_args = (5, 6, [[0, 1], [2, 3], [4, 5]])
    model_kwargs = {'decomposition': 'calibrated', 'pairing_stratified': True,
                    'pairing_reference_size': 1, 'pairing_scorer': 'multiscale'}
    default = runner.DensePathwaySurvival(*model_args, **model_kwargs).eval()
    default.pairing_reference.set_training_rows(torch.zeros(1, 6), ['donor'], ['A'])
    default.pairing_reference.refresh(default.pathways, default.local_rna_projector)
    wider = runner.DensePathwaySurvival(*model_args, **model_kwargs, pairing_probe_patches=160).eval()
    wider.load_state_dict(default.state_dict(), strict=True)
    with torch.no_grad(), patch('cancer_dense_model.pathway_pairing_scores', wraps=pathway_pairing_scores) as spy:
        base = pathway_stream_forward(default, [known, unknown], rna, 64, checkpoint_chunks=False)
        changed = pathway_stream_forward(wider, [known, unknown], rna, 64, checkpoint_chunks=False)
    assert [len(call.args[0]) for call in spy.call_args_list] == [128, 128, 160, 128]
    assert changed['pairing_support']['reference_count'].tolist() == [1, 0]
    assert not changed['pairing_support']['gate'][1].any()
    torch.testing.assert_close(changed['log_rates'][1], base['log_rates'][1], atol=0, rtol=0)
    with torch.no_grad():
        details = pathway_stream_forward(default, [known, unknown], rna, 64, checkpoint_chunks=False,
                                         include_pairing_details=True)['pairing_support']
        width, common = default.local_dim, default.local_common
        wc, wp, wg = default.decomposition_head.weight.split((common, width, width), dim=1)
        common_feature = (details['consensus'] * details['gate'][..., None]).mean(1)
        reconstructed = details['baseline_logits'] + common_feature @ (wc - wp[:, :common] - wg[:, :common]).T
    torch.testing.assert_close(reconstructed, base['log_rates'])
    assert details['candidate_scores'].shape == (2, 2, 3)
    assert not details['candidate_scores'][1, 1:].any()


def test_stratified_reference_requires_full_group_and_excludes_self():
    ref = PairingReference(4, 1, 2, stratified=True, required_donors=2)
    ref.set_training_rows(torch.zeros(4, 2), ['a1', 'a2', 'b1', 'b2'], ['A', 'A', 'B', 'B'])
    ref.ready.fill_(True)
    eligibility = ref.eligible(['new-a', 'new-b', 'new-c', 'a1', 'unknown'], ['A', 'B', 'C', 'A', None])
    assert eligibility.tolist() == [[True, True, False, False], [False, False, True, True],
                                   [False] * 4, [False] * 4, [False] * 4]
    empty = PairingReference(0, 1, 2, stratified=True, required_donors=2)
    empty.set_training_rows(torch.empty(0, 2), [], [])
    empty.refresh(None, None)
    assert empty.eligible(['patient'], ['A']).shape == (1, 0)
    gate, background = excess_gate(torch.ones(1), torch.empty(0, 1), torch.empty(0, dtype=torch.bool))
    torch.testing.assert_close(gate, torch.zeros(1))
    torch.testing.assert_close(background, torch.ones(1))


def test_stratified_training_pool_has_no_dependency_on_reserved_inputs():
    reference = PairingReference(2, 1, 2, stratified=True, required_donors=2)
    reference.set_training_rows(torch.zeros(2, 2), ['r1', 'r2'], ['A', 'A'])
    fit_rna = torch.tensor([[1., 1.], [2., 2.], [3., 3.]])
    reference.set_fit_rows(fit_rna, ['f1', 'f2', 'f3'], ['A', 'A', 'A'])
    tokenizer = torch.nn.Unflatten(1, (1, 2))
    projector = torch.nn.Identity()
    query_ids, query_strata = ['f1', 'another', 'unseen'], ['A', 'A', 'B']
    queries, valid = reference.scoring_pool(tokenizer, projector, query_ids, query_strata)
    assert valid.tolist() == [[False, True, True], [True, True, False], [False] * 3]
    reference.set_training_rows(torch.ones(2, 2) * 1000, ['r1', 'r2'], ['A', 'A'])
    reference.refresh(tokenizer, projector)
    rechecked, rechecked_valid = reference.scoring_pool(tokenizer, projector, query_ids, query_strata)
    torch.testing.assert_close(queries, rechecked)
    assert torch.equal(valid, rechecked_valid)
    reference.eval()
    heldout_queries, heldout_valid = reference.scoring_pool(tokenizer, projector, query_ids, query_strata)
    assert heldout_queries.eq(1000).all()
    assert heldout_valid.sum(-1).tolist() == [2, 2, 0]
    assert not any('fit_' in key for key in reference.state_dict())


def test_calibrated_dense_cli_saves_training_reference_and_replays(tmp_path):
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        data = write_synthetic_cohort(tmp_path, patients=48, feature_dim=5, rna_dim=8, seed=47)
        out = tmp_path / 'calibrated'
        argv = ['train_pathway_parity.py', '--manifest', str(data['manifest']),
                '--survival-reference', str(data['survival_reference']), '--genes', str(data['genes']),
                '--pathways', str(data['gmt']), '--out', str(out), '--epochs', '2',
                '--num-patches', '12', '--patch-chunk-size', '5', '--endpoint', 'generated',
                '--time-unit', 'months', '--split-name', 'generated', '--dense-decomposition', 'calibrated']
        with patch.object(sys, 'argv', argv), redirect_stdout(io.StringIO()):
            runner.main()
        cohorts = runner.load_stream_manifest(data['manifest'], path_views='single_view', include_test=False)
        report = json.loads((out / 'report.json').read_text(encoding='utf-8'))
        assert report['architecture'] == 'DensePathwaySurvival'
        assert report['dense_decomposition']['local_decomposition'] == 'calibrated'
        assert all('pairing_support' in batch for epoch in report['history'] for batch in epoch['auxiliary_batches'])
        for selection in ('best', 'last'):
            checkpoint = torch.load(out / f'checkpoint_{selection}.pt', weights_only=True, map_location='cpu')
            model = runner.DensePathwaySurvival(**checkpoint['model_kwargs'])
            model.load_state_dict(checkpoint['model_state'], strict=True)
            assert model.pairing_reference.ready.item()
            assert model.pairing_reference.donor_rna is None
            assert model.pairing_reference.eligible(cohorts['val']['ids']).all()
            train_eligibility = model.pairing_reference.eligible(cohorts['train']['ids'])
            assert (~train_eligibility).sum().item() == len(model.pairing_reference.queries)
            val = runner._budget(cohorts['val'], checkpoint['num_patches'], 'eval', seed=0)
            values = runner.transform_rna(val['rna'], checkpoint)
            model.eval()
            snapshot = model.pairing_reference.queries.clone()
            with torch.no_grad():
                alone = pathway_stream_forward(model, val['bags'][:1], values[:1], chunk_size=5)
                together = pathway_stream_forward(model, val['bags'][:3], values[:3], chunk_size=5)
            torch.testing.assert_close(alone['pairing_support']['gate'], together['pairing_support']['gate'][:1])
            assert torch.equal(model.pairing_reference.queries, snapshot)
            predicted = runner.predict_parity_checkpoint(checkpoint, cohorts['val'])['survival']
            with (out / f'val_predictions_{selection}.csv').open(encoding='utf-8', newline='') as handle:
                expected = [[float(row[f'survival_bin_{i}']) for i in range(4)] for row in csv.DictReader(handle)]
            np.testing.assert_allclose(predicted, expected, rtol=0, atol=1e-7)
    finally:
        torch.set_num_threads(previous_threads)


@pytest.mark.parametrize('scorer', ['single_scale', 'multiscale', 'multiscale_joint'])
def test_stratified_cli_uses_fit_only_preprocessing_and_replays_with_missing_support(tmp_path, scorer):
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        data = write_synthetic_cohort(tmp_path, patients=48, feature_dim=5, rna_dim=8, seed=47)
        out = tmp_path / 'stratified'
        train_ids, val_ids = data['train_ids'], data['val_ids']
        strata = {identity: 'A' if i % 2 == 0 else 'B' for i, identity in enumerate(train_ids + val_ids)}
        strata[val_ids[0]] = 'unseen'
        table = tmp_path / 'strata.csv'
        with table.open('w', encoding='utf-8', newline='') as handle:
            writer = csv.writer(handle)
            writer.writerow(['patient_id', 'stratum'])
            writer.writerows(strata.items())
        argv = ['train_pathway_parity.py', '--manifest', str(data['manifest']),
                '--survival-reference', str(data['survival_reference']), '--genes', str(data['genes']),
                '--pathways', str(data['gmt']), '--out', str(out), '--epochs', '1',
                '--num-patches', '12', '--patch-chunk-size', '5', '--endpoint', 'generated',
                '--time-unit', 'months', '--split-name', 'generated', '--dense-decomposition', 'calibrated',
                '--rna-scale-policy', 'mask', '--dense-calibration-strata', str(table),
                '--dense-calibration-donors', '2']
        if scorer != 'single_scale':
            argv += ['--dense-calibration-score', scorer, '--dense-calibration-patches', '512']
        if scorer == 'multiscale':
            argv += ['--dense-screen-pathways', '2']
        with patch.object(sys, 'argv', argv), redirect_stdout(io.StringIO()):
            runner.main()

        checkpoint = torch.load(out / 'checkpoint_last.pt', weights_only=True, map_location='cpu')
        assert checkpoint['model_kwargs'].get('pairing_scorer', 'single_scale') == scorer
        assert checkpoint['model_kwargs'].get('pairing_probe_patches', 128) == (128 if scorer == 'single_scale' else 512)
        protocol = checkpoint['dense_calibration_protocol']
        fit, donors, expected = split_pairing_reference(train_ids, val_ids, strata, seed=checkpoint['config']['seed'],
                                                         donors_per_stratum=2)
        assert protocol['model_fit_ids_sha256'] == expected['model_fit_ids_sha256']
        assert set(checkpoint['model_state']['pairing_reference.keys'].tolist()) == {
            _patient_key(train_ids[i]) for i in donors}
        cohorts = runner.load_stream_manifest(data['manifest'], path_views='single_view', include_test=False)
        torch.testing.assert_close(checkpoint['rna_mean'], cohorts['train']['rna'][fit].mean(0))
        clinical = runner.load_survival_reference(data['survival_reference'])
        times = np.array([clinical[train_ids[i]][0] for i in fit])
        events = np.array([clinical[train_ids[i]][1] for i in fit])
        assert checkpoint['bin_edges'] == [runner._json_float(x) for x in runner.dct_bin_edges(times, events, 4)]

        replay = runner.predict_parity_checkpoint(checkpoint, cohorts['val'], pairing_strata=strata)
        missing = runner.predict_parity_checkpoint(checkpoint, cohorts['val'])
        assert replay['pairing_reference_count'].tolist() == [0] + [2] * (len(val_ids) - 1)
        assert not missing['pairing_reference_count'].any()
        assert not missing['pairing_active_pathways'].any()
        assert not missing['pairing_mean_gate'].any()
        assert replay['pairing_active_pathways'][0].item() == 0
        assert replay['pairing_mean_gate'][0].item() == 0
        assert torch.equal(replay['pairing_active_pathways'] > 0, replay['pairing_mean_gate'] > 0)
        torch.testing.assert_close(replay['logits'][0], missing['logits'][0])
        with (out / 'val_predictions_last.csv').open(encoding='utf-8', newline='') as handle:
            saved = [[float(row[f'survival_bin_{k}']) for k in range(4)] for row in csv.DictReader(handle)]
        np.testing.assert_allclose(replay['survival'], saved, rtol=0, atol=1e-7)
        if scorer == 'multiscale':
            screened = torch.load(out / 'checkpoint_screened_last.pt', weights_only=True, map_location='cpu')
            assert screened['selection'] == 'last'
            assert screened['dense_screened_calibration']['selected'].shape == (2,)
            assert all(torch.equal(value, screened['model_state'][name])
                       for name, value in checkpoint['model_state'].items())
            prediction = runner.predict_parity_checkpoint(screened, cohorts['val'], pairing_strata=strata)
            forward_control = runner.predict_parity_checkpoint(screened, cohorts['val'], pairing_strata=strata,
                                                                screened_arm='pathwaywise')
            assert (prediction['pairing_active_pathways'] <= forward_control['pairing_active_pathways']).all()
            assert (forward_control['pairing_active_pathways'] <= 2).all()
            torch.testing.assert_close(prediction['logits'][0], missing['logits'][0], atol=0, rtol=0)
    finally:
        torch.set_num_threads(previous_threads)
