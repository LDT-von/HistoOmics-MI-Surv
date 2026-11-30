"""Generated-data checks for adaptive feature allocation and survival replay."""

import csv
import io
import json
import sys
from contextlib import redirect_stdout
from itertools import product

import numpy as np
import pytest
import torch

import train_pathway_parity as runner
from cancer_dense_model import DensePathwayConfig
from cancer_parity import discrete_nll
from comparison_synthetic import write_synthetic_cohort
from dense_adaptive_three_features import AdaptiveDimensionPartition, AdaptiveThreeBranchDenseSurvival
from dense_adaptive_three_training import adaptive_three_branch_objective
from dense_three_training import (FrozenHazardReadout, configure_three_branch_stage,
                                  fit_three_branch_projection, refit_three_branch_additive)
from test_dense_three_branch import generated_batch


@pytest.fixture(autouse=True)
def cpu_threads():
    original = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(original)


def test_hard_partition_varies_dimension_count_and_preserves_each_modality():
    partition = AdaptiveDimensionPartition(4)
    with torch.no_grad():
        partition.dimension_bias.zero_()
    path = torch.tensor([[[1., 2., 3., 4.], [1., 2., 3., 4.], [1., 2., 3., 4.]]])
    rna = path * torch.tensor([[[1., 1., 1., 1.], [1., -1., -1., -1.], [1., 1., 1., 1.]]])
    evidence = torch.tensor([[0., .5, .8]])
    common_path, common_rna, private_path, private_rna, mask = partition(path, rna, evidence)

    assert mask.dtype == torch.bool
    assert mask.sum(-1).tolist() == [[0, 1, 3]]
    for original, common, private in ((path, common_path, private_path), (rna, common_rna, private_rna)):
        torch.testing.assert_close(common + private, original, rtol=0, atol=0)
        torch.testing.assert_close(common, original.masked_fill(~mask, 0), rtol=0, atol=0)
        torch.testing.assert_close(private, original.masked_fill(mask, 0), rtol=0, atol=0)
    # The forward branch allocation is binary, but the training surrogate
    # must still provide a gradient that can change a dimension's assignment.
    common_path.sum().backward()
    assert torch.isfinite(partition.dimension_bias.grad).all()
    assert partition.dimension_bias.grad.abs().sum() > 0


def test_dense_rank_and_anchor_separate_pairing_support_from_coordinate_budget():
    partition = AdaptiveDimensionPartition(4)
    path = torch.tensor([[[1., 2., 3., 4.]]] * 4).transpose(0, 1)
    rna = path * torch.tensor([1., -1., 1., -1.])
    gate = torch.tensor([[0., .1, .55, .95]])
    rank = partition(path, rna, gate, allocation='rank')
    anchor = partition(path, rna, gate, allocation='anchored', fixed_common=2)
    assert rank[-1].sum(-1).tolist() == [[0, 1, 2, 3]]
    assert anchor[-1].sum(-1).tolist() == [[2, 1, 2, 3]]
    assert anchor[-1][0, 0].tolist() == [True, True, False, False]
    for cp, cr, up, ur, _ in (rank, anchor):
        torch.testing.assert_close(cp + up, path, rtol=0, atol=0)
        torch.testing.assert_close(cr + ur, rna, rtol=0, atol=0)
    anchor[0].sum().backward()
    assert partition.dimension_bias.grad.abs().sum() > 0


def test_dense_upper_median_keeps_strict_margin_and_uses_upper_middle_donor():
    from dense_transformer import DenseTransformerSurvival

    model = DenseTransformerSurvival(4, 4, [[0, 1], [2, 3]], pairing_reference_size=8,
                                     pairing_threshold='upper_median')
    donors = torch.tensor([.1, .2, .3, .4, .5, .6, .7, .8])[:, None].expand(-1, 3)
    scores = torch.cat((torch.tensor([[.49, .50, .55]]), donors))
    median_gate = model._gate_from_scores(scores, joint=False)
    assert median_gate[:2].tolist() == [0., 0.]
    torch.testing.assert_close(median_gate[2], torch.tensor(.499995), rtol=0, atol=1e-6)
    model.pairing_threshold = 'strongest'
    assert not model._gate_from_scores(scores, joint=False).any()


def read_csv(path):
    with path.open(encoding='utf-8', newline='') as handle:
        return list(csv.DictReader(handle))


def test_miib_auxiliary_alone_updates_the_dimension_allocator(monkeypatch):
    with torch.random.fork_rng():
        torch.manual_seed(1337)
        model = AdaptiveThreeBranchDenseSurvival(
            path_dim=4, rna_dim=6, pathway_indices=[[0, 1], [2, 3], [4, 5]],
            hidden=8, common=4, local_dim=4, local_common=2, bins=3,
            pairing_reference_size=3, interaction_mode='score_unscreened',
        )
    allocation = model.partition
    batch = generated_batch()

    def paired_evidence(bags, rna_tokens):
        # Hold calibrated evidence fixed so the test isolates the MIIB gradient
        # through the trainable dimension allocator, independent of donor luck.
        gates = batch['rna'].new_tensor([.50, .65, .90]).expand(len(bags), -1)
        return gates, torch.full((len(bags),), 3, dtype=torch.long)

    monkeypatch.setattr(model, '_pairing_support', paired_evidence)

    def zero_survival_loss(logits, _batch):
        return logits.sum() * 0

    cfg = DensePathwayConfig()
    off, off_stats = adaptive_three_branch_objective(
        model, batch, cfg, 4, 71, survival_loss=zero_survival_loss, alignment_weight=0.,
    )
    off.backward()
    assert not set(off_stats['terms']) & {'miib_ms', 'miib_mf', 'miib_synergy'}
    assert off_stats['hsic_skipped'] is False
    assert allocation.dimension_bias.grad is None or not allocation.dimension_bias.grad.any()

    model.zero_grad(set_to_none=True)
    loss, stats = adaptive_three_branch_objective(
        model, batch, cfg, 4, 71, survival_loss=zero_survival_loss, alignment_weight=.05,
    )
    assert torch.isfinite(loss)
    assert {'miib_ms', 'miib_mf', 'miib_synergy'} <= stats['terms'].keys()
    assert stats['hsic_skipped'] is False
    loss.backward()
    assert torch.isfinite(allocation.dimension_bias.grad).all()
    assert allocation.dimension_bias.grad.abs().sum() > 0


def test_survival_score_recovers_an_implanted_interaction_without_common_dimensions():
    with torch.random.fork_rng():
        torch.manual_seed(1337)
        model = AdaptiveThreeBranchDenseSurvival(
            path_dim=4, rna_dim=6, pathway_indices=[[0, 1], [2, 3], [4, 5]],
            hidden=8, common=4, local_dim=4, local_common=2, bins=2,
            pairing_reference_size=2, interaction_mode='score_unscreened',
        )
    configure_three_branch_stage(model, 'interaction')
    # Scores on pathway zero are independent of the endpoint. Only the
    # product on pathway one indicates whether the event is early or late.
    x, y, nuisance_path, nuisance_rna = torch.tensor(list(product((-1., 1.), repeat=4))).T
    labels = (x * y < 0).long()
    censorship = torch.zeros_like(x)

    def routed_view(scale):
        path = torch.zeros(len(x), 3, 4)
        rna = torch.zeros_like(path)
        path[:, 0, 0], rna[:, 0, 0] = nuisance_path, nuisance_rna
        path[:, 1, 1], rna[:, 1, 2] = x * scale, y * scale
        return model._routed_branches(path, rna, torch.zeros(len(x), 3),
                                      torch.zeros(len(x), dtype=torch.long), False)

    training = routed_view(scale=1.)
    batch = generated_batch(n=len(x))
    refit_three_branch_additive(model, training, labels, censorship, alpha=0.)
    fit = fit_three_branch_projection(model, batch['bags'], batch['rna'], labels, 4, 8,
                                      censorship=censorship, alpha=0., reference_views=training)
    assert fit['score_direction']['active']
    assert fit['score_direction']['selected_pathway'] == 1
    assert fit['bins'][0]['estimable']
    assert not fit['bins'][1]['estimable']
    readout = FrozenHazardReadout(model, training, labels, censorship, alpha=0.)
    for _ in range(18):
        readout.step()

    held_out = routed_view(scale=1.1)
    assert not held_out['common_mask'].any()
    additive = model.additive_logits(held_out)
    matched = model.logits(held_out)
    mismatched = {**held_out, 'synergy_rna': held_out['synergy_rna'].flip(0)}
    additive_nll = discrete_nll(additive, labels, censorship, alpha=0.)
    matched_nll = discrete_nll(matched, labels, censorship, alpha=0.)
    assert matched_nll < additive_nll - .2
    assert discrete_nll(model.logits(mismatched), labels, censorship, alpha=0.) > additive_nll


def test_cli_replays_adaptive_partitions_and_replaces_only_the_interaction_pair(tmp_path, monkeypatch):
    data = write_synthetic_cohort(tmp_path, patients=64, feature_dim=4, rna_dim=6, seed=81)
    supported, unsupported = 'train-center', 'unseen-center'
    strata = {patient: supported for patient in data['train_ids'] + data['val_ids']}
    strata[data['val_ids'][0]] = unsupported
    strata_path = tmp_path / 'strata.csv'
    with strata_path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(('patient_id', 'stratum'))
        writer.writerows(strata.items())

    out = tmp_path / 'adaptive'
    batch_size = len(data['train_ids']) - 4  # Two reserved donors and a two-patient tail.
    monkeypatch.setattr(sys, 'argv', [
        'train_pathway_parity.py', '--manifest', str(data['manifest']),
        '--survival-reference', str(data['survival_reference']), '--genes', str(data['genes']),
        '--pathways', str(data['gmt']), '--endpoint', 'SYNTHETIC', '--time-unit', 'months',
        '--split-name', 'generated', '--epochs', '3', '--out', str(out), '--num-patches', '6',
        '--patch-chunk-size', '3', '--adaptive-three-branch', '--three-branch-warmup', '1',
        '--patient-batch-size', str(batch_size),
        '--dense-calibration-strata', str(strata_path), '--dense-calibration-donors', '2',
        '--dense-decomposition', 'calibrated',
    ])
    with redirect_stdout(io.StringIO()):
        runner.main()

    report = json.loads((out / 'report.json').read_text(encoding='utf-8'))
    assert report['architecture'] == 'AdaptiveThreeBranchDenseSurvival'
    assert report['dense_calibration_protocol']['model_fit_patients'] == len(data['train_ids']) - 2
    assert report['dense_calibration_protocol']['donor_patients'] == 2
    assert [epoch['training_stage'] for epoch in report['history']] == [
        'representation', 'interaction', 'interaction',
    ]
    representation, *readout = report['history']
    assert representation['patient_batches'] == [batch_size, 2]
    assert representation['hsic_skipped_batches'] == 1
    assert [batch['hsic_skipped'] for batch in representation['auxiliary_batches']] == [False, True]
    assert all('hsic_skipped_batches' not in epoch for epoch in readout)
    assert report['three_branch_projection']['score_direction']['training_patients'] == len(data['train_ids']) - 2
    saved_partitions = read_csv(out / 'val_partition.csv')

    validation = runner.load_stream_manifest(data['manifest'], path_views='single_view', include_test=False)['val']
    rotated = torch.arange(len(validation['ids'])).roll(1)
    for selection in ('best', 'last'):
        checkpoint = torch.load(out / f'checkpoint_{selection}.pt', map_location='cpu', weights_only=True)
        predictions = read_csv(out / f'val_predictions_{selection}.csv')
        matched = runner.predict_parity_checkpoint(checkpoint, validation, pairing_strata=strata)
        assert checkpoint['model_kwargs']['interaction_mode'] == 'score_unscreened'
        assert [row['patient_id'] for row in predictions] == validation['ids']
        expected = [[float(row[f'survival_bin_{k}']) for k in range(4)] for row in predictions]
        np.testing.assert_allclose(matched['survival'], expected, rtol=0, atol=1e-7)
        np.testing.assert_allclose(matched['risk'], [float(row['risk']) for row in predictions], rtol=0, atol=1e-7)
        mask = matched['common_mask']
        assert mask.dtype == torch.bool
        assert not mask[0].any()
        assert matched['pairing_reference_count'].tolist() == [0] + [2] * (len(mask) - 1)
        torch.testing.assert_close(matched['common_dimensions'], mask.sum(dim=-1))
        torch.testing.assert_close(matched['private_dimensions'], (~mask).sum(dim=-1))
        assert (matched['private_dimensions'] > 0).all()
        torch.testing.assert_close(matched['logits'], matched['additive_logits'] + matched['interaction_logits'])

        if selection == 'best':
            pathways = checkpoint['pathway_mapping']['pathways']
            expected_rows = [
                (patient, pathway['id'], ''.join(str(int(bit)) for bit in mask[i, j]),
                 int(matched['common_dimensions'][i, j]), int(matched['private_dimensions'][i, j]))
                for i, patient in enumerate(validation['ids'])
                for j, pathway in enumerate(pathways)
            ]
            saved_rows = [
                (row['patient_id'], row['pathway_id'], row['common_mask'],
                 int(row['common_dimensions']), int(row['private_dimensions']))
                for row in saved_partitions
            ]
            assert saved_rows == expected_rows

        ablated = runner.predict_parity_checkpoint(checkpoint, validation, pairing_strata=strata,
                                                    additive_only=True)
        torch.testing.assert_close(ablated['logits'], matched['additive_logits'], rtol=0, atol=0)
        torch.testing.assert_close(ablated['common_mask'], mask, rtol=0, atol=0)
        assert not ablated['interaction_logits'].any()

        mixed = runner.predict_parity_checkpoint(checkpoint, validation, pairing_strata=strata,
                                                  interaction_rna_order=rotated)
        torch.testing.assert_close(mixed['common_mask'], mask, rtol=0, atol=0)
        torch.testing.assert_close(mixed['additive_logits'], matched['additive_logits'], rtol=0, atol=0)
        torch.testing.assert_close(mixed['logits'], mixed['additive_logits'] + mixed['interaction_logits'])
        assert_same_projection_with_permuted_rna(checkpoint, validation, strata, rotated, mixed)


@torch.no_grad()
def assert_same_projection_with_permuted_rna(checkpoint, validation, strata, rotated, mixed):
    model = AdaptiveThreeBranchDenseSurvival(**checkpoint['model_kwargs']).eval()
    model.load_state_dict(checkpoint['model_state'], strict=True)
    budgeted = runner._budget(validation, checkpoint['num_patches'], 'eval', seed=0)
    runner._attach_pairing_strata(budgeted['bags'], strata)
    rna = runner.transform_rna(validation['rna'], checkpoint)
    own, = model.extract_view(budgeted['bags'], rna, checkpoint['patch_chunk_size'], include_fused=False)
    projected = {**own, 'synergy_rna': own['synergy_rna'][rotated]}
    correction = model.interaction_strength * model.adjusted_joint_logits(projected)
    torch.testing.assert_close(mixed['interaction_logits'], correction, rtol=1e-4, atol=1e-6)
