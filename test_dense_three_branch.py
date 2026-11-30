"""Generated-data tests for paired-view inputs, risk-set projection and checkpoint replay."""
import csv
import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from cancer_dense_model import DensePathwayConfig
from cancer_parity import discrete_nll, discrete_survival
from cancer_rna import transform_rna
from comparison_synthetic import write_synthetic_cohort
from dense_three_features import ThreeBranchDenseSurvival
from dense_three_training import (_entropy_loss, configure_three_branch_stage, fit_three_branch_projection,
                                  risk_set_projection, three_branch_alignment, three_branch_objective)
import train_pathway_parity as runner


class FeatureBag:
    view_source = 'single_view'

    def __init__(self, identity, rows, padding=0):
        self.patient_id = identity
        self.rows = rows
        self.n_patches, self.feature_dim = rows.shape
        self.padding = padding

    def blocks(self, size):
        for start in range(0, self.n_patches, size):
            yield self.patient_id + '.pt', start, min(start + size, self.n_patches)

    def read_block(self, block, names):
        assert tuple(names) == ('features_reference',)
        return (self.rows[block[1]:block[2]],)


def generated_batch(n=12):
    gen = torch.Generator().manual_seed(621)
    return {
        'bags': [FeatureBag(f'gen{i}', torch.randn(5 + i % 3, 4, generator=gen)) for i in range(n)],
        'rna': torch.randn(n, 6, generator=gen),
        'rna_mask': torch.ones(6, dtype=torch.bool),
        'label': torch.arange(n) % 3,
        'censorship': (torch.arange(n) % 2).float(),
    }


def make_model(mode='projected'):
    torch.manual_seed(622)
    return ThreeBranchDenseSurvival(path_dim=4, rna_dim=6, pathway_indices=[[0, 1], [2, 3], [4, 5]],
                                    hidden=8, common=4, local_dim=4, local_common=2, bins=3,
                                    interaction_mode=mode)


def likelihood(logits, batch):
    return discrete_nll(logits, batch['label'], batch['censorship'], alpha=.5)


class ThreeBranchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.saved_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.saved_threads)

    def test_views_noise_replay_padding_and_unimodal_isolation(self):
        batch = generated_batch()
        bags, rna = batch['bags'], batch['rna']
        model = make_model().eval()
        with torch.no_grad():
            reference, a, b = model.extract_view(bags, rna, 4, view_seed=71)
            for original, repeated in zip((reference, a, b), model.extract_view(bags, rna, 4, view_seed=71)):
                for key in original:
                    torch.testing.assert_close(original[key], repeated[key], rtol=0, atol=0)
            for key in ('common_path', 'common_rna', 'private_path', 'private_rna'):
                self.assertFalse(torch.equal(a[key], b[key]), key)
            # Both RNA draws leave masked coordinates untouched. With every coordinate masked
            # this is directly observable in both RNA-only outputs even as pathology varies.
            _, masked_a, masked_b = model.extract_view(bags, rna, 4, view_seed=71,
                                                       rna_mask=torch.zeros_like(batch['rna_mask']))
            for key in ('common_rna', 'private_rna'):
                torch.testing.assert_close(masked_a[key], reference[key])
                torch.testing.assert_close(masked_b[key], reference[key])
            padded = [FeatureBag(bag.patient_id, torch.cat((bag.rows, torch.full((8, 4), 900.))), 8)
                      for bag in bags]
            for original, actual in zip((reference, a, b), model.extract_view(padded, rna, 4, view_seed=71)):
                for key in original:
                    torch.testing.assert_close(actual[key], original[key], msg=key)
            perm = torch.arange(len(bags)).roll(3)
            permuted = model.extract_view(bags, rna[perm], 4)[0]
            for key in ('common_path', 'private_path', 'unimodal_path'):
                torch.testing.assert_close(permuted[key], reference[key])
            for key in ('common_rna', 'private_rna', 'unimodal_rna'):
                torch.testing.assert_close(permuted[key], reference[key][perm])
            self.assertFalse(torch.allclose(permuted['joint'], reference['joint']))
            # Additive main effects cancel in this 2x2 finite difference, even after
            # allowing arbitrary nonlinear operations within each unimodal encoder.
            swapped_bags = [bags[i] for i in perm.tolist()]
            swapped_path = model.extract_view(swapped_bags, rna, 4)[0]
            swapped_both = model.extract_view(swapped_bags, rna[perm], 4)[0]
            contrast = (model.additive_logits(reference) - model.additive_logits(swapped_path)
                        - model.additive_logits(permuted) + model.additive_logits(swapped_both))
            torch.testing.assert_close(contrast, torch.zeros_like(contrast), atol=5e-6, rtol=0)

    def test_projection_oracle_on_different_risk_sets_and_rank_deficient_basis(self):
        # Every stratum contains all four sign combinations, so the product cannot
        # be explained by additive columns. The WSI main effect changes by stratum.
        p = torch.tensor([-1., -1., 1., 1.], dtype=torch.double).repeat(2)
        r = torch.tensor([-1., 1., -1., 1.], dtype=torch.double).repeat(2)
        labels = torch.tensor([0] * 4 + [1] * 4)
        basis = torch.stack((p, r, 2 * p), 1)
        joint = torch.stack((2 + (1 + labels) * p - 3 * r + p * r, 2 * r - p), 1)
        beta, _ = risk_set_projection(basis, joint, labels, bins=2)
        design = torch.cat((torch.ones(8, 1, dtype=p.dtype), basis), 1)
        for k in range(2):
            mask = labels >= k
            residual = joint[mask] - design[mask] @ beta[k].to(p)
            expected = (p * r + (labels - .5) * p) if k == 0 else (p * r)
            torch.testing.assert_close(residual[:, 0], expected[mask], atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(residual[:, 1], torch.zeros_like(residual[:, 1]), atol=1e-6, rtol=0)
            normal_equations = design[mask].T @ residual
            torch.testing.assert_close(normal_equations, torch.zeros_like(normal_equations), atol=1e-5, rtol=0)

    def test_projection_censor_weights_and_unestimable_bins(self):
        basis = torch.tensor([[-2.], [-1.], [0.], [1.], [2.], [3.]], dtype=torch.double)
        joint = basis.square()
        labels = torch.tensor([0, 0, 0, 1, 1, 2])
        censorship = torch.tensor([0., 0., 1., 0., 1., 1.])
        design = torch.cat((torch.ones_like(basis), basis), 1)
        for alpha in (.5, 1.):
            coef, diagnostics = risk_set_projection(basis, joint, labels, bins=4,
                                                   censorship=censorship, alpha=alpha)
            weights = (1 - alpha * censorship).double()
            for k, record in enumerate(diagnostics['bins']):
                keep = (labels >= k) & (weights > 0.)
                self.assertEqual(record['positive_weight_patients'], int(keep.sum()))
                if keep.any():
                    root_weight = weights[keep, None].sqrt()
                    weighted_design = design[keep] * root_weight
                    expected_coef = torch.linalg.pinv(weighted_design) @ (joint[keep] * root_weight)
                    torch.testing.assert_close(coef[k], expected_coef, atol=1e-8, rtol=1e-8)
                if k >= 2:
                    self.assertFalse(record['estimable'])
            self.assertTrue(diagnostics['bins'][0]['estimable'])
        _, additive = risk_set_projection(basis, 2 * basis + 5, labels, bins=4)
        self.assertFalse(any(rec['estimable'] for rec in additive['bins']))

    def test_cross_view_loss_symmetry_and_two_stage_gradients(self):
        batch = generated_batch()
        model = make_model('raw')
        cfg = DensePathwayConfig()
        configure_three_branch_stage(model, 'representation')
        _, a, b = model.extract_view(batch['bags'], batch['rna'], 4, view_seed=81)
        ab = three_branch_alignment(a, b)[0]
        ba = three_branch_alignment(b, a)[0]
        torch.testing.assert_close(ab, ba)
        grads = torch.autograd.grad(ab, (a['joint'], b['joint']), retain_graph=True)
        for grad in grads:
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(grad.abs().sum().item(), 0.)
        loss, _ = three_branch_objective(model, batch, cfg, 4, 81, survival_loss=likelihood,
                                         alignment_weight=.05, stage='representation')
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertIsNone(model.joint_head.weight.grad)
        for name in ('patch_encoder', 'pathways', 'path_common', 'rna_common', 'path_private',
                     'rna_private', 'path_joint', 'rna_joint', 'common_head', 'private_head',
                     'fusion_layer', 'fusion_norm'):
            gradients = [p.grad for p in getattr(model, name).parameters()]
            self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in gradients), name)
            self.assertGreater(sum(g.abs().sum().item() for g in gradients), 0., name)
        model.zero_grad(set_to_none=True)
        configure_three_branch_stage(model, 'interaction')
        loss, _ = three_branch_objective(model, batch, cfg, 4, 81, survival_loss=likelihood,
                                         alignment_weight=.05, stage='interaction')
        loss.backward()
        self.assertGreater(model.joint_head.weight.grad.abs().sum().item(), 0.)
        for par in model.parameters():
            if par is not model.joint_head.weight:
                self.assertIsNone(par.grad)

    def test_entropy_surrogate_matches_reference_score_and_gradient(self):
        # MIIB maximizes an entropy proxy. The local sufficient-statistic solve
        # implements its negative, which is minimized as part of the objective.
        x = torch.randn(7, 5, generator=torch.Generator().manual_seed(624),
                        dtype=torch.double, requires_grad=True)
        z = torch.nn.functional.normalize(x, dim=1)
        with torch.no_grad():
            dots = z @ z.T
            width = (1 - dots).flatten().topk(len(z) ** 2 // 2).values[-1].clamp_min(.1)
            gram = torch.exp(dots / width)
            grad_x = (gram.unsqueeze(-1) * (z.unsqueeze(-2) / width)).sum(-2)
            reference_score = -torch.linalg.inv(gram + .01 * torch.eye(len(z), dtype=z.dtype)) @ grad_x
        expected = (reference_score * z).sum(-1).mean()
        actual = _entropy_loss(x)
        torch.testing.assert_close(actual, expected)
        actual_grad = torch.autograd.grad(actual, x)[0]
        expected_grad = torch.autograd.grad(expected, x)[0]
        torch.testing.assert_close(actual_grad, expected_grad)
        collapsed = torch.ones(6, 3, dtype=torch.double, requires_grad=True)
        collapsed_loss = _entropy_loss(collapsed)
        self.assertTrue(torch.isfinite(collapsed_loss))
        self.assertTrue(torch.isfinite(torch.autograd.grad(collapsed_loss, collapsed)[0]).all())

    def test_projected_predictions_use_train_only_frozen_coefficients(self):
        batch = generated_batch(90)
        model = make_model('projected')
        configure_three_branch_stage(model, 'representation')
        fit_three_branch_projection(model, batch['bags'], batch['rna'], batch['label'], 8, 21)
        configure_three_branch_stage(model, 'interaction')
        model.eval()
        with torch.no_grad():
            torch.manual_seed(623)
            model.joint_head.weight.normal_()
            view = model.extract_view(batch['bags'], batch['rna'], 8)[0]
            contribution = model.logits(view) - model.additive_logits(view)
            self.assertGreater(contribution.std().item(), 0.)
            design = torch.cat((torch.ones(len(batch['bags']), 1), view['basis']), dim=1)
            for k in range(3):
                rows = batch['label'] >= k
                cross = design[rows].T @ contribution[rows, k] / rows.sum()
                torch.testing.assert_close(cross, torch.zeros_like(cross), atol=4e-5, rtol=0)
            saved = {key: val.clone() for key, val in model.state_dict().items()}
            junk = model(batch['bags'][:2], batch['rna'][:2] + 5, 8)
            self.assertTrue(torch.isfinite(junk).all())
            for key, val in model.state_dict().items():
                torch.testing.assert_close(val, saved[key], atol=0, rtol=0)
            # Unsupported risk sets cannot regain a spurious interaction on a new patient.
            model.estimable_bins[1] = False
            new_view = model.extract_view(batch['bags'][:2], batch['rna'][:2] + 5, 8)[0]
            torch.testing.assert_close(model.logits(new_view)[:, 1], model.additive_logits(new_view)[:, 1],
                                       atol=0, rtol=0)
        off = make_model('off')
        configure_three_branch_stage(off, 'interaction')
        with torch.no_grad():
            off.joint_head.weight.fill_(4)
            view = off.extract_view(batch['bags'][:2], batch['rna'][:2], 8)[0]
            torch.testing.assert_close(off.logits(view), off.additive_logits(view))

    def test_generated_cli_reloads_best_and_last_reference_predictions(self):
        self.assertFalse(runner.make_parser().get_default('three_branch'))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = write_synthetic_cohort(root / 'inputs', patients=64, feature_dim=4,
                                          rna_dim=6, pathway_groups=3, seed=81)
            out = root / 'run'
            args = ['train_pathway_parity.py', '--three-branch', '--three-branch-warmup', '1',
                    '--epochs', '3', '--manifest', str(data['manifest']), '--survival-reference',
                    str(data['survival_reference']), '--genes', str(data['genes']), '--pathways',
                    str(data['gmt']), '--out', str(out), '--num-patches', '10', '--patch-chunk-size', '6',
                    '--endpoint', 'SYNTHETIC', '--time-unit', 'months', '--split-name', 'generated']
            with patch.object(sys, 'argv', args), redirect_stdout(io.StringIO()):
                runner.main()
            report = json.loads((out / 'report.json').read_text(encoding='utf-8'))
            self.assertEqual(report['architecture'], 'ThreeBranchDenseSurvival')
            self.assertGreater(report['best_epoch'], 1)
            self.assertEqual(report['last_epoch'], 3)
            cohort = runner.load_stream_manifest(data['manifest'], 'single_view', include_test=False)
            try:
                for selection in ('best', 'last'):
                    ckpt = torch.load(out / f'checkpoint_{selection}.pt', weights_only=True)
                    self.assertEqual(ckpt['epoch'], report[f'{selection}_epoch'])
                    model = ThreeBranchDenseSurvival(**ckpt['model_kwargs'])
                    model.load_state_dict(ckpt['model_state'], strict=True)
                    val = runner._budget(cohort['val'], ckpt['num_patches'], 'eval', 3)
                    rna = transform_rna(val['rna'], ckpt)
                    replay = discrete_survival(runner._predict(model, val, rna, ckpt['patch_chunk_size'])).numpy()
                    with (out / f'val_predictions_{selection}.csv').open(encoding='utf-8', newline='') as fp:
                        rows = list(csv.DictReader(fp))
                    self.assertEqual([row['patient_id'] for row in rows], val['ids'])
                    saved = [[float(row[f'survival_bin_{k}']) for k in range(4)] for row in rows]
                    np.testing.assert_allclose(replay, saved, rtol=0, atol=1e-7)
                    if selection == 'last':
                        # Check the study intervention at the public checkpoint API. Only
                        # the interaction branch should see a different patient's RNA.
                        order = list(range(1, len(rna))) + [0]
                        observed = runner.predict_parity_checkpoint(
                            ckpt, cohort['val'], interaction_rna_order=order)['logits']
                        with torch.no_grad():
                            matched, = model.extract_view(val['bags'], rna, ckpt['patch_chunk_size'])
                            mismatched, = model.extract_view(val['bags'], rna[order], ckpt['patch_chunk_size'])
                            expected = (model.additive_logits(matched)
                                        + model.interaction_strength * model.adjusted_joint_logits(mismatched))
                            wrong = model.logits(mismatched)
                        torch.testing.assert_close(observed, expected, atol=2e-5, rtol=2e-5)
                        self.assertFalse(torch.allclose(observed, wrong))
                        for invalid in (list(range(len(rna))), [0] * len(rna), [len(rna)] + order[1:]):
                            with self.assertRaises(ValueError):
                                runner.predict_parity_checkpoint(ckpt, cohort['val'], interaction_rna_order=invalid)
            finally:
                for split in cohort.values():
                    for bag in split['bags']:
                        bag.close()


if __name__ == '__main__':
    unittest.main()
