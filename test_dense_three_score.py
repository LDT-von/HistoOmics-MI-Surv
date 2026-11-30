import unittest

import torch

from cancer_parity import discrete_nll
from dense_three_features import ThreeBranchDenseSurvival
from dense_three_score import SurvivalScoreInteraction, _training_score
from dense_three_training import fit_three_branch_projection


class SurvivalScoreInteractionTests(unittest.TestCase):
    def test_failed_risk_projection_preserves_fitted_direction_and_coefficients(self):
        model = ThreeBranchDenseSurvival(2, 2, [[0], [1]], hidden=4, common=2, local_dim=4,
                                         local_common=2, bins=2, interaction_mode='rank_one_cov')
        generator = torch.Generator().manual_seed(22)
        n = 48
        features = torch.randn(n, 2, 4, generator=generator)
        reference = {'basis': torch.randn(n, model.basis_dim, generator=generator),
                     'joint': torch.zeros(n, 4), 'synergy_path': features,
                     'synergy_rna': features.clone()}
        bags, rna, labels = list(range(n)), torch.zeros(n, 2), torch.arange(n) % 2
        fit_three_branch_projection(model, bags, rna, labels, 4, 16, reference_views=reference)
        saved = {key: value.clone() for key, value in model.state_dict().items()}
        modified = dict(reference, synergy_path=features + 3)
        with self.assertRaises(ValueError):
            fit_three_branch_projection(model, bags, rna, labels + 2, 4, 16, reference_views=modified)
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, saved[key], rtol=0, atol=0)

    def test_loss_direction_after_weighted_risk_projection(self):
        generator = torch.Generator().manual_seed(103)
        n, bins = 32, 4
        basis = torch.randn(n, 2, dtype=torch.float64, generator=generator)
        basis = torch.column_stack((basis, 2 * basis[:, 0]))
        z = torch.randn(n, dtype=torch.float64, generator=generator)
        offset = torch.randn(n, bins, dtype=torch.float64, generator=generator)
        labels = torch.arange(n) % bins
        censor = (torch.arange(n) % 3 == 1).double()
        alpha = .75
        # Two likelihood factors are already clipped, even though the patients
        # remain in the corresponding risk sets for the feature projection.
        offset[1, 0], offset[0, 0] = 40., -40.
        score, _ = _training_score(basis, offset, labels, censor, alpha)
        design = torch.cat((torch.ones_like(z[:, None]), basis), dim=1)
        projected = torch.zeros_like(offset)
        for k in range(bins):
            keep = labels >= k
            root = (1 - alpha * censor[keep]).sqrt()
            x = root[:, None] * design[keep]
            coef = torch.linalg.pinv(x, rtol=1e-6) @ (root * z[keep])
            projected[keep, k] = z[keep] - design[keep] @ coef
        eps = 1e-5
        minus = discrete_nll(offset - eps * projected, labels, censor, alpha, reduction='sum')
        plus = discrete_nll(offset + eps * projected, labels, censor, alpha, reduction='sum')
        self.assertAlmostEqual((score @ z).item(), ((minus - plus) / (2 * eps)).item(), places=7)

    def test_supervised_direction_preserves_known_product_and_checkpoint(self):
        n, pathways, width = 256, 3, 4
        rng = torch.Generator().manual_seed(56)
        p = (2 * (torch.arange(n) % 2) - 1).float()
        g = (2 * ((torch.arange(n) // 2) % 2) - 1).float()
        path = torch.randn(n, pathways, width, generator=rng)
        rna = torch.randn(n, pathways, width, generator=rng)
        path[:, 2, 1], rna[:, 2, 3] = p, g
        # Plant a stronger label-free relation on pathway 1 than pathway 2.
        rna[:, 1] = path[:, 1]
        basis = torch.column_stack((p, g))
        labels, censor = torch.zeros(n, dtype=torch.long), (p != g).float()
        offset = torch.zeros(n, 1)
        model = SurvivalScoreInteraction(pathways, width)
        with torch.inference_mode():
            diag = model.fit(path, rna, basis, offset, labels, censor, .5)
        self.assertTrue(diag['active'])
        self.assertEqual(diag['selected_pathway'], 2)
        self.assertEqual(diag['screening_fraction'], 1 / 32)
        z = model(path, rna)
        self.assertGreater(torch.corrcoef(torch.stack((p * g, z[:, 0])))[0, 1].item(), .90)
        fresh = SurvivalScoreInteraction(pathways, width)
        fresh.load_state_dict(model.state_dict(), strict=True)
        torch.testing.assert_close(fresh(path[:17], rna[:17]), z[:17], rtol=0, atol=0)
        self.assertEqual(list(fresh.parameters()), [])
        control = fresh.fit_covariance(path, rna)
        self.assertTrue(control['active'])
        self.assertEqual(control['selected_pathway'], 1)
        self.assertEqual(control['permutations'], 0)

    def test_saturated_missing_risk_set_and_zero_weight(self):
        n = 8
        path = torch.arange(n * 4).reshape(n, 1, 4).float()
        model = SurvivalScoreInteraction(1, 4)
        labels = torch.zeros(n)
        censor = (torch.arange(n) % 2).float()
        basis = torch.eye(n)
        result = model.fit(path, path, basis, torch.zeros(n, 3), labels, censor, 1., screen=False)
        self.assertEqual(result['risk_set_bins'][0], {'positive_weight_patients': 4, 'rank': 4})
        self.assertEqual(result['risk_set_bins'][1]['rank'], 0)
        self.assertFalse(result['active'])
        self.assertEqual(result['score_rms'], 0.)
        self.assertEqual(torch.count_nonzero(model(path, path)).item(), 0)

    def test_screen_suppresses_a_small_nonzero_direction(self):
        row = torch.arange(64)
        p, g, target = ((2 * ((row // k) % 2) - 1).double() for k in (1, 2, 4))
        path = p[:, None, None]
        rna = (g + .01 * p * target)[:, None, None]
        m = SurvivalScoreInteraction(1, 1)
        inputs = (path, rna, torch.zeros(64, 1), torch.zeros(64, 1),
                  torch.zeros(64), (target < 0).float(), 0.)
        unfiltered = m.fit(*inputs, screen=False)
        self.assertTrue(unfiltered['active'])
        filtered = m.fit(*inputs)
        self.assertEqual(filtered['observed_spectral_norm'], unfiltered['observed_spectral_norm'])
        self.assertGreater(filtered['screening_fraction'], .05)
        self.assertFalse(filtered['active'])
        self.assertEqual(torch.count_nonzero(m(path, rna)).item(), 0)

    def test_constant_input_and_failed_refit_are_safe(self):
        torch.manual_seed(91)
        path = torch.randn(33, 2, 3)
        rna = torch.full_like(path, .17)
        m = SurvivalScoreInteraction(2, 3)
        self.assertFalse(m.fit_covariance(path, rna)['active'])
        self.assertEqual(m.fit_covariance(path, rna)['observed_spectral_norm'], 0.)
        m.fit_covariance(path, path)
        baseline = m(path, path).clone()
        invalid = path.clone()
        invalid[1, 1, 0] = float('inf')
        with self.assertRaises(ValueError):
            m.fit_covariance(path, invalid)
        torch.testing.assert_close(m(path, path), baseline)
        with self.assertRaises(ValueError):
            m.fit(path, path, path[:, 0], torch.zeros(len(path), 2), torch.full((len(path),), 2),
                  torch.zeros(len(path)), .5)


if __name__ == '__main__':
    unittest.main()
