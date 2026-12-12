"""Synthetic product-background and frozen readout checks, with no data or cache I/O."""

import numpy as np
import pytest
from scipy.optimize import brentq, minimize
from scipy.special import expit, logsumexp
from threadpoolctl import threadpool_limits
import torch

from comparison_miib import FullQueryMIIB
from scripts.interaction_features import prepare_pool, product_margins
from scripts.paired_interactions import (
    additional_logits,
    frozen_components,
    order_changes,
)
from survival_readout import RIDGE, Readout


@pytest.fixture(scope="module", autouse=True)
def cpu_only():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with threadpool_limits(limits=1), torch.random.fork_rng(devices=[]):
            yield
    finally:
        torch.set_num_threads(previous)


def example(branch):
    torch.random.default_generator.manual_seed(55)
    model = FullQueryMIIB(width=8, rna_dim=13, heads=2).eval()
    path = torch.randn(9, 7, 8) + model.path_type
    rna = model.rna_input(torch.randn(9, 13))
    return getattr(model, branch), path, rna


def all_additive(pool, path, rna, n):
    state = prepare_pool(pool, path, rna)
    margins = product_margins(pool, state, n, bf16=False)
    ix = torch.arange(len(path))
    return margins.additive(ix.repeat_interleave(len(ix)), ix.repeat(len(ix))).view(len(ix), len(ix), -1)


@pytest.mark.parametrize("branch", ["fusion", "synergy"])
@torch.no_grad()
def test_product_margins_match_explicit_cartesian_grid(branch):
    pool, path, rna = example(branch)
    n = 6
    # No cached attention in the oracle. Include all train/validation combinations.
    grid = torch.stack(
        [torch.stack([pool(torch.cat((p, r), dim=0)[None])[0] for r in rna]) for p in path]
    ).double()
    expected = (
        grid[:, :n].mean(1, keepdim=True) + grid[:n, :].mean(0, keepdim=True) - grid[:n, :n].mean((0, 1))
    )
    additive = all_additive(pool, path, rna, n)
    torch.testing.assert_close(additive, expected, rtol=1e-5, atol=2e-6)
    residual = grid - additive
    assert residual[:n, :n].abs().max() > 1e-4
    # Centering holds over training partners even for a held-out query.
    for mean in (residual[:, :n].mean(1), residual[:n, :].mean(0)):
        torch.testing.assert_close(mean, torch.zeros_like(mean), rtol=0, atol=2e-6)


@torch.no_grad()
def test_validation_features_are_not_part_of_the_product_background():
    pool, path, rna = example("fusion")
    n = 6
    before = all_additive(pool, path, rna, n)
    path[7].neg_()
    rna[8].neg_()
    after = all_additive(pool, path, rna, n)
    # The WSI mutation may affect row 7 only, the RNA mutation column 8 only.
    i = torch.arange(len(path))
    unchanged = (i[:, None] != 7) & (i[None, :] != 8)
    torch.testing.assert_close(before[unchanged], after[unchanged], rtol=0, atol=0)
    assert not torch.allclose(before[7, 6], after[7, 6])
    assert not torch.allclose(before[6, 8], after[6, 8])


def frozen_case():
    rng = np.random.default_rng(581)
    names = ("fusion", "synergy", "wsi_cls", "rna_cls", "mean", "std", "rna")
    blocks = {k: rng.normal(size=(12, 3)) for k in names}
    center = {k: rng.normal(size=3) for k in names}
    beta = {k: rng.normal(size=(3, 1)) for k in names}
    head = Readout(center, beta, np.array([-2.0, -1.2, -0.8, -0.6]))
    vectors = {k: {} for k in ("fusion", "synergy")}
    for k in vectors:
        for precision in ("fp32", "mixed"):
            vectors[k][precision + "_full"] = blocks[k] + rng.normal(scale=0.04, size=(12, 3))
            vectors[k][precision + "_interaction"] = rng.normal(scale=0.1, size=(12, 3))
    return head, blocks, vectors


def test_frozen_decomposition_keeps_all_offsets_and_single_modality_terms():
    head, blocks, vectors = frozen_case()
    n = 8
    z, stats = frozen_components(head, blocks, vectors, n)
    cached = head.intercept + sum(
        (x[n:] - head.centers[k]) @ head.coefficients[k] for k, x in blocks.items()
    )
    np.testing.assert_allclose(z["cached"], cached)
    for precision, prefix in (("fp32", ""), ("mixed", "mixed_")):
        adjustment = sum(
            (v[precision + "_full"][n:] - blocks[k][n:]) @ head.coefficients[k]
            for k, v in vectors.items()
        )
        parts = {k: v[precision + "_interaction"][n:] @ head.coefficients[k] for k, v in vectors.items()}
        interaction = sum(parts.values())
        np.testing.assert_allclose(z[prefix + "full"], cached + adjustment)
        np.testing.assert_allclose(z[prefix + "additive"], cached + adjustment - interaction)
        np.testing.assert_allclose(stats[precision]["interaction_sd"], interaction.std())
        np.testing.assert_allclose(stats[precision]["interaction_rms"], np.sqrt((interaction**2).mean()))
        np.testing.assert_allclose(stats[precision]["cache_change_rms"], np.sqrt((adjustment**2).mean()))
        for name, values in parts.items():
            np.testing.assert_allclose(stats[precision][name + "_sd"], values.std())


def test_frozen_reference_handles_zero_variance_and_rejects_malformed_components():
    head, blocks, vectors = frozen_case()
    for beta in head.coefficients.values():
        beta.fill(0)
    z, stats = frozen_components(head, blocks, vectors, 8)
    for logits in z.values():
        np.testing.assert_array_equal(logits, np.tile(head.intercept, (4, 1)))
    for row in stats.values():
        assert row["ratio_sd"] is None and row["interaction_rms"] == 0
    vectors["synergy"]["mixed_interaction"] = np.zeros((12, 1))
    with pytest.raises(ValueError, match="branch features"):
        frozen_components(head, blocks, vectors, 8)


def residual_case():
    rng = np.random.default_rng(72)
    t = np.repeat(np.arange(1, 9), 2)
    e = np.array([1, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 1, 0, 1, 1, 0])
    y = np.repeat(np.arange(4), 4)
    parts = {"fusion": rng.normal(size=(20, 3)), "synergy": rng.normal(size=(20, 2))}
    return parts, t, e, y, rng.normal(scale=0.7, size=20)


def primal_reference(parts, t, e, y, offset):
    """Solve the small ridge Cox problem in feature space by finite differences."""
    n = len(t)
    design = []
    for x in parts.values():
        centered = x - x[:n].mean(0)
        design.append(centered * np.sqrt(0.5 * n / np.square(centered[:n]).sum()))
    x = np.column_stack(design)

    def objective(beta):
        risk = offset[:n] + x[:n] @ beta
        terms = [logsumexp(risk[t >= t[i]]) - risk[i] for i in np.flatnonzero(e)]
        # The secondary readout uses four times the direct Cox ridge.
        return np.mean(terms) + 0.5 * (4 * RIDGE) * (beta @ beta)

    fit = minimize(objective, np.zeros(x.shape[1]), method="BFGS", options={"gtol": 1e-7})
    assert fit.success, fit.message
    risk = offset + x @ fit.x
    intercept = []
    for k in range(4):
        weight = (y >= k) * (0.5 + 0.5 * e)
        events = e[y == k].sum()

        def score(b):
            return weight @ expit(risk[:n] + b) - events + expit(b) - 0.5

        intercept.append(brentq(score, -50.0, 50.0))
    return risk[n:, None] + np.asarray(intercept)


def test_additional_logits_agree_with_independent_primal_fit_with_ties():
    args = residual_case()
    expected = primal_reference(*args)
    actual = additional_logits(*args)
    np.testing.assert_allclose(actual, expected, atol=1e-5, rtol=1e-6)


def test_constant_training_features_preserve_the_direct_risk_differences():
    parts, t, e, y, offset = residual_case()
    n = len(t)
    for x in parts.values():
        x[:n] = 2
    actual = additional_logits(parts, t, e, y, offset)
    adjusted = actual - offset[n:, None]
    np.testing.assert_allclose(adjusted, np.broadcast_to(adjusted[0], actual.shape), rtol=0, atol=1e-12)


def test_validation_features_cannot_refit_extra_coefficients_or_calibration():
    parts, t, e, y, offset = residual_case()
    before = additional_logits(parts, t, e, y, offset)
    parts["fusion"][-1] *= -3
    after = additional_logits(parts, t, e, y, offset)
    np.testing.assert_allclose(after[:-1], before[:-1], rtol=0, atol=1e-10)
    assert not np.allclose(after[-1], before[-1])
    # A validation-only offset change must pass through unchanged to all bins.
    offset[-2] += 2.5
    expected = after.copy()
    expected[-2] += 2.5
    np.testing.assert_allclose(additional_logits(parts, t, e, y, offset), expected, rtol=0, atol=1e-10)


def test_order_changes_count_event_censor_and_prediction_ties():
    time = np.array([1, 2, 2, 3])
    event = np.array([1, 1, 0, 1])
    risks = {
        "additive": np.array([2.0, 2.0, 0.0, 1.0]),
        "full": np.array([3.0, 0.0, 2.0, 1.0]),
    }
    result = order_changes(time, event, risks)
    assert result == dict(pairs=5, improved=1, worsened=2, changed_fraction=0.6)
