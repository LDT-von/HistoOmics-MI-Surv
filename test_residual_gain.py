"""Numerical checks for residual readouts with the direct predictor held fixed."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

from scripts.residual_gain import RESIDUAL, fit_residual, predict, product_gram
from survival_readout import feature_blocks


def test_gram_fit_matches_explicit_breslow_with_fixed_offset():
    g = np.random.default_rng(72)
    x = g.normal(size=(17, 5))
    offset = g.normal(size=17)
    t = np.array([1, 1, 1, 2, 3, 3, 4, 5, 6, 7, 8, 9])
    e = np.array([1, 0, 1, 1, 0, 1, 0, 0, 1, 1, 1, 1])
    n = len(t)

    def objective(beta):
        risk = offset[:n] + x[:n] @ beta
        nll = np.mean([logsumexp(risk[t >= t[i]]) - risk[i] for i in np.flatnonzero(e)])
        return nll + 0.5 * RESIDUAL * (beta @ beta)

    explicit = minimize(objective, np.zeros(5), method="BFGS", tol=1e-8)
    gram = x @ x[:n].T
    inc = fit_residual(gram, t, e, offset)
    np.testing.assert_allclose(inc, x @ explicit.x, atol=2e-6, rtol=0)
    np.testing.assert_allclose(inc, fit_residual(gram, t, e, offset + 10), atol=2e-6, rtol=0)
    np.testing.assert_array_equal(fit_residual(gram * 0, t, e, offset), np.zeros_like(offset))


def test_product_matches_explicit_outer_product():
    g = np.random.default_rng(55)
    n = 10
    blocks = {k: g.normal(size=(15, w)) for k, w in [("mean", 3), ("std", 3), ("rna", 5)]}

    def scale(x):
        z = x - x[:n].mean(0)
        return z / np.sqrt(np.square(z[:n]).sum() / n)

    wsi = np.c_[scale(blocks["mean"]), scale(blocks["std"])] / np.sqrt(2)
    features = np.einsum("ni,nj->nij", wsi, scale(blocks["rna"])).reshape(15, -1)
    z = scale(features)
    np.testing.assert_allclose(product_gram(blocks, n), z @ z[:n].T, atol=1e-12, rtol=0)


def test_other_validation_rows_do_not_change_predictions():
    g = np.random.default_rng(27)
    blocks = feature_blocks(*(g.normal(size=(24, d)) for d in (16, 11, 4, 4)))
    t = np.arange(1, 21, dtype=float)
    e = np.array([1, 1, 0, 1, 0] * 4)
    before = predict(blocks, t, e)
    for x in blocks.values():
        x[21:] *= -100
    after = predict(blocks, t, e)
    for name in before:
        np.testing.assert_allclose(before[name][:21], after[name][:21], atol=1e-9, rtol=0)
