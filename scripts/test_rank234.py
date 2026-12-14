"""Synthetic checks of Four's ranking objective and training-only selection."""

import numpy as np
import pytest

from scripts import rank234 as r


# The two events at time 1 are tied with each other and with one censor.
T = np.array([3., 1., 1., 1., 4., 2.])
E = np.array([1., 0., 1., 1., 0., 0.])
Y = np.array([2, 0, 0, 0, 3, 1])
PAIRS = [(0, 4), (2, 0), (2, 1), (2, 4), (2, 5), (3, 0), (3, 1), (3, 4), (3, 5)]


def test_comparable_pairs_with_ties():
    i, j = r.pairs(T.copy(), E.copy())
    assert sorted(zip(i.tolist(), j.tolist())) == PAIRS


def reference(x, theta, factor, alpha):
    """Enumerate observed bin terms and ordered pairs independently."""
    b = theta[:-1]
    z = x @ b + theta[-1]
    nll = 0.
    for row, event, last in zip(z, E, Y):
        for k in range(last + 1):
            signed = -row[k] if event and k == last else row[k]
            nll += (1. if event else .5) * np.logaddexp(0., signed)
    risk = z.mean(axis=1)
    ranking = np.mean([np.logaddexp(0., risk[j] - risk[i]) for i, j in PAIRS])
    penalty = np.sum(b ** 2) + 3 * np.sum((b - b.mean(axis=1, keepdims=True)) ** 2)
    return nll / len(z) + alpha * ranking + .5 * .0075 * factor * penalty


@pytest.mark.parametrize("factor,alpha", [(.25, 2.), (1., .5)])
def test_objective_matches_independent_loss_and_gradient(factor, alpha):
    rng = np.random.default_rng(13)
    x = rng.normal(size=(len(T), 4))
    theta = rng.normal(size=(5, 4))
    loss, grad = r.objective(x, T, E, Y, factor, alpha)(theta.ravel())
    assert loss == pytest.approx(reference(x, theta, factor, alpha), abs=1e-11)
    step = 1e-5
    expected = []
    for offset in np.eye(theta.size) * step:
        delta = offset.reshape(theta.shape)
        expected.append((reference(x, theta + delta, factor, alpha)
                         - reference(x, theta - delta, factor, alpha)) / (2 * step))
    np.testing.assert_allclose(grad, expected, atol=1e-8, rtol=1e-6)


def test_fixed_bins_use_only_order_and_ties_of_event_times():
    rng = np.random.default_rng(13)
    x = rng.normal(size=(len(T), 4))
    theta = rng.normal(size=20)
    loss, grad = r.objective(x, T, E, Y, 1., 2.)(theta)
    p = np.array([4, 3, 0, 2, 5, 1])
    other, other_grad = r.objective(x[p], T[p] ** 3, E[p], Y[p], 1., 2.)(theta)
    assert other == pytest.approx(loss, abs=1e-11)
    np.testing.assert_allclose(other_grad, grad, atol=1e-11)


def test_one_se_uses_leaders_se_then_minimizes_nll():
    rows = [
        dict(mean_c=.75000, se_c=.03125, nll=.88, factor=.25, alpha=2.),
        dict(mean_c=.71875, se_c=.00100, nll=.81, factor=1., alpha=.5),
        dict(mean_c=.71870, se_c=.09900, nll=.70, factor=1., alpha=2.),
        dict(mean_c=.74500, se_c=.01000, nll=.84, factor=.25, alpha=.5),
    ]
    # Include the boundary and exclude a lower NLL just outside it.
    expected = rows[1]
    assert r.select(rows.copy()) == expected
    assert r.select(rows[::-1]) == expected
