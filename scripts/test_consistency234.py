"""Synthetic tests for the two-view penalty and the four-split training gate."""

import numpy as np
import pytest

from scripts import consistency234 as c


def test_consistency_value_gradient_and_intercept():
    rng = np.random.default_rng(13)
    dx = rng.normal(size=(11, 8))
    theta = rng.normal(size=(dx.shape[1] + 1, 4))
    target = rng.normal(size=theta.size)

    def base_loss(flat):
        diff = flat - target
        return .5 * (diff @ diff), diff

    def reference(flat):
        slopes = flat.reshape(theta.shape)[:-1]
        return base_loss(flat)[0] + np.mean((dx @ slopes) ** 2)

    objective = c.loss_with_consistency(base_loss, dx)
    flat = theta.ravel()
    value, grad = objective(flat)
    assert value == pytest.approx(reference(flat), abs=1e-11)
    step = 1e-5
    expected = [
        (reference(flat + offset) - reference(flat - offset)) / (2 * step)
        for offset in np.eye(flat.size) * step
    ]
    np.testing.assert_allclose(grad, expected, atol=1e-8, rtol=1e-6)

    # Shift each bias differently. Only the base term may react to the shift.
    shifted = flat.copy()
    shifted[-4:] += [1., -2., 3., -4.]
    shifted_value, shifted_grad = objective(shifted)
    penalty = value - base_loss(flat)[0]
    assert shifted_value - base_loss(shifted)[0] == pytest.approx(penalty, abs=1e-11)
    np.testing.assert_allclose(grad[-4:], base_loss(flat)[1][-4:], atol=1e-12)
    np.testing.assert_allclose(shifted_grad[-4:], base_loss(shifted)[1][-4:], atol=1e-12)
    np.testing.assert_allclose(shifted_grad[:-4], grad[:-4], atol=1e-12)


@pytest.mark.parametrize(
    "dc,dnll,drms,expected",
    [
        # Two C ties count as nondecreasing. A tie in mean NLL is allowed.
        ([4, 0, 0, -2], [-1, 0, 0, 1], [0, 0, 1, -2], True),
        ([1, 2, 3, 4], [-1, 0, 0, 0], [-1, 0, 0, 0], True),
        # Violate one condition at a time.
        ([2, 0, 0, -2], [-1, 0, 0, 0], [-1, 0, 0, 0], False),
        ([1, 0, 0, -2], [-1, 0, 0, 0], [-1, 0, 0, 0], False),
        ([4, 4, -1, -1], [-1, 0, 0, 0], [-1, 0, 0, 0], False),
        ([4, 0, 0, -2], [-1, 0, 0, 2], [-1, 0, 0, 0], False),
        ([4, 0, 0, -2], [-1, 0, 0, 0], [-1, 0, 0, 1], False),
        ([4, 0, 0, -2], [-1, 0, 0, 0], [-1, 0, 0, 2], False),
    ],
)
def test_enable_boundaries(dc, dnll, drms, expected):
    # Multiples of 1/32 make the equal-mean cases exact in floating point.
    rows = [
        dict(
            base=dict(c=.5, nll=.875, relative_rms=.5),
            candidate=dict(c=.5 + a / 32, nll=.875 + b / 32, relative_rms=.5 + d / 32),
        )
        for a, b, d in zip(dc, dnll, drms)
    ]
    assert bool(c.enable(rows)) is expected
    assert bool(c.enable(rows[::-1])) is expected
