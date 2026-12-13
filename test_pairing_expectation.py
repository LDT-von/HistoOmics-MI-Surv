"""Explicit enumeration of all joint site permutations for tiny independent test folds."""

import itertools

import numpy as np
import pytest
from sksurv.metrics import concordance_index_censored

from scripts.pairing_expectation import expected_fold


def sample(s):
    n = len(s)
    rng = np.random.default_rng(11)
    r = rng.normal(size=(2, n, n))
    r[0, 0, :] = 0
    r[0, 1, :] = 1e-8
    losses = rng.uniform(size=r.shape)
    r[:, s[:, None] != s] = np.nan
    losses[:, s[:, None] != s] = np.inf
    return dict(
        time=np.array([1.0, 1.0, 2.0, 3.0, 4.0, 4.0]),
        event=np.array([1, 0, 1, 1, 0, 1]),
        sites=s,
        risks={"x": r},
        losses={"x": losses},
    )


@pytest.mark.parametrize(
    "sites", [[0, 1, 2, 3, 4, 5], [6, 6, 6, 6, 6, 6], [1, 2, 3, 1, 3, 1], [1, 2, 3, 1, 2, 3]]
)
def test_exact_against_all_admissible_permutations(sites):
    s = np.array(sites)
    f = sample(s)
    stats = expected_fold(f, "x")
    e, t = f["event"], f["time"]
    for seed in range(2):
        scores = []
        losses = []
        for idx in itertools.permutations(range(len(s))):
            if not np.array_equal(s[list(idx)], s):
                continue
            r = f["risks"]["x"][seed, np.arange(len(s)), list(idx)]
            scores.append(concordance_index_censored(e.astype(bool), t, r)[0])
            losses.append(f["losses"]["x"][seed, np.arange(len(s)), list(idx)].mean())
        assert stats["observed_c"][seed] == pytest.approx(scores[0])
        assert stats["expected_c"][seed] == pytest.approx(np.mean(scores))
        assert stats["expected_nll"][seed] == pytest.approx(np.mean(losses))
        assert stats["rise_nll"][seed] == pytest.approx(np.mean(losses) - losses[0])
        assert stats["within_contribution"][seed] + stats["across_contribution"][seed] == pytest.approx(
            scores[0] - np.mean(scores)
        )
        if len(set(s)) == 1:
            assert stats["across_contribution"][seed] == 0
        if len(set(s)) == len(s):
            assert stats["within_contribution"][seed] == 0


def test_donor_only_within_site_is_chance_and_recipient_only_is_invariant():
    f = sample(np.ones(6))
    scores = np.array([0.0, 1.0, 2.0, 3.0, 5.0, 5.0])
    f["risks"]["x"] = np.broadcast_to(scores, (2, 6, 6))
    assert np.allclose(expected_fold(f, "x")["expected_c"], 0.5)
    f["risks"]["x"] = np.broadcast_to(scores[:, None], (2, 6, 6))
    assert np.allclose(expected_fold(f, "x")["drop_c"], 0)


def test_missing_allowed_value_and_missing_events_raise():
    f = sample(np.ones(6))
    f["risks"]["x"][0, 1, 3] = np.nan
    with pytest.raises(ValueError):
        expected_fold(f, "x")
    f = sample(np.ones(6))
    f["event"] *= 0
    with pytest.raises(ValueError):
        expected_fold(f, "x")
