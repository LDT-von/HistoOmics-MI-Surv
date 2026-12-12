"""Checks against explicit patient resampling and scalar scikit-survival scores."""

import json

import numpy as np
import pytest
from sksurv.metrics import concordance_index_censored

from scripts.seed_bootstrap import paired_seed_interval


def _folds():
    return [
        dict(
            time=np.array([1.0, 1.0, 1.0, 3.0, 4.0]),
            event=np.array([1, 0, 1, 0, 1]),
            baseline=np.array([[1, 1, 2, 3, 0], [0, 1, 0, 1, 1]]),
            candidate=np.array([[3, 2, 1, 0, 0], [1e-8, 0, 1.1e-8, 0, 1]]),
        ),
        dict(
            time=np.array([3.0, 1.0, 4.0, 6.0, 4.0, 5.0]),
            event=np.array([1, 1, 0, 0, 1, 0]),
            baseline=np.array([[3, 4, 1, 3, 0, 1], [2, 1, 0, 4, 1, 2]]),
            candidate=np.array([[2, 1, 0, 0, 1, 3], [1, 2, 0, 1, 0, 1]]),
        ),
    ]


def _expanded_delta(fold, ix):
    t, e = fold["time"][ix], fold["event"][ix].astype(bool)
    if not any(
        (t[i] < t[j]) or (t[i] == t[j] and not e[j]) for i in np.flatnonzero(e) for j in range(len(t))
    ):
        return np.full(len(fold["baseline"]), np.nan)

    def score(x):
        return concordance_index_censored(e, t, x[ix], tied_tol=1e-8)[0]

    return np.array([score(b) - score(a) for a, b in zip(fold["baseline"], fold["candidate"])])


def test_paired_seed_interval_matches_explicit_patient_resampling():
    folds = _folds()
    seed, repeats = 33, 302
    rng = np.random.default_rng(seed)
    points, expanded = [], []
    for fold in folds:
        n = len(fold["event"])
        points.append(_expanded_delta(fold, np.arange(n)))
        counts = rng.multinomial(n, np.full(n, 1.0 / n), size=repeats)
        expanded.append([_expanded_delta(fold, np.repeat(np.arange(n), c)) for c in counts])
    per_seed = np.mean(points, axis=0)
    macro = np.mean(expanded, axis=(0, 2))
    valid = macro[np.isfinite(macro)]
    assert 0 < len(valid) < repeats
    result = paired_seed_interval(folds, repeats=repeats, seed=seed)
    assert result["valid_repeats"] == len(valid)
    np.testing.assert_allclose(result["per_seed_delta"], per_seed, atol=1e-14)
    assert result["delta"] == pytest.approx(per_seed.mean())
    np.testing.assert_allclose(
        [result["lower"], result["upper"]], np.quantile(valid, [0.025, 0.975]), atol=1e-14
    )
    json.dumps(result, allow_nan=False)


def test_duplicate_seeds_do_not_create_extra_patients():
    folds = _folds()
    original = paired_seed_interval(folds)
    for fold in folds:
        for key in ("baseline", "candidate"):
            fold[key] = np.tile(fold[key], (3, 1))
    repeated = paired_seed_interval(folds)
    for k in ("delta", "lower", "upper", "valid_repeats"):
        assert repeated[k] == pytest.approx(original[k])
    np.testing.assert_allclose(repeated["per_seed_delta"], original["per_seed_delta"] * 3)


def test_tied_failure_censor_only_pair_and_no_valid_draws():
    fold = dict(time=[1, 1], event=[1, 0], baseline=[[0, 1]], candidate=[[1, 0]])
    result = paired_seed_interval([fold], repeats=50)
    assert result["delta"] == result["lower"] == result["upper"] == 1.0
    assert result["per_seed_delta"] == [1.0]
    seed = next(i for i in range(100) if np.random.default_rng(i).multinomial(2, [0.5, 0.5])[0] != 1)
    result = paired_seed_interval([fold], repeats=1, seed=seed)
    assert result["valid_repeats"] == 0
    assert result["lower"] is result["upper"] is None


@pytest.mark.parametrize("repeats", [0, -1, 3.5, True])
def test_invalid_repeats(repeats):
    with pytest.raises(ValueError):
        paired_seed_interval(_folds(), repeats=repeats)


@pytest.mark.parametrize(
    "updates",
    [
        {"event": [0] * 5},
        {"event": [1, 1, 2, 0, 0]},
        {"time": [1, 2, np.nan, 4, 5]},
        {"candidate": np.zeros((1, 5))},
        {"candidate": np.full((2, 5), np.inf)},
        {"baseline": np.zeros(5)},
        {"baseline": np.zeros((0, 5)), "candidate": np.zeros((0, 5))},
    ],
)
def test_invalid_fold(updates):
    with pytest.raises(ValueError):
        paired_seed_interval([dict(_folds()[0], **updates)], repeats=10)


def test_empty_or_inconsistent_folds():
    with pytest.raises(ValueError):
        paired_seed_interval([])
    a, b = _folds()
    with pytest.raises(ValueError):
        paired_seed_interval(
            [a, dict(b, baseline=b["baseline"][:1], candidate=b["candidate"][:1])], repeats=10
        )
