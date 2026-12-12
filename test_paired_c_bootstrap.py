import json

import numpy as np
import pytest
from sksurv.metrics import concordance_index_censored

from scripts.paired_c_bootstrap import paired_interval


def _delta(fold, ix):
    def score(key):
        return concordance_index_censored(
            fold["event"][ix].astype(bool), fold["time"][ix], fold[key][ix], tied_tol=1e-8
        )[0]

    return score("candidate") - score("baseline")


def test_macro_matches_sksurv_with_ties_and_unequal_folds():
    folds = [
        dict(
            time=np.array([1, 1, 1, 2, 3, 3, 4, 5]),
            event=np.array([1, 1, 0, 1, 1, 0, 1, 0]),
            baseline=np.array([2.0, 1.0, 2.0, 2.0, 3.0, 2.0, 5.0, 5.0]),
            candidate=np.array([1e-8, 0.0, 0.0, 3.0, 3.0, 3.0 + 1.1e-8, 1.0, -1.0]),
        ),
        dict(time=np.arange(6), event=np.ones(6), baseline=-np.arange(6), candidate=np.arange(6)),
    ]
    result = paired_interval(folds, repeats=300, seed=23)
    assert result == paired_interval(folds, repeats=300, seed=23)
    assert result["delta"] == pytest.approx(np.mean([_delta(f, slice(None)) for f in folds]))
    json.dumps(result, allow_nan=False)

    # Independently expand the same draws into repeated patient rows.
    rng = np.random.default_rng(23)
    draws = []
    for fold in folds:
        n = len(fold["event"])
        values = []
        for counts in rng.multinomial(n, np.full(n, 1.0 / n), size=300):
            ix = np.repeat(np.arange(n), counts)
            t, e = fold["time"][ix], fold["event"][ix].astype(bool)
            valid = np.any(e[:, None] & ((t[:, None] < t) | ((t[:, None] == t) & ~e)))
            values.append(_delta(fold, ix) if valid else np.nan)
        draws.append(values)
    valid = np.mean(draws, axis=0)
    valid = valid[np.isfinite(valid)]
    assert result["valid_repeats"] == len(valid)
    np.testing.assert_allclose([result["lower"], result["upper"]], np.quantile(valid, [0.025, 0.975]))


def test_same_time_event_vs_censor_only_and_invalid_draws():
    fold = dict(time=[5, 5], event=[1, 0], candidate=[1, 0], baseline=[0, 1])
    result = paired_interval([fold], repeats=100)
    assert 0 < result["valid_repeats"] < 100
    assert result["delta"] == result["lower"] == result["upper"] == 1.0
    fold["event"] = [1, 1]
    with pytest.raises(ValueError, match="comparable"):
        paired_interval([fold])


def test_rejects_invalid_input():
    fold = dict(time=[1, 2], event=[1, 0], candidate=[1, 0], baseline=[0, 1])
    for patch in [
        dict(time=[1]),
        dict(event=[0, 2]),
        dict(candidate=[0, np.nan]),
        dict(baseline=[[0], [1]]),
    ]:
        with pytest.raises(ValueError):
            paired_interval([{**fold, **patch}])
    with pytest.raises(ValueError):
        paired_interval([])
