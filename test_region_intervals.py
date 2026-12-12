"""Synthetic checks for paired two-view stability intervals."""

import json

import numpy as np
import pytest

from scripts.region_intervals import region_intervals


def _folds():
    rng = np.random.default_rng(301)
    groups = [[2, 2, 8, 19], [8, 8, 2, 3, 3], [3, 2, 19, 2, 8, 2], [19, 3, 3, 2], [3, 8, 19, 19, 2]]
    result = []
    for sites in groups:
        baseline = rng.normal(size=(2, len(sites), 2))
        candidate = baseline.copy()
        candidate[..., 1] = 0.6 * baseline[..., 0] + 0.4 * baseline[..., 1]
        candidate[1, :, 1] += 0.4
        result.append(dict(sites=np.array(sites), baseline=baseline, candidate=candidate))
    return result


def _expanded_score(fold, ix):
    if not len(ix):
        return np.full(2, np.nan)
    result = []
    for model in ("baseline", "candidate"):
        values = []
        for risk in fold[model]:
            a, b = risk[ix].T
            if np.ptp(a) == 0 and np.ptp(b) == 0:
                return np.full(2, np.nan)
            values.append(np.sqrt(np.mean((a - b) ** 2) / ((np.var(a) + np.var(b)) / 2.0)))
        result.append(np.mean(values))
    return np.array(result)


def _check_draws(expanded, report):
    values = np.mean(expanded, axis=0)
    delta = values[:, 1] - values[:, 0]
    valid = delta[np.isfinite(delta)]
    assert 0 < len(valid) < len(delta)
    assert report["valid_repeats"] == len(valid)
    np.testing.assert_allclose(report["interval"], np.quantile(valid, [0.025, 0.975]), atol=1e-12)


def test_matches_explicit_patient_and_joint_site_resamples():
    folds = _folds()
    seed, repeats = 55, 283
    report = region_intervals(folds, repeats, seed)
    json.dumps(report, allow_nan=False)
    rng = np.random.default_rng(seed)
    point, patient = [], []
    for fold in folds:
        n = len(fold["sites"])
        point.append(_expanded_score(fold, np.arange(n)))
        draws = rng.multinomial(n, np.full(n, 1.0 / n), size=repeats)
        patient.append([_expanded_score(fold, np.repeat(np.arange(n), row)) for row in draws])
    a, b = np.mean(point, axis=0)
    np.testing.assert_allclose([report["baseline"], report["candidate"], report["delta"]], [a, b, b - a])
    _check_draws(patient, report["patient"])
    sites = np.unique(np.concatenate([fold["sites"] for fold in folds]))
    draws = rng.multinomial(len(sites), np.full(len(sites), 1.0 / len(sites)), size=repeats)
    expanded = []
    for fold in folds:
        rows = []
        for counts in draws:
            # Each selected site contributes all its patients in every fold.
            ix = np.concatenate([np.flatnonzero(fold["sites"] == s) for s in np.repeat(sites, counts)])
            rows.append(_expanded_score(fold, ix))
        expanded.append(rows)
    _check_draws(expanded, report["site"])


def test_duplicate_seeds_do_not_create_extra_patients():
    folds = _folds()
    original = region_intervals(folds)
    for fold in folds:
        for model in ("baseline", "candidate"):
            fold[model] = np.tile(fold[model], (2, 1, 1))
    repeated = region_intervals(folds)
    for name in ("baseline", "candidate", "delta"):
        assert original[name] == pytest.approx(repeated[name])
    for name in ("patient", "site"):
        assert original[name]["valid_repeats"] == repeated[name]["valid_repeats"]
        np.testing.assert_allclose(original[name]["interval"], repeated[name]["interval"], atol=1e-12)


def test_no_valid_site_draws_when_a_fold_is_missing():
    folds = _folds()
    for i, fold in enumerate(folds):
        fold["sites"][:] = i
    seed = 3
    rng = np.random.default_rng(seed)
    for fold in folds:
        n = len(fold["sites"])
        rng.multinomial(n, np.full(n, 1.0 / n), size=1)
    assert 0 in rng.multinomial(5, np.full(5, 0.2))
    assert region_intervals(folds, 1, seed)["site"] == dict(interval=[None, None], valid_repeats=0)


def test_one_constant_view_is_allowed_and_exactly_equal_views_have_no_error():
    folds = _folds()
    for fold in folds:
        fold["baseline"][:, :, 1] = 0.1
        fold["candidate"][:, :, 1] = fold["candidate"][:, :, 0]
    result = region_intervals(folds, 100)
    assert result["candidate"] == 0
    assert result["delta"] == -result["baseline"] < 0
    assert result["site"]["valid_repeats"] > 0


@pytest.mark.parametrize(
    "updates",
    [
        {"sites": [-1, 2, 3, 4]},
        {"sites": [1.0, 2.0, 3.0, 4.0]},
        {"sites": [1, 2, 3]},
        {"sites": [[1, 2, 3, 4]]},
        {"baseline": np.zeros((2, 4, 2))},
        {"baseline": np.ones((2, 4))},
        {"candidate": np.full((2, 4, 2), np.nan)},
        {"candidate": np.full((2, 4, 2), np.inf)},
        {"candidate": np.zeros((1, 4, 2))},
        {"candidate": np.zeros((2, 4, 3))},
        {"candidate": np.ones((0, 4, 2)), "baseline": np.ones((0, 4, 2))},
    ],
)
def test_invalid_arrays(updates):
    folds = _folds()
    folds[0].update(updates)
    with pytest.raises(ValueError):
        region_intervals(folds, 10)


def test_single_degenerate_seed_rejected():
    folds = _folds()
    folds[1]["candidate"][1, :, :] = [0.1, 0.2]
    with pytest.raises(ValueError, match="variance"):
        region_intervals(folds)


def test_wrong_fold_count_or_inconsistent_seeds():
    folds = _folds()
    with pytest.raises(ValueError):
        region_intervals(folds[:-1])
    for model in ("baseline", "candidate"):
        folds[2][model] = folds[2][model][:1]
    with pytest.raises(ValueError, match="Seed counts"):
        region_intervals(folds)


@pytest.mark.parametrize("repeats", [0, -2, True, 2.5])
def test_invalid_repeats(repeats):
    with pytest.raises(ValueError):
        region_intervals(_folds(), repeats)
