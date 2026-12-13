"""Synthetic scalar-reference checks for paired bag-coverage interactions."""

import json

import numpy as np
import pytest
from sksurv.metrics import concordance_index_censored

from scripts.coverage_intervals import coverage_intervals


def _folds():
    rng = np.random.default_rng(142)
    groups = [[2, 3, 3, 7], [2, 7, 7, 2, 3], [9, 3, 7, 7, 2, 9], [3, 3, 7, 7, 2], [7, 2, 7, 3]]
    folds = []
    for sites in groups:
        n = len(sites)
        risks = rng.normal(size=(2, 4, n))
        risks[0, :, 0] = [0.0, 1e-8, 1.1e-8, -1.1e-8]
        risks[0, :, 1] = 0.0
        folds.append(
            dict(
                sites=np.array(sites),
                time=np.array([1.0, 1.0, 1.0, 2.0, 3.0, 4.0])[:n],
                event=np.array([1, 0, 1, 0, 1, 1])[:n],
                risks=risks,
                losses=rng.uniform(size=risks.shape),
            )
        )
    return folds


def _explicit(fold, ix):
    """Expand actual rows, score each condition independently and then contrast."""
    t, e = fold["time"][ix], fold["event"][ix].astype(bool)
    scores = np.full((2, len(fold["risks"]), 4), np.nan)
    if len(ix):
        scores[1] = fold["losses"][:, :, ix].mean(axis=2)
    if any(
        (t[i] < t[j]) or (t[i] == t[j] and not e[j]) for i in np.flatnonzero(e) for j in range(len(t))
    ):
        for s, risks in enumerate(fold["risks"]):
            for k, r in enumerate(risks):
                scores[0, s, k] = concordance_index_censored(e, t, r[ix], tied_tol=1e-8)[0]
    return scores @ np.array([1.0, -1.0, -1.0, 1.0])


def test_scalar_reference_and_globally_shared_site_draws():
    folds = _folds()
    seed, repeats = 61, 63
    result = coverage_intervals(folds, repeats, seed)
    json.dumps(result, allow_nan=False)
    rng = np.random.default_rng(seed)
    points, patient, site = [], [], []
    for f in folds:
        n = len(f["sites"])
        points.append(_explicit(f, np.arange(n)))
        counts = rng.multinomial(n, np.full(n, 1.0 / n), size=repeats)
        patient.append([_explicit(f, np.repeat(np.arange(n), row)) for row in counts])
    ids = np.unique(np.concatenate([f["sites"] for f in folds]))
    draws = rng.multinomial(len(ids), np.full(len(ids), 1.0 / len(ids)), size=repeats)
    for f in folds:
        rows = []
        for counts in draws:
            ix = np.concatenate([np.flatnonzero(f["sites"] == s) for s in np.repeat(ids, counts)])
            rows.append(_explicit(f, ix))
        site.append(rows)
    for j, metric in enumerate(("c", "nll")):
        report = result[metric]
        values = np.asarray(points)[:, j]
        np.testing.assert_allclose(report["delta"], values.mean(), atol=1e-13)
        np.testing.assert_allclose(report["fold_deltas"], values.mean(axis=1), atol=1e-13)
        np.testing.assert_allclose(report["per_seed_delta"], values.mean(axis=0), atol=1e-13)
        for kind, expanded in (("patient", patient), ("site", site)):
            macro = np.mean(np.asarray(expanded)[:, :, j, :], axis=(0, 2))
            valid = macro[np.isfinite(macro)]
            assert len(valid) == report[kind]["valid_repeats"] > 0
            np.testing.assert_allclose(
                report[kind]["interval"], np.quantile(valid, [0.025, 0.975]), atol=1e-13
            )


def test_perfect_reversal_tied_times_and_distinct_validity_rules():
    fold = dict(
        sites=np.array([3, 9]),
        time=np.array([1.0, 1.0]),
        event=np.array([1, 0]),
        risks=np.array([[[1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [1.0, 0.0]]]),
        losses=np.array([[[0.0, 0.0], [1.0, 1.0], [1.0, 1.0], [0.0, 0.0]]]),
    )
    report = coverage_intervals([fold] * 5)
    for metric, delta in (("c", 2.0), ("nll", -2.0)):
        assert report[metric]["delta"] == delta
        for mode in ("patient", "site"):
            assert report[metric][mode]["interval"] == [delta, delta]
    for mode in ("patient", "site"):
        assert 0 < report["c"][mode]["valid_repeats"] < 2000
        assert report["nll"][mode]["valid_repeats"] == 2000


def test_identical_conditions_give_exact_zero():
    folds = _folds()
    for f in folds:
        for k in ("risks", "losses"):
            f[k][:] = f[k][:, :1]
    report = coverage_intervals(folds)
    for scores in report.values():
        assert scores["delta"] == 0.0
        assert scores["fold_deltas"] == [0.0] * 5
        assert scores["per_seed_delta"] == [0.0] * 2
        for mode in ("patient", "site"):
            assert scores[mode]["interval"] == [0.0, 0.0]


def test_duplicating_all_seeds_keeps_intervals_unchanged():
    folds = _folds()
    first = coverage_intervals(folds)
    for fold in folds:
        for key in ("risks", "losses"):
            fold[key] = np.tile(fold[key], (2, 1, 1))
    second = coverage_intervals(folds)
    for metric in ("c", "nll"):
        a, b = first[metric], second[metric]
        assert a["delta"] == pytest.approx(b["delta"])
        np.testing.assert_allclose(a["fold_deltas"], b["fold_deltas"], atol=1e-13)
        np.testing.assert_allclose(a["per_seed_delta"] * 2, b["per_seed_delta"], atol=1e-13)
        for mode in ("patient", "site"):
            assert a[mode]["valid_repeats"] == b[mode]["valid_repeats"]
            np.testing.assert_allclose(a[mode]["interval"], b[mode]["interval"], atol=1e-13)


def test_missing_fold_invalidates_both_metrics():
    folds = _folds()
    for i, fold in enumerate(folds):
        fold["sites"][:] = i
    seed = 3
    rng = np.random.default_rng(seed)
    for fold in folds:
        n = len(fold["sites"])
        rng.multinomial(n, np.full(n, 1.0 / n), size=1)
    assert 0 in rng.multinomial(5, np.full(5, 0.2))
    report = coverage_intervals(folds, 1, seed)
    for scores in report.values():
        assert scores["site"] == dict(interval=[None, None], valid_repeats=0)


@pytest.mark.parametrize(
    "updates",
    [
        {"sites": [1.0, 2.0, 3.0, 4.0]},
        {"sites": [-1, 0, 1, 2]},
        {"sites": [1, 2, 3]},
        {"event": [1, 0, 0, 3]},
        {"event": [0] * 4},
        {"event": [1] * 4, "time": [5] * 4},
        {"time": [1, 2, 3, np.inf]},
        {"time": [-1, 2, 3, 4]},
        {"risks": np.zeros((2, 3, 4))},
        {"losses": np.ones((1, 4, 4))},
        {"risks": np.full((2, 4, 4), np.nan)},
        {"losses": np.full((2, 4, 4), np.inf)},
        {"risks": np.zeros((0, 4, 4)), "losses": np.zeros((0, 4, 4))},
    ],
)
def test_invalid_values(updates):
    folds = _folds()
    folds[0].update(updates)
    with pytest.raises(ValueError):
        coverage_intervals(folds, 10)


def test_inconsistent_folds():
    folds = _folds()
    with pytest.raises(ValueError):
        coverage_intervals(folds[:-1], 10)
    for key in ("risks", "losses"):
        folds[1][key] = folds[1][key][:1]
    with pytest.raises(ValueError, match="Seed counts"):
        coverage_intervals(folds, 10)


@pytest.mark.parametrize("repeats", [0, -1, True, 1.5])
def test_invalid_repeats(repeats):
    with pytest.raises(ValueError):
        coverage_intervals(_folds(), repeats)
