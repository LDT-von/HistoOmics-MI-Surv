"""Synthetic checks for paired validation matching and resampling whole sites."""

import json
from itertools import combinations

import numpy as np
import pytest

from scripts.ssl_matching import matching_summary


def _folds():
    rng = np.random.default_rng(132)
    folds = []
    for sites in (
        [4, 4, 4, 8, 8, 9],
        [4, 9, 4, 9, 9, 10],
        [8, 9, 9, 8],
        [4, 4, 10, 10, 10, 11],
        [4, 4, 4, 11],
    ):
        shape = (2, 2, len(sites), 7)
        folds.append(
            dict(sites=np.array(sites), matched=rng.normal(size=shape), control=rng.normal(size=shape))
        )
    return folds


def _explicit_scores(fold, draw):
    def cosine(a, b):
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

    # Expand whole clusters explicitly. Each extra copy repeats only the
    # original site's patient pairs, irrespective of its size.
    scores = []
    for site in draw:
        for i, j in combinations(np.flatnonzero(fold["sites"] == site), 2):
            pair = np.empty((2, 2, 2))
            for arm, name in enumerate(("matched", "control")):
                for seed, (wsi, rna) in enumerate(fold[name]):
                    original = cosine(wsi[i], rna[i]) + cosine(wsi[j], rna[j])
                    swapped = cosine(wsi[i], rna[j]) + cosine(wsi[j], rna[i])
                    value = original - swapped
                    pair[0, arm, seed] = 0.5 if abs(value) <= 1e-8 else float(value > 0)
                    pair[1, arm, seed] = value
            scores.append(pair)
    return np.mean(scores, axis=0) if scores else None


def _check_summary(actual, expected):
    assert actual["mean"] == pytest.approx(expected.mean())
    np.testing.assert_allclose(actual["per_seed"], expected.mean(axis=0), atol=1e-13)
    np.testing.assert_allclose(actual["per_fold"], expected.mean(axis=1), atol=1e-13)
    np.testing.assert_allclose(actual["per_fold_seed"], expected, atol=1e-13)


def test_matches_explicit_repeated_clusters_across_folds_seeds_and_arms():
    folds = _folds()
    repeats, seed = 97, 9
    actual = matching_summary(folds, repeats=repeats, seed=seed)
    json.dumps(actual, allow_nan=False)
    sites = [4, 8, 9, 10, 11]
    original = np.array([_explicit_scores(f, sites) for f in folds])
    draws = np.random.default_rng(seed).choice(sites, size=(repeats, len(sites)))
    deltas = []
    for draw in draws:
        values = [_explicit_scores(f, draw) for f in folds]
        if all(x is not None for x in values):
            avg = np.mean(values, axis=(0, 3))
            deltas.append(avg[:, 0] - avg[:, 1])
    assert 0 < len(deltas) < repeats
    for m, name in enumerate(("accuracy", "margin")):
        metric = actual[name]
        _check_summary(metric["matched"], original[:, m, 0])
        _check_summary(metric["control"], original[:, m, 1])
        _check_summary(metric["delta"], original[:, m, 0] - original[:, m, 1])
        expected = np.percentile(np.array(deltas)[:, m], [2.5, 97.5])
        np.testing.assert_allclose(metric["site"]["interval"], expected, atol=1e-13)
        assert metric["site"]["valid_repeats"] == len(deltas)
    coverage = actual["coverage"]
    assert coverage["sites"] == 5 and coverage["usable_sites"] == 4
    assert coverage["patients"] == 26 and coverage["usable_patients"] == 22
    assert coverage["pairs"] == 17
    assert [row["pairs"] for row in coverage["per_fold"]] == [4, 4, 2, 4, 3]


def test_hand_counted_pairs_and_normalization():
    # Two sites contribute one and three pairs. The final patient is a singleton.
    wsi = [1, -1, 1, -1, -1, 1]
    rna = [1, -1, -1, 1, 1, 1]
    matched = np.array([[wsi, rna], [wsi, wsi]], dtype=float)[..., None]
    matched *= np.array([1e250, 2e-280, 3, 1e-170, 10, 0.25])[:, None]
    control = np.ones_like(matched)
    fold = dict(sites=np.array([5, 5, 6, 6, 6, 7]), matched=matched, control=control)
    result = matching_summary([fold] * 5, repeats=71)
    # Margins are [4, -4, -4, 0] and [4, 4, 4, 0]. Control always ties.
    assert result["accuracy"]["matched"]["per_seed"] == [0.375, 0.875]
    assert result["accuracy"]["control"]["mean"] == 0.5
    assert result["accuracy"]["delta"]["mean"] == 0.125
    assert result["margin"]["matched"]["per_seed"] == [-1.0, 3.0]
    assert result["margin"]["delta"]["mean"] == 1.0
    assert result["coverage"]["usable_patients"] == 25
    assert result["coverage"]["pairs"] == 20


def test_closed_tolerance_boundary():
    def vectors(epsilon):
        wsi = [[1.0, 0], [-1.0, 0]]
        return np.array([[wsi, [[sign * epsilon / 2, 1], [0, 1]]] for sign in (1, -1)])

    fold = dict(sites=np.array([5, 5]), matched=vectors(1e-8), control=vectors(1.01e-8))
    result = matching_summary([fold] * 5, repeats=8)
    assert result["accuracy"]["matched"]["per_seed"] == [0.5, 0.5]
    assert result["accuracy"]["control"]["per_seed"] == [1.0, 0.0]
    assert result["accuracy"]["delta"]["per_seed"] == [-0.5, 0.5]


def test_identical_arms_have_zero_delta_everywhere():
    folds = _folds()
    for fold in folds:
        fold["control"] = fold["matched"].copy()
    result = matching_summary(folds)
    assert result["repeats"] == 2000 and result["seed"] == 3
    for metric in ("accuracy", "margin"):
        assert result[metric]["site"]["interval"] == [0.0, 0.0]
        assert result[metric]["delta"]["per_fold_seed"] == [[0.0, 0.0]] * 5


def test_large_ids_remain_distinct_across_signed_and_unsigned_folds():
    folds = _folds()
    expected = matching_summary(folds, repeats=39)
    for i, fold in enumerate(folds):
        fold["sites"] = (fold["sites"] + 2**60).astype(np.uint64 if i % 2 else np.int64)
    assert matching_summary(folds, repeats=39) == expected


def test_zero_valid_draws_reported_as_null_endpoints():
    folds = _folds()
    for site, fold in enumerate(folds):
        fold["sites"].fill(site)
    result = matching_summary(folds, repeats=1, seed=3)
    json.dumps(result, allow_nan=False)
    for name in ("accuracy", "margin"):
        assert result[name]["site"] == dict(interval=[None, None], valid_repeats=0)


@pytest.mark.parametrize(
    "bad",
    [
        dict(sites=np.arange(6)),
        dict(sites=np.zeros((6, 1), dtype=int)),
        dict(sites=np.zeros(6)),
        dict(sites=np.ones(7, dtype=int)),
        dict(matched=np.ones((1, 2, 6, 7))),
        dict(control=np.ones((2, 3, 6, 7))),
        dict(matched=np.ones((2, 2, 6, 0))),
        dict(control=np.ones((2, 2, 6, 4), dtype=int)),
        dict(matched=np.full((2, 2, 6, 7), np.nan)),
        dict(control=np.full((2, 2, 6, 7), np.inf)),
    ],
)
def test_invalid_fold(bad):
    folds = _folds()
    folds[0].update(bad)
    with pytest.raises(ValueError):
        matching_summary(folds, repeats=5)


def test_zero_vector_rejected():
    folds = _folds()
    folds[1]["control"][1, 1, 2] = 0
    with pytest.raises(ValueError, match="zero vector"):
        matching_summary(folds)


def test_missing_fold_rejected():
    with pytest.raises(ValueError, match="five"):
        matching_summary(_folds()[:-1])


@pytest.mark.parametrize("args", [{"repeats": 0}, {"repeats": True}, {"seed": -1}, {"seed": 0.5}])
def test_invalid_parameters(args):
    with pytest.raises(ValueError):
        matching_summary(_folds(), **args)
