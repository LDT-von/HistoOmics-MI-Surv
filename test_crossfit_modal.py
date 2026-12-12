"""Synthetic contracts for crossfit_modal. No access to patient data."""

import numpy as np
import pytest
import torch

from scripts.crossfit_modal import (
    ALPHA,
    build_maps,
    decompose,
    evaluate,
    features,
    fit_blocks,
    kernel_map,
    permutations,
    predict_raw,
    site_folds,
)


@pytest.fixture
def cohort():
    rng = np.random.default_rng(4)
    sites = np.repeat(np.arange(11), 4)
    n = len(sites)
    x = rng.normal(size=(n, 6)).astype(np.float32)
    raw = dict(
        rna=torch.from_numpy(x),
        mean=x[:, :3] + rng.normal(size=(n, 3)),
        std=np.exp(0.2 * x[:, 3:]),
    )
    return raw, sites


def test_kernel_agrees_with_primal_and_fixed_training_mean(cohort):
    raw, _ = cohort
    x, q = raw["mean"][:30], raw["mean"][30:]
    y = raw["std"][:30].astype(np.float64)
    h, diag = kernel_map(dict(x=x), dict(x=q), dict(x=1.0))
    center = x.mean(0)
    scale = np.sqrt(np.square(x - center).sum() / len(x))
    a = (x - center) / scale
    reg = a.T @ a + ALPHA * np.eye(a.shape[1])
    beta = np.linalg.solve(reg, a.T @ (y - y.mean(0)))
    expected = y.mean(0) + (q - center) @ beta / scale
    np.testing.assert_allclose(h @ y, expected, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(h.sum(1), 1.0)
    assert 0.0 < diag["df"] < a.shape[1]
    assert 0.0 < diag["max_leverage"] < 1.0


def test_permutations_are_site_preserving_and_reciprocal():
    sites = np.array([2, 2, 2, 2, 5, 5, 9])
    ids = np.arange(len(sites))
    results = permutations(sites, np.random.default_rng(8), 20)
    assert len(results) == 21
    np.testing.assert_array_equal(results[0], ids)
    targets = {k: ids[:, None].astype(float) for k in ("mean", "std", "rna")}
    maps = [(ids, ids, np.eye(len(ids)), np.eye(len(ids)))]
    for p in results[1:]:
        np.testing.assert_array_equal(sites[p], sites)
        np.testing.assert_array_equal(np.sort(p), ids)
        assert p[-1] == 6 and (p[:-1] != ids[:-1]).all()
        out = predict_raw(targets, maps, p)
        np.testing.assert_array_equal(out["rna"][:, 0], p)
        np.testing.assert_array_equal(out["mean"][p, 0], ids)
        np.testing.assert_array_equal(out["std"][p, 0], ids)


def test_no_self_prediction_or_site_leakage(cohort):
    raw, sites = cohort
    train, val = np.arange(40), np.arange(40, 44)
    maps, diagnostics = build_maps(raw, train, val, sites[train])
    assert [d["outer"] for d in diagnostics] == [False] * 5 + [True]
    targets = {k: np.asarray(v).astype(float) for k, v in raw.items()}
    p = permutations(sites[train], np.random.default_rng(7), 1)[1]
    out = predict_raw(targets, maps, p)
    # A patient's own RNA and same-site RNA must not affect that patient's inferred RNA.
    for ix in [maps[0][1], val]:
        changed = {k: v.copy() for k, v in targets.items()}
        changed["rna"][ix] += 90
        perturbed = dict(raw, rna=torch.from_numpy(changed["rna"]).float())
        altered_maps, _ = build_maps(perturbed, train, val, sites[train])
        altered = predict_raw(changed, altered_maps, p)
        np.testing.assert_allclose(altered["rna"][ix], out["rna"][ix], atol=1e-12)
        # No held-out patient's features change a different query's fitted map.
        np.testing.assert_allclose(altered_maps[-1][2], maps[-1][2], atol=1e-12)
        if np.array_equal(ix, val):
            for a, b in zip(altered_maps[:-1], maps[:-1]):
                for x, y in zip(a, b):
                    np.testing.assert_allclose(x, y, atol=1e-12)
    bad = np.arange(len(train))
    tr0, va0 = maps[0][:2]
    bad[tr0[0]], bad[va0[0]] = bad[va0[0]], bad[tr0[0]]
    with pytest.raises(ValueError, match="boundary"):
        predict_raw(targets, maps, bad)


def test_prediction_and_residual_reconstruct_design(cohort):
    raw, sites = cohort
    train, val = np.arange(40), np.arange(40, 44)
    scaler = fit_blocks(raw, train)
    original = features(raw, np.arange(len(sites)), scaler)
    maps, _ = build_maps(raw, train, val, sites[train])
    estimate = predict_raw({k: np.asarray(v) for k, v in raw.items()}, maps, train)
    for name, design in decompose(original, estimate, scaler).items():
        pred, rem = np.split(design, 2, axis=1)
        np.testing.assert_allclose(pred + rem, original[name], atol=2e-6)


def test_small_end_to_end_and_shuffle_credit_average(cohort):
    raw, sites = cohort
    n = len(sites)
    rng = np.random.default_rng(83)
    t = rng.permutation(np.arange(1, n + 1)).astype(float)
    e = np.ones(n)
    result = evaluate(raw, t, e, sites, site_folds(sites), grouped=True, repeats=2)
    macro = result["macro"]
    assert len(result["folds"]) == 5
    assert all(x["seen_site_patients"] == 0 for x in result["folds"])
    for metric in ("c", "nll"):
        expected = (macro["shuffle_01"][metric] + macro["shuffle_02"][metric]) / 2
        np.testing.assert_allclose(macro["shuffle_mean"][metric], expected)
    contrast = result["paired_vs"]["shuffle_mean"]
    np.testing.assert_allclose(
        contrast["delta"], macro["paired"]["c"] - macro["shuffle_mean"]["c"]
    )
