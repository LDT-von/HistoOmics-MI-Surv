"""CPU-only checks for the fixed-model patient-matching controls. No local patient data required."""

from types import SimpleNamespace
import math

import numpy as np
import pytest
from threadpoolctl import threadpool_limits
import torch

from comparison_miib import FullQueryPool
from scripts.multiseed_survival import score
from scripts.paired_modalities import (
    check_controls,
    CONTROLS,
    crossed_logits,
    diagnostics,
    fit_models,
    load_grid,
    site_additive,
    summarize,
)
from scripts.paired_guided_blca import patient_losses
from scripts.pairing_features import cross_features, pair_indices, validate_grid
from scripts.interaction_features import checksum
from test_miib_mass import oracle
from test_paired_variants import inputs


@pytest.fixture(autouse=True)
def limit():
    with threadpool_limits(limits=1), torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(69)
        yield


def example():
    c, q, _, stats = inputs()
    sites = np.array([1, 4, 1, 1, 6, 1, 1, 4, 3, 3])
    pairs = pair_indices(sites)
    n = c["train_size"]
    joint = torch.randn(len(pairs), 16)
    joint[pairs[:, 0] == pairs[:, 1]] = torch.cat(q["four"][n:].chunk(4, dim=1)[::3], dim=1)
    return c, q["four"], stats, sites, dict(pairs=pairs, joint=joint)


@pytest.mark.parametrize("k", [1, 2, 5])
def test_mixed_tokens_follow_donor_patch_count_and_recipient_rna(k):
    model = SimpleNamespace(
        fusion=FullQueryPool(width=8, heads=2).eval(),
        synergy=FullQueryPool(width=8, heads=2).eval(),
        path_type=torch.randn(1, 1, 8),
    )
    bags = torch.randn(k, 4, 8)
    tokens = [torch.randn(1, 3, 8) for _ in range(4)]
    recipients = [3, 0, 2, 3]
    z = cross_features(model, bags, tokens, recipients)
    whole = bags.transpose(0, 1).reshape(1, -1, 8) + model.path_type
    for a, index in enumerate(recipients):
        for i, pool in enumerate((model.fusion, model.synergy)):
            explicit = oracle(pool, whole, tokens[index], -math.log(k))[0]
            torch.testing.assert_close(z[a : a + 1].chunk(2, dim=1)[i], explicit, atol=3e-6, rtol=1e-5)
    torch.testing.assert_close(z[0], z[-1], atol=0, rtol=0)


def test_exact_grid_completeness_and_provenance(tmp_path):
    c, wide, _, sites, grid = example()
    primary = wide[c["train_size"] :]
    expected = [[i, j] for i, s in enumerate(sites) for j, t in enumerate(sites) if s == t]
    assert grid["pairs"].tolist() == expected
    validate_grid(grid, sites, primary)
    args = SimpleNamespace(grids=tmp_path)
    path = tmp_path / "ref.pt"
    torch.save(grid, path)
    rec = dict(features="x", grid=checksum(path), diagonal=len(sites), pairs=len(expected))
    load_grid(args, "ref", rec, {"derived": "x"}, sites, primary)
    for k, val in (("features", "a"), ("diagonal", 1), ("pairs", 0), ("grid", "b")):
        with pytest.raises(ValueError):
            load_grid(args, "ref", {**rec, k: val}, {"derived": "x"}, sites, primary)
    with pytest.raises(ValueError):
        validate_grid({**grid, "pairs": grid["pairs"].flip(0)}, sites, primary)
    grid["joint"][0, 0] += 1
    with pytest.raises(AssertionError):
        validate_grid(grid, sites, primary)
    grid["joint"][0, 0] = torch.nan
    with pytest.raises(ValueError):
        validate_grid(grid, sites, primary)


@pytest.mark.parametrize("s", [[], [[1]], [0.2, 0.1]])
def test_invalid_site_keys(s):
    with pytest.raises(ValueError):
        pair_indices(s)


def test_fitted_heads_are_independent_of_validation_context():
    c, wide, stats, _, _ = example()
    a, heads, _ = fit_models(c, wide, stats)
    n = c["train_size"]
    c["event"][n:] = 0
    c["time"][n:] = 0
    b, _, _ = fit_models(c, wide, stats)
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])
    c["rna"][-1] *= -3
    wide[-1] += 2
    for k in ("mean", "std"):
        stats[k][c["indices"][-1]] *= -4
    d, new, _ = fit_models(c, wide, stats)
    for k in a:
        np.testing.assert_array_equal(a[k][:-1], d[k][:-1])
        assert not np.allclose(a[k][-1], d[k][-1])
        np.testing.assert_array_equal(heads[k].intercept, new[k].intercept)
        for name, b in heads[k].coefficients.items():
            np.testing.assert_array_equal(b, new[k].coefficients[name])


def test_crossed_scores_against_explicit_block_construction():
    c, wide, stats, _, grid = example()
    _, heads, va = fit_models(c, wide, stats)
    for name, h in heads.items():
        predicted = crossed_logits(h, va, grid)
        for row, (i, j) in enumerate(grid["pairs"].tolist()):
            fusion, synergy = grid["joint"][row : row + 1].chunk(2, 1)
            x = {k: v[i : i + 1] for k, v in va.items()}
            for k in ["wsi_cls", "mean", "std"]:
                x[k] = va[k][j : j + 1]
            x.update(fusion=fusion.numpy(), synergy=synergy.numpy())
            np.testing.assert_allclose(predicted[row], h.predict(x)[0], atol=1e-12, rtol=0, err_msg=name)


def test_additive_projection_preserves_both_margins_no_cross_site_borrowing():
    _, _, _, sites, grid = example()
    i, j = grid["pairs"].numpy().T
    z = np.random.default_rng(13).normal(size=(len(i), 4))
    a = site_additive((i, j), z, sites)
    for r in range(len(sites)):
        for mask in (i == r, j == r):
            np.testing.assert_allclose(z[mask].mean(0), a[mask].mean(0), atol=1e-12)
    np.testing.assert_allclose(site_additive((i, j), a, sites), a, atol=1e-12)
    changed = z.copy()
    changed[sites[i] == 1] *= -10
    b = site_additive((i, j), changed, sites)
    np.testing.assert_array_equal(b[sites[i] != 1], a[sites[i] != 1])
    with pytest.raises(ValueError):
        site_additive((i[1:], j[1:]), z[1:], sites)


def test_paired_diagnostics_and_scores_with_identical_seeds():
    c, wide, stats, sites, grid = example()
    sites = np.unique(sites, return_inverse=True)[1]
    z, heads, va = fit_models(c, wide, stats)
    t = np.arange(len(sites)) + 1.0
    e = (t % 3 != 0).astype(float)
    y = (t % 4).astype(int)
    test, _ = diagnostics(heads, va, z, grid, sites, y, e)
    scores, risks = score(z, (t, e, y))
    losses = patient_losses(z, y, e)
    reference = {ref: scores[k].copy() for k, ref in CONTROLS.items()}
    check_controls(scores, reference)
    reference["matched_new"]["nll"] += 0.01
    with pytest.raises(AssertionError):
        check_controls(scores, reference)
    common = dict(time=t, event=e, sites=sites)
    seeds = [13, 29, "ensemble"]
    row = dict(scores={s: scores for s in seeds})
    pred = dict(**common, risks={s: risks for s in seeds}, losses={s: losses for s in seeds[:-1]})
    shuffle = dict(
        **common, **{k: {m: np.stack([v, v]) for m, v in values.items()} for k, values in test.items()}
    )
    result = summarize([dict(row, fold=f) for f in range(5)], [pred] * 5, [shuffle] * 5)
    methods = result["randomization"]["methods"]
    for k in z:
        for metric in ("c", "nll"):
            original = methods[k][metric]["original"]["mean"]
            assert original == pytest.approx(scores[k][metric])
    assert "site_additive" not in result["summaries"]["mean"]["macro"]
    assert methods["rna"]["c"]["degradation"]["mean"] == 0
