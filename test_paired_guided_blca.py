"""Independent checks for paired DSS-guidance evaluation."""

import numpy as np
import pytest
import torch
from sksurv.metrics import concordance_index_censored

from comparison_miib import PROBE_FEATURES
from scripts.multiseed_survival import check_cache, readout_set
from scripts.paired_guided_blca import (
    SEEDS,
    branch_diagnostics,
    confirm_prior,
    gradient_diagnostics,
    nll_interval,
    site_comparisons,
)
from scripts.train_guided_blca import check_inputs, checksum, matches_text


def test_only_git_newlines_are_allowed_for_sources_and_never_for_splits(tmp_path):
    p = tmp_path / "fold_0.csv"
    p.write_bytes(b"a\nb\n")
    expected = checksum(p)
    p.write_bytes(b"a\r\nb\r\n")
    assert matches_text(p, expected)
    with pytest.raises(ValueError):
        check_inputs(tmp_path, {p.name: expected})
    p.write_bytes(b"a\r\nb\n")
    assert not matches_text(p, expected)
    p.write_bytes(b"a\nB\n")
    assert not matches_text(p, expected)


def fake_ssl():
    checks = []
    for epoch, step in [(1, 2), (10, 28), (20, 58)]:
        norms = {
            "miib": {"fusion_cls": 2.0, "synergy_cls": 4.0},
            "weighted_dss": {"fusion_cls": 1.0, "synergy_cls": 0.5},
        }
        checks.append(
            dict(
                epoch=epoch,
                optimizer_step=step,
                norms=norms,
                weighted_dss_over_miib=dict(fusion_cls=0.5, synergy_cls=0.125),
            )
        )
    return dict(
        geometry_weight=1.0,
        epochs=20,
        optimizer_steps=60,
        prognosis_guidance=dict(weight=0.1, feature_order=PROBE_FEATURES, gradient_checks=checks),
        history=[
            dict(
                epoch=i, batches=3, loss=1.0, geometry_loss=0.7, auxiliary_dss_nll=3.0, combined_loss=2.0
            )
            for i in range(1, 21)
        ],
    )


def test_protocol_rejects_mixed_modes_and_invalid_gradient_records():
    assert gradient_diagnostics(fake_ssl())["auxiliary_train_nll"] == [3.0] * 20
    for k, v in [("geometry_weight", 0.0), ("epochs", 19), ("optimizer_steps", 40)]:
        with pytest.raises(ValueError):
            gradient_diagnostics({**fake_ssl(), k: v})
    for k, v in [("weight", 0.02), ("feature_order", PROBE_FEATURES[::-1]), ("gradient_checks", [])]:
        x = fake_ssl()
        x["prognosis_guidance"][k] = v
        with pytest.raises(ValueError):
            gradient_diagnostics(x)
    for k, v in [("combined_loss", 2.2), ("auxiliary_dss_nll", np.nan), ("epoch", 5)]:
        x = fake_ssl()
        x["history"][0][k] = v
        with pytest.raises(ValueError):
            gradient_diagnostics(x)
    x = fake_ssl()
    x["prognosis_guidance"]["gradient_checks"][1]["norms"]["weighted_dss"]["synergy_cls"] = 0.0
    with pytest.raises(ValueError, match="gradient"):
        gradient_diagnostics(x)


def test_cache_and_previously_committed_scores(tmp_path):
    path = tmp_path / "fold_0.csv"
    path.write_text("train,val")
    expected = {path.name: checksum(path)}
    check_inputs(tmp_path, expected)
    path.write_text("val,train")
    with pytest.raises(ValueError, match="split"):
        check_inputs(tmp_path, expected)
    raw = dict(time=torch.arange(8), event=torch.ones(8))
    ix = torch.arange(8)
    cache = dict(seed=13, geometry_weight=1.0, prognosis_guided=True, indices=ix, train_size=5, **raw)
    check_cache(cache, 13, 1.0, (ix[:5], ix[5:]), raw, guided=True)
    with pytest.raises(ValueError, match="protocol"):
        check_cache(cache, 13, 1.0, (ix[:5], ix[5:]), raw)
    current = {"geometry_joint": dict(c=0.7, nll=1.0), "guided_joint": dict(c=0.6, nll=1.0)}
    confirm_prior(current, {"new_joint": dict(c=0.7, nll=1.0)})
    with pytest.raises(AssertionError):
        confirm_prior(current, {"new_joint": dict(c=0.71, nll=1.0)})


def test_shared_draws_across_seeds_and_folds():
    rng = np.random.default_rng(19)
    predictions = []
    for _ in range(2):
        t = rng.permutation(24).astype(float)
        e = np.ones(24)
        sites = np.tile(np.arange(4), 6)
        risks = {s: {"a": rng.normal(size=24), "b": rng.normal(size=24)} for s in SEEDS}
        losses = {s: {"a": np.ones(24), "b": np.ones(24) * (2.0 if s == 13 else 0.5)} for s in SEEDS}
        predictions.append(dict(time=t, event=e, sites=sites, risks=risks, losses=losses))
    item = site_comparisons(predictions, SEEDS, contrasts=[("a", "b")])["b_minus_a"]

    def mean_delta(weights):
        combined = []
        for p in predictions:
            idx = np.repeat(np.arange(24), weights[p["sites"]])

            def c(s, key):
                return concordance_index_censored(
                    p["event"][idx].astype(bool), p["time"][idx], p["risks"][s][key][idx]
                )[0]

            combined.extend(c(s, "b") - c(s, "a") for s in SEEDS)
        return np.mean(combined)

    draws = np.random.default_rng(3).multinomial(4, [0.25] * 4, size=2000)
    unique, rev = np.unique(draws, axis=0, return_inverse=True)
    vals = np.array([mean_delta(row) for row in unique])[rev]
    assert item["delta"] == pytest.approx(mean_delta(np.ones(4, dtype=int)))
    np.testing.assert_allclose(item["interval"], np.quantile(vals, [0.025, 0.975]), atol=1e-12)
    nll = nll_interval(predictions, "a", "b", repeats=100)
    assert nll["delta"] == pytest.approx(0.25)
    np.testing.assert_allclose(nll["interval"], [0.25, 0.25], atol=1e-12)


def test_swap_control_uses_exact_matched_blocks_and_training_outcomes_only():
    g = torch.Generator().manual_seed(9)

    def rand(d):
        return torch.randn(62, d, generator=g)

    c = dict(
        train_size=50,
        time=torch.arange(1, 63).float(),
        event=torch.tensor([1.0, 1.0, 0.0, 1.0] * 15 + [0.0, 1.0]),
        four=rand(16),
        rna=rand(18),
        mean=rand(4),
        std=rand(4).abs(),
    )
    new = {**c, "four": c["four"].clone()}
    new["four"][:, 12:] = rand(4)
    x = {"geometry": c, "guided": new}
    t, e = c["time"][:50].numpy(), c["event"][:50].numpy()
    from cancer_parity import dct_bin_edges, discretize_labels

    y = discretize_labels(t, dct_bin_edges(t, e, 4))
    z, stats = branch_diagnostics(x, t, e, y)
    full, _ = readout_set(c, {k: v["four"] for k, v in x.items()}, {})
    np.testing.assert_allclose(z["swap_synergy"], full["guided_joint"], atol=1e-12)
    np.testing.assert_allclose(z["swap_other"], full["geometry_joint"], atol=1e-12)
    assert stats["geometry"]["wsi_cls_train_c"] == stats["guided"]["wsi_cls_train_c"]
    c["event"][50:] = 0
    c["time"][50:] = 500
    new["four"][51:] *= 100
    now, _ = branch_diagnostics(x, t, e, y)
    for k in z:
        np.testing.assert_allclose(z[k][0], now[k][0], atol=1e-12)
