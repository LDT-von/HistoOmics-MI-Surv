"""Checks for site-aware risk sets, nested stacking and clustered pair counts."""

import numpy as np
import pytest
import torch
from scipy.optimize import check_grad
from scipy.special import logsumexp
from sksurv.metrics import concordance_index_censored

from scripts.site_survival import (
    choose_weight,
    clustered_summary,
    fit_predict,
    pair_matrices,
    site_folds,
)
from survival_readout import _cox_risk_sets, fit_equal_late, fit_readout


def test_stratified_breslow():
    t = np.array([1.0, 1.0, 1.0, 2.0, 2.0, 3.0, 4.0, 5.0])
    e = np.array([1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0])
    sites = np.array(["a", "a", "a", "a", "b", "b", "b", "c"])
    risk = np.array([0.2, -1.0, 1.0, 0.5, 0.6, 0.3, -0.25, 0.05])
    fn = _cox_risk_sets(t, e, sites)
    target = np.mean(
        [logsumexp(risk[(t >= t[i]) & (sites == sites[i])]) - risk[i] for i in np.flatnonzero(e)]
    )
    assert fn(risk)[0] == pytest.approx(target)
    assert check_grad(lambda z: fn(z)[0], lambda z: fn(z)[1], risk) < 1e-6
    assert fn(risk + 50 * (sites == "b"))[0] == pytest.approx(target)
    for a, b in zip(_cox_risk_sets(t, e)(risk), _cox_risk_sets(t, e, np.ones(len(t)))(risk)):
        np.testing.assert_allclose(a, b, atol=1e-12)
    with pytest.raises(ValueError, match="stratum"):
        _cox_risk_sets(t, e, sites[:-1])
    with pytest.raises(ValueError, match="Stratification"):
        fit_readout(
            {"x": risk[:, None]}, t, e, np.zeros(len(t)), {"x": 1.0}, objective="shared", strata=sites
        )


def test_same_patient_and_site_partitions():
    site = np.repeat(np.arange(13), np.arange(1, 14))
    seen = []
    for tr, va in site_folds(site):
        assert not set(site[tr]) & set(site[va])
        seen.extend(va)
    assert sorted(seen) == list(range(len(site)))


def test_oof_weight_limits():
    t = np.arange(1.0, 10.0)
    event = np.ones(9)
    assert choose_weight(np.c_[t, t], t, event) == pytest.approx(0.5)
    assert choose_weight(np.c_[-t, t], t, event) == 0.0
    assert choose_weight(np.c_[t, -t], t, event) == 1.0


def test_nested_inference_independence():
    rng = np.random.default_rng(999)
    train, val = np.arange(60), np.arange(60, 65)
    raw = dict(
        rna=torch.tensor(rng.normal(size=(65, 20)), dtype=torch.float32),
        mean=rng.normal(size=(65, 8)),
        std=rng.uniform(size=(65, 8)),
    )
    t = rng.permutation(60) + 1.0
    e = np.tile([0.0, 1.0, 1.0], 20)
    site = np.repeat(np.arange(12), 5)
    z, a, edges = fit_predict(raw, train, val, t, e, site)
    from scripts.site_survival import features, fit_blocks
    from cancer_parity import discretize_labels

    scaler = fit_blocks(raw, train)
    model = fit_equal_late(features(raw, train, scaler), t, e, discretize_labels(t, edges))
    np.testing.assert_allclose(model.predict(features(raw, val, scaler)), z["late_equal"], atol=1e-8)
    for block in raw.values():
        block[61:] *= -100.0
    z2, b, edges2 = fit_predict(raw, train, val, t, e, site)
    assert a == pytest.approx(b)
    np.testing.assert_allclose(edges, edges2)
    for k in z:
        np.testing.assert_allclose(z[k][0], z2[k][0], atol=1e-8)
    with pytest.raises(ValueError, match="Invalid outer"):
        fit_predict(raw, train, np.array([0, 61]), t, e, site)


def test_cluster_bootstrap_matches_explicit_expansion():
    t = np.array([1.0, 1.0, 2.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    e = np.array([1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0])
    s = np.array([2, 2, 0, 0, 3, 3, 1, 1])
    base = np.array([0.5, 0.5, 0.5, 0.2, 0.1, 0.7, 0.4, 0.0])
    alt = np.array([0.6, 0.2, 0.1, 0.4, 0.1, 0.0, 0.0, 0.0])
    matrices = pair_matrices(t, e, s, {"direct": base, "alt": alt})
    result = clustered_summary([matrices], 4, repeats=100)["alt"]
    draws = np.random.default_rng(3).multinomial(4, [0.25] * 4, 100)

    def c(z, ix):
        return concordance_index_censored(e[ix].astype(bool), t[ix], z[ix])[0]

    def delta(ix):
        return c(alt, ix) - c(base, ix)

    values = [delta(np.repeat(np.arange(8), w[s])) for w in draws]
    assert result["delta"] == pytest.approx(delta(np.arange(8)))
    np.testing.assert_allclose(result["interval"], np.quantile(values, [0.025, 0.975]), atol=1e-12)
