"""Sanity checks for training-only projection and within-site concordance."""

import numpy as np
import pytest

from scripts.site_projection import ARMS, predict, remove_means, within_site_summary


def test_nullspace_and_query_independence():
    rng = np.random.default_rng(19)
    x = rng.normal(size=(53, 14))
    s = np.repeat(np.arange(5), 10)
    z, info = remove_means(x, s)
    assert info["rank"] == 4
    assert 0 < info["removed_fraction"] < 1
    for i in np.unique(s):
        np.testing.assert_allclose(z[:50][s == i].mean(0), 0, atol=1e-12)
    x[51:] *= -1000
    np.testing.assert_allclose(remove_means(x, s)[0][:51], z[:51], atol=1e-12)
    np.testing.assert_allclose(remove_means(x, s * 0)[0], x - x[:50].mean(0), atol=1e-12)
    assert remove_means(x * 0, s)[1]["rank"] == 0


def test_held_out_features_do_not_change_predictions_for_others():
    rng = np.random.default_rng(23)
    x = dict(
        mean=rng.normal(size=(53, 14)), std=rng.normal(size=(53, 14)), rna=rng.normal(size=(53, 30))
    )
    s = np.repeat(np.arange(5), 10)

    def fit():
        return next(predict(x, np.arange(50) + 1, np.ones(50), [("projected", s)]))

    before = fit()
    for a in x.values():
        a[51:] *= -30
    after = fit()
    for arm in ARMS:
        np.testing.assert_allclose(before[1][arm][0], after[1][arm][0], atol=1e-10)
    assert before[2][0] == after[2][0]
    with pytest.raises(ValueError):
        next(predict(x, np.arange(50) + 1, np.ones(50), [("projected", s[:-1])]))


def test_site_summary_excludes_noncomparable_and_uses_counts_once():
    def site(n, old, new):
        values = {"count": n}
        for arm in ARMS:
            values[arm + "_raw"] = old
            values[arm + "_projected"] = new
        return {k: np.array([[float(v)]]) for k, v in values.items()}

    rows = [site(4, 2, 3), site(1, 1, 0), site(0, 0, 0)]
    result = within_site_summary(rows, 10, 4)
    assert result["sites_with_pairs"] == 2 and result["pairs"] == 5
    assert result["scores"]["direct_raw"]["pooled"] == pytest.approx(0.6)
    assert result["scores"]["direct_raw"]["equal_site"] == pytest.approx(0.75)
    assert result["paired"]["direct"]["delta"] == pytest.approx(0)
    assert result["paired"]["direct"]["wins"] == 1
    assert result["paired"]["direct"]["ties"] == 0
    np.testing.assert_allclose(result["paired"]["direct"]["interval"], [-1, 0.25])
    with pytest.raises(ValueError):
        within_site_summary(rows[-1:], 10, 4)
