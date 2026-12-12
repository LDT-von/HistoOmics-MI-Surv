"""Site effects must be estimated using only source training groups."""

import numpy as np
import pytest
import torch

from scripts.paired_site_geometry import check_baselines, projected_models


def test_projected_direct_and_joint_readouts_have_no_other_query_dependency():
    g = torch.Generator().manual_seed(19)

    def rand(d):
        return torch.randn(70, d, generator=g)

    c = dict(train_size=60, four=rand(48), rna=rand(24), mean=rand(12), std=rand(12).abs())
    t = np.arange(60.0) + 1
    e = np.tile([0.0, 1.0, 1.0], 20)
    site = np.repeat(np.arange(6), 10)
    out = projected_models(c, t, e, site)
    assert set(out) == {"projected_joint", "projected_direct"}
    for k in ("four", "rna", "mean", "std"):
        c[k][61:] *= -20
    changed = projected_models(c, t, e, site)
    for key, a in out.items():
        assert a.shape == (10, 4)
        np.testing.assert_allclose(a[0], changed[key][0], atol=1e-12)
    c["four"][60].add_(10)
    perturbed = projected_models(c, t, e, site)
    np.testing.assert_array_equal(changed["projected_direct"], perturbed["projected_direct"])
    assert not np.allclose(changed["projected_joint"][0], perturbed["projected_joint"][0])
    with pytest.raises(ValueError):
        projected_models(c, t, e, np.r_[site, 0])


def test_projection_reference_score_mismatch_rejected():
    scores = {
        k: dict(c=0.65, nll=0.8) for k in ("direct", "wsi", "rna", "late_equal", "projected_direct")
    }
    ref = dict(scores=scores)
    proj = dict(scores=dict(direct_projected=dict(c=0.65, nll=0.8)))
    check_baselines(scores, ref, proj)
    proj["scores"]["direct_projected"]["nll"] += 0.0001
    with pytest.raises(AssertionError):
        check_baselines(scores, ref, proj)
