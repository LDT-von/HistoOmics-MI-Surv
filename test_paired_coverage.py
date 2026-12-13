"""Provenance, fixed inputs and fold-local fitting for the paired coverage experiment."""

import numpy as np
import pytest
import torch
from threadpoolctl import threadpool_limits

from scripts.coverage_features import check_patient, check_views
from scripts.paired_coverage import CELLS, COMPARISONS, predictions, check_scores, REFERENCES, REGION
from test_paired_variants import inputs


def example():
    c, q, _, stats = inputs()
    gen = torch.Generator().manual_seed(6)

    def make(primary):
        x = {"first": primary["four"]}
        for k in ("neutral", "whole"):
            v = x[k] = x["first"].clone()
            v[:, :16] += torch.randn(len(v), 16, generator=gen) * 0.2
            v[:, 24:] += torch.randn(len(v), 8, generator=gen) * 0.2
        return x

    return c, q, make(c), make(q), stats


@pytest.mark.parametrize("k", [1, 2, 3, 4, 9, 16])
def test_exact_coverage_and_reference_views(k):
    bag = torch.arange(k * 9 * 4, dtype=torch.float32).reshape(k, 9, 4)
    std, mean = torch.std_mean(bag.transpose(0, 1).flatten(0, 1), dim=0, unbiased=False)
    stats = dict(count=torch.tensor([k]), mean=mean[None], std=std[None])
    regions = dict(second=bag[k // 2 : k // 2 + 1].clone())
    if k >= 4:
        regions["holdout"] = bag[[1, 1 + k // 2]].unsqueeze(0).clone()
    check_patient(bag, 0, stats, regions)
    with pytest.raises(AssertionError):
        check_patient(bag + 1, 0, stats, regions)
    if k >= 4:
        regions["holdout"][0, 1] += 1
        with pytest.raises(ValueError, match="extra"):
            check_patient(bag, 0, stats, regions)
        regions["holdout"][0, 1] -= 1
    regions["second"][0, 0] += 1
    with pytest.raises(ValueError, match="alternate"):
        check_patient(bag, 0, stats, regions)


def test_singleton_and_unimodal_anchors():
    c, _, old, _, stats = example()
    check_views(old, c["four"], stats["count"])
    stats["count"][0] = 1
    with pytest.raises(AssertionError):
        check_views(old, c["four"], stats["count"])
    stats["count"][0] = 16
    old["neutral"][2, 18] += 1
    with pytest.raises(AssertionError):
        check_views(old, c["four"], stats["count"])


def test_reject_mismatched_first_bag_in_reference_archive():
    c, q, old, new, stats = example()
    old["first"] = old["first"].clone()
    old["first"][0, 2] += 1
    with pytest.raises(AssertionError):
        predictions(c, q, old, new, stats)


def test_no_dependency_on_other_held_out_patients_or_held_out_outcomes():
    c, q, old, new, stats = example()
    n = c["train_size"]

    def fit():
        with threadpool_limits(limits=1):
            return predictions(c, q, old, new, stats)

    a = fit()
    c["time"][n:] = 11
    c["event"][n:] = 0
    b = fit()
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])
    c["rna"][-1] *= -3
    for v in (old, new):
        for x in v.values():
            x[-1, :16] *= 3
    for key in ("mean", "std"):
        c[key][-1] *= 4
        stats[key][c["indices"][-1]] *= 3
    d = fit()
    for k in a:
        np.testing.assert_array_equal(a[k][:-1], d[k][:-1])
        assert not np.allclose(a[k][-1], d[k][-1])


def test_matching_content_recovers_both_factorial_and_budget_controls():
    c, _, _, _, stats = example()
    old = {arm: c["four"] for arm in ("first", "neutral", "whole")}
    for key in ("mean", "std"):
        stats[key][c["indices"]] = c[key]
    with threadpool_limits(limits=1):
        z = predictions(c, c, old, old, stats)
    for keys in CELLS.values():
        for key in keys:
            np.testing.assert_array_equal(z[keys[0]], z[key])
    for key in ("matched_old", "matched_new", "matched_old_whole", "matched_new_whole"):
        np.testing.assert_array_equal(z["old_small"], z[key])
    for key in ("direct", "late", "wsi"):
        np.testing.assert_array_equal(z[key], z["matched_" + key])
    assert all(a in z and b in z for a, b in COMPARISONS)


def test_each_ablation_uses_the_intended_rows_and_raw_inputs():
    c, q, old, new, stats = example()

    def fit():
        with threadpool_limits(limits=1):
            return predictions(c, q, old, new, stats)

    a = fit()
    new["neutral"][:5, :16] *= -2
    b = fit()
    for k in a:
        if k in {"new_large", "new_large_four", "matched_new"}:
            assert not np.allclose(a[k], b[k])
        else:
            np.testing.assert_array_equal(a[k], b[k])
    stats["mean"][:5] += 1
    d = fit()
    for k in a:
        if not k.startswith("matched_"):
            np.testing.assert_array_equal(b[k], d[k])


def test_prior_controls_binding():
    cur = {k: dict(c=0.5, nll=0.7) for k in (*REFERENCES, *REGION)}
    prev = {v: cur[k].copy() for k, v in REFERENCES.items()}
    region = {v: cur[k].copy() for k, v in REGION.items()}
    check_scores(cur, prev, region)
    region["region_joint"]["nll"] += 0.001
    with pytest.raises(AssertionError):
        check_scores(cur, prev, region)
