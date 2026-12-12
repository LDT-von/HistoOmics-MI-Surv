"""CPU checks for fitting the primary head and evaluating only the reserved views."""

from copy import deepcopy

import numpy as np
import pytest
from threadpoolctl import threadpool_limits
import torch

from scripts.audit_region_rows import compare as compare_bags, row_keys

from scripts.paired_region_views import (
    verify_candidate,
    VARIANT,
    stability_fold,
    stability_summary,
    ranking_changes,
)
from scripts.region_stability import risk_metrics, representation_metrics, audit
from test_paired_variants import inputs


def example():
    c, q, _, _ = inputs()
    n = c["train_size"]
    count = torch.full_like(c["indices"], 16)
    count[c["indices"][n]] = 1
    mask = count[c["indices"][n:]] >= 4
    q.update(
        variant=VARIANT,
        eligible=mask,
        audit=dict(
            ssl_batches=80,
            geometry_batches=80,
            paired_patients=n * 20,
            train_disjoint=n,
            val_audit=int(mask.sum()),
        ),
    )
    g = torch.Generator().manual_seed(32)
    for key, source in (("reference", c), ("extra", q)):
        z = source["four"][n:][mask, None].repeat(1, 2, 1)
        z[:, 1, :16] += torch.randn(len(z), 16, generator=g)
        q[key] = z
    return c, q, count


def test_order_changes_keep_ties_separate_and_count_even_noncomparable_pairs():
    # 0-1 tie on the first view, 1-2 tie on the second, and 0-2 change order.
    z = np.array([[0, 4], [1e-9, 3], [1, 3.0]])
    assert ranking_changes(z) == dict(pairs=3, flips=1, ties=2, fraction=1 / 3)
    assert ranking_changes(z[::-1, ::-1]) == ranking_changes(z)
    with pytest.raises(ValueError):
        ranking_changes(z[:1])


def test_audit_counts_duplicates_only_for_real_bags_and_honors_singleton_fallback():
    primary = torch.tensor([[[0.0, 1.0], [1.0, 1.0]], [[1.0, 1.0], [3.0, 4.0]]])
    alternate = torch.tensor([[[-0.0, 1.0], [9.0, 9.0]], [[1.0, 1.0], [3.0, 4.0]]])
    extra = torch.tensor(
        [[[[9.0, 9.0], [10.0, 10.0]], [[10.0, 10.0], [10.0, 10.0]]], torch.zeros(2, 2, 2).tolist()]
    )
    regions = dict(second=alternate, holdout=extra, count=torch.tensor([4, 1]))
    result = compare_bags(dict(patches=primary), regions)
    assert result["total_rows"] == 10
    assert result["within_bag_repeats"] == result["unique_patient_rows_seen_in_prior_patients"] == 1
    assert not result["zero_vectors"]
    for key in ("training", "extra", "between_pairs"):
        assert result[key]["n"] == result[key]["matched_vectors"] == 1
    alternate[1, 1, 0] += 1
    with pytest.raises(ValueError):
        compare_bags(dict(patches=primary), regions)
    with pytest.raises(ValueError):
        row_keys(np.full((2, 2), np.nan))


def test_matching_checks_reject_held_out_misalignment_and_missing_augmentation():
    c, q, count = example()
    verify_candidate(c, q, count)
    for key in ("indices", "eligible"):
        wrong = deepcopy(q)
        wrong[key] = wrong[key].roll(1)
        with pytest.raises(ValueError):
            verify_candidate(c, wrong, count)
    wrong = deepcopy(q)
    wrong["audit"]["geometry_batches"] -= 1
    with pytest.raises(ValueError):
        verify_candidate(c, wrong, count)
    wrong = deepcopy(q)
    wrong["extra"] = wrong["extra"].roll(1, 0)
    with pytest.raises(AssertionError):
        verify_candidate(c, wrong, count)


def test_additional_patients_and_validation_labels_do_not_change_fixed_risks():
    c, q, _ = example()
    n = c["train_size"]
    with threadpool_limits(limits=1):
        a, _ = audit(c, q)
        c["event"][n:] = 0
        c["time"][n:] = 5
        b, _ = audit(c, q)
        q["extra"][-1, 0, :16] *= -3
        c["mean"][-1] *= 5
        d, _ = audit(c, q)
    for arm in a:
        for k in a[arm]:
            np.testing.assert_array_equal(a[arm][k], b[arm][k])
            np.testing.assert_array_equal(a[arm][k][:-1], d[arm][k][:-1])
    assert not np.allclose(a["region"]["four"][-1], d["region"]["four"][-1])
    np.testing.assert_array_equal(a["geometry"]["four"], d["geometry"]["four"])
    assert not np.allclose(a["geometry"]["joint"][-1], d["geometry"]["joint"][-1])


def test_identical_views_give_zero_shift_and_ranks_match_svd():
    x = np.array([[1.0, 2.0, 3.0], [0.0, 2.0, 0.0], [3.0, -1.0, 2.0]])
    q = representation_metrics(np.stack([x, x], axis=1))
    d2 = [np.mean((x[i] - x[j]) ** 2) for i in range(3) for j in range(i)]
    eig = np.linalg.svd(x - x.mean(0), compute_uv=False) ** 2
    assert q["change_rms"] == 0
    assert q["effective_rank"] == pytest.approx(eig.sum() ** 2 / (eig**2).sum())
    assert q["between_rms"] == pytest.approx(np.sqrt(np.mean(d2)))
    assert representation_metrics(np.zeros((3, 2, 2)))["effective_rank"] == 0
    with pytest.raises(ValueError):
        risk_metrics(np.ones((3, 2)))
    r = risk_metrics(x[:, :2])
    assert r["sd"] == pytest.approx(np.sqrt(x[:, :2].var(axis=0).mean()))
    assert r["rms"] == pytest.approx(np.sqrt(np.mean((x[:, 0] - x[:, 1]) ** 2)))


def test_estimand_matches_matched_fivefold_bootstrap():
    c, q, _ = example()
    pairs = {13: (c, q), 29: (c, q)}
    with threadpool_limits(limits=1):
        row, arrays = stability_fold(pairs, 0, np.arange(10) % 3)
        result = stability_summary([row] * 5, [arrays] * 5)
    assert result["n_audit"] == 45
    for kind in ("four", "joint"):
        assert result["intervals"][kind]["baseline"] == pytest.approx(
            row["measurements"][13]["geometry"][kind]["relative_rms"]
        )
        assert result["intervals"][kind]["candidate"] == pytest.approx(
            row["measurements"][29]["region"][kind]["relative_rms"]
        )
