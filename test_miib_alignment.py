"""Synthetic only, including exact enumeration of the row-permutation null."""

import itertools
import json

import numpy as np
import pytest
import torch

from comparison_miib import cls_geometry_loss
from scripts.miib_alignment import BRANCHES, alignment_report


def sample(count=35):
    rng = np.random.default_rng(1041)
    patches = torch.from_numpy(rng.normal(size=(count, 9, 5)).astype(np.float32))
    std, mean = torch.std_mean(patches, dim=1, unbiased=False)
    rna = rng.normal(size=(count, 13)).clip(-5, 5)
    data = dict(mean=mean.numpy(), std=std.numpy(), rna=rna)
    data.update({k: rng.normal(size=(count, 5)) for k in BRANCHES})
    return data, patches


def test_alignment_matches_geometry_loss_on_clean_features():
    data, x = sample()
    report = alignment_report(data, 18)

    def loss(a, b):
        patches = [row[None] for row in x[a:b]]
        rna = torch.tensor(data["rna"][a:b]).float()
        view = torch.tensor(np.hstack([data[k][a:b] for k in BRANCHES])).float()
        return cls_geometry_loss([view, view], patches, rna).item()

    for split, a, b in (("train", 0, 18), ("val", 18, 35)):
        row = report[split]
        assert row["batch_count"] == 2
        assert row["dropped_from_batches"] == b - a - 16
        for key, target in (
            ("whole", loss(a, b)),
            ("batches_of_8", (loss(a, a + 8) + loss(a + 8, a + 16)) / 2),
        ):
            observed = np.mean([row[key][k]["observed"] for k in BRANCHES])
            assert 1 - observed == pytest.approx(target, abs=2e-6)


def test_exact_null_on_all_permutations():
    data, _ = sample(9)
    stats = alignment_report(data, 5)["train"]["whole"]["rna_cls"]
    h = np.eye(5) - np.ones((5, 5)) / 5
    kernels = []
    for key in ("rna_cls", "rna"):
        x = data[key][:5]
        k = h @ x @ x.T @ h
        kernels.append(k / np.linalg.norm(k))
    a, b = kernels
    enumeration = [np.sum(a * b[np.ix_(idx, idx)]) for idx in itertools.permutations(range(5))]
    assert stats["observed"] == pytest.approx(enumeration[0])
    assert stats["permutation_expectation"] == pytest.approx(np.mean(enumeration), abs=1e-13)
    assert stats["excess"] == pytest.approx(enumeration[0] - np.mean(enumeration))


def test_aggregate_only_within_disjoint_splits_and_complete_batches():
    data, _ = sample()
    before = alignment_report(data, 18)
    for x in data.values():
        x[-1] = 0
    after = alignment_report(data, 18)
    assert before["train"] == after["train"]
    assert before["val"]["batches_of_8"] == after["val"]["batches_of_8"]
    assert before["val"]["whole"] != after["val"]["whole"]
    for x in data.values():
        x[:18] = 0
    assert alignment_report(data, 18)["val"] == after["val"]
    for row in before.values():
        assert set(row) == {"n", "batch_count", "dropped_from_batches", "whole", "batches_of_8"}
        for part in ("whole", "batches_of_8"):
            assert set(row[part]) == set(BRANCHES)
            for stats in row[part].values():
                assert set(stats) == {"observed", "permutation_expectation", "excess", "valid_groups"}
                assert all(isinstance(v, (int, float)) for v in stats.values())


def test_empty_groups_or_constant_features_have_no_cosine():
    data, _ = sample(23)
    data["synergy"][:] = 0.1
    data["rna"][:8] = 0
    row = alignment_report(data, 16)
    json.dumps(row, allow_nan=False)
    assert row["train"]["batches_of_8"]["rna_cls"]["valid_groups"] == 1
    assert row["train"]["whole"]["synergy"]["observed"] is None
    assert row["val"]["batches_of_8"]["fusion"]["valid_groups"] == 0
    assert row["val"]["batches_of_8"]["fusion"]["excess"] is None
    assert row["val"]["whole"]["fusion"]["valid_groups"] == 1


def test_rejects_misalignment_or_nonfinite_inputs():
    data, _ = sample()
    for n in (0, True, 35, 1.5):
        with pytest.raises(ValueError):
            alignment_report(data, n)
    with pytest.raises(ValueError, match="rna"):
        alignment_report(dict(data, rna=data["rna"][:-1]), 18)
    data["mean"][0, 0] = np.nan
    with pytest.raises(ValueError, match="mean"):
        alignment_report(data, 18)
