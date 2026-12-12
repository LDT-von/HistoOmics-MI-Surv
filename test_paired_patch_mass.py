"""Counterfactual isolation and fixed-vs-refit controls on CPU synthetic features."""

from copy import deepcopy

import numpy as np
import pytest
from threadpoolctl import threadpool_limits
import torch

from scripts.local_dss_cache import BatchedMIIB
from scripts.paired_patch_mass import ARMS, CONTRASTS, predictions, risk_shifts
from scripts.patch_mass_features import BRANCHES, fill_views, validation_masses, verify_real_example
from test_paired_variants import inputs


def example(seed=33):
    c, _, _, stats = inputs()
    g = torch.Generator().manual_seed(seed)
    views = {k: c["four"].clone() for k in ARMS}
    for k in ("repeat", "neutral", "whole"):
        views[k][:, :16] += torch.randn(len(c["four"]), 16, generator=g) * 0.2
        views[k][:, -8:] += torch.randn(len(c["four"]), 8, generator=g) * 0.1
    return c, views, stats


def test_selection_and_patient_order_are_local():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        model = BatchedMIIB(width=8, rna_dim=13, heads=2).eval()
        rna = torch.randn(3, 13)
        bags = torch.randn(3, 5, 8)
        c = torch.randn(3, 32)
        with torch.no_grad():
            c[:, 16:24] = model.fusion(model.rna_input(rna))
        item = dict(
            model=model,
            rna=rna,
            features={k: c.clone() for k in ARMS},
            mass={name: {k: torch.zeros(3, 2, 3) for k in ARMS} for name, _, _ in BRANCHES},
        )
        fill_views(item, 1, bags)
        for v in item["features"].values():
            torch.testing.assert_close(v[[0, 2]], c[[0, 2]], atol=0, rtol=0)
            torch.testing.assert_close(v[:, 16:24], c[:, 16:24], atol=0, rtol=0)
        for arm, x in (
            ("first", bags[:1]),
            ("repeat", bags[:1].repeat(1, 3, 1)),
            ("whole", bags.transpose(0, 1).flatten(0, 1)[None]),
        ):
            expected = model.four_cls([x], rna[1:2])
            torch.testing.assert_close(item["features"][arm][1:2], expected, atol=2e-6, rtol=1e-5)
        assert max(verify_real_example(model, bags[:1], rna[1:2], 3).values()) < 2e-6
        fill_views(item, 2, bags[:1])
        for k in ARMS:
            torch.testing.assert_close(item["features"][k][2], item["features"]["first"][2])
        report = validation_masses(item["mass"], 1)
        assert report["wsi_cls"]["neutral"]["mean"][2] == 0
        for group in item["mass"].values():
            for m in group.values():
                m[0].fill_(float("nan"))
        assert validation_masses(item["mass"], 1) == report
        item["mass"]["fusion"]["repeat"][1, 0, 0] += 0.2
        with pytest.raises(AssertionError):
            validation_masses(item["mass"], 1)


def test_frozen_head_ignores_changed_candidate_training_rows():
    c, views, stats = example()
    with threadpool_limits(limits=1):
        z, _ = predictions(c, views, stats)
        views["neutral"][: c["train_size"], :8] *= -2
        after, _ = predictions(c, views, stats)
    assert all(a in z and b in z for a, b in CONTRASTS)
    for k in z:
        if k in {"neutral_joint", "neutral_four", "large_neutral"}:
            assert not np.allclose(z[k], after[k])
        else:
            np.testing.assert_array_equal(z[k], after[k])


def test_no_use_of_other_patient_or_held_out_outcomes():
    c, views, stats = example()
    with threadpool_limits(limits=1):
        old, _ = predictions(c, views, stats)
        c["time"][c["train_size"] :] = 0
        c["event"][c["train_size"] :] = 0
        new, _ = predictions(c, views, stats)
        for k in old:
            np.testing.assert_array_equal(old[k], new[k])
        for a in ARMS:
            views[a][-1, :16] *= 3
        for k in ("mean", "std"):
            stats[k][c["indices"][-1]] *= 4
            c[k][-1] *= 2
        c["rna"][-1] *= -2
        changed, _ = predictions(c, views, stats)
        for k in old:
            np.testing.assert_array_equal(old[k][:-1], changed[k][:-1])
            assert not np.allclose(old[k][-1], changed[k][-1])


def test_reject_misaligned_gene_branch_or_missing_cell():
    c, views, stats = example()
    wrong = deepcopy(views)
    wrong["whole"][2, 20] += 1
    with pytest.raises(ValueError, match="RNA-only"):
        predictions(c, wrong, stats)
    del views["repeat"]
    with pytest.raises(ValueError, match="Incomplete"):
        predictions(c, views, stats)


def test_identical_inputs_and_fixed_risk_shift_direction():
    c, views, stats = example()
    same = {a: views["first"] for a in ARMS}
    with threadpool_limits(limits=1):
        z, d = predictions(c, same, stats)
    for a in ("neutral", "repeat", "whole"):
        for kind in ("four", "joint"):
            np.testing.assert_array_equal(z["first_" + kind], z[a + "_" + kind])
            np.testing.assert_array_equal(z["fixed_" + a + "_" + kind], z[a + "_" + kind])
    assert all(v["rms"] == 0 for v in d.values())
    reference = np.arange(6, dtype=float)
    report = risk_shifts(
        dict(first=reference, neutral=reference + 2, repeat=reference - 1, whole=reference + 1)
    )
    assert report["whole_minus_neutral"]["mean"] == -1
    assert report["neutral_minus_first"]["relative_rms"] == pytest.approx(2 / reference.std())
