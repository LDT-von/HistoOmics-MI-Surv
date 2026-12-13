"""Synthetic-only invariant checks for both budgets and both downstream pretraining arms."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
from threadpoolctl import threadpool_limits
import torch

from scripts.interaction_features import checksum
from scripts.local_dss_cache import BatchedMIIB
from scripts.paired_ssl_control import (
    ARMS,
    CHANGED,
    CONTROL_NAMES,
    compare,
    matching_views,
    projector,
    read_views,
    small_stats,
    verify_scores,
)
from scripts.ssl_control_features import check_neutral
from scripts.train_ssl_control import binding, exact_replay
from test_paired_variants import inputs


@pytest.fixture(autouse=True)
def limited():
    with threadpool_limits(limits=1), torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(105)
        yield


def test_exact_same_features_recover_all_predictions():
    c, _, _, stats = inputs()
    z = compare(c, c["four"], c["four"].clone(), stats)
    assert len(z) == len(ARMS) * len(CHANGED) + len(CONTROL_NAMES)
    for k in CHANGED:
        np.testing.assert_array_equal(z["matched_" + k], z["control_" + k])


@pytest.mark.parametrize("start", [0, 8, 16, 24])
def test_which_heads_can_see_the_control_branch(start):
    c, q, _, stats = inputs()
    a = compare(c, c["four"], q["four"], stats)
    q["four"][:, start : start + 8] *= torch.randn(len(q["four"]), 8)
    b = compare(c, c["four"], q["four"], stats)
    for k in a:
        if k in ("control_joint", "control_four") or (
            k.startswith("control_branch_") and start in (8, 16)
        ):
            assert not np.allclose(a[k], b[k])
        else:
            np.testing.assert_array_equal(a[k], b[k])


def test_only_train_rows_fit_predictors_and_validation_does_not_mix():
    c, q, _, stats = inputs()
    a = compare(c, c["four"], q["four"], stats)
    n = c["train_size"]
    c["time"][n:] = 45
    c["event"][n:] = 0
    b = compare(c, c["four"], q["four"], stats)
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])
    c["rna"][-1] *= -3
    c["four"][-1] *= -3
    q["four"][-1] *= -3
    for k in ("mean", "std"):
        stats[k][c["indices"][-1]] *= -3
    d = compare(c, c["four"], q["four"], stats)
    for k in a:
        np.testing.assert_array_equal(a[k][:-1], d[k][:-1])
        assert not np.allclose(a[k][-1], d[k][-1])


def test_anchor_in_global_order_and_consistency_of_neutral_features():
    c, q, _, stats = inputs()
    small = small_stats(c)
    for k in ("mean", "std"):
        assert torch.equal(small[k][c["indices"]], c[k])
    neutral = q["four"].clone()
    neutral[:, :16] += 5
    neutral[:, 24:] += 8
    check_neutral(neutral, q["four"], stats["count"])
    stats["count"][1] = 1
    with pytest.raises(AssertionError):
        check_neutral(neutral, q["four"], stats["count"])
    stats["count"][1] = 16
    neutral[0, 17] += 5
    with pytest.raises(AssertionError):
        check_neutral(neutral, q["four"], stats["count"])


def test_projection_uses_only_unimodal_features_and_frozen_stats():
    c, q, _, _ = inputs()
    model = BatchedMIIB(**c["model_kwargs"])
    q["model_state"] = model.state_dict()
    rng = torch.get_rng_state()
    head = projector(q)
    assert torch.equal(rng, torch.get_rng_state())
    assert not any(m.training for m in head.modules())
    assert all(not p.requires_grad for p in head.parameters())
    n = c["train_size"]
    x = c["four"].clone()
    a = matching_views(head, x, n)
    np.testing.assert_array_equal(a["pre"][0], x[n:, 8:16].numpy())
    np.testing.assert_array_equal(a["pre"][1], x[n:, 16:24].numpy())
    x[:, :8] *= -2
    x[:, 24:] += 1
    x[:n] *= -5
    x[-1] += 4
    b = matching_views(head, x, n)
    for stage in a:
        np.testing.assert_array_equal(a[stage][:, :-1], b[stage][:, :-1])
        assert not np.allclose(a[stage][:, -1], b[stage][:, -1])
    head.train()
    with pytest.raises(ValueError):
        matching_views(head, x, n)


def test_reference_and_mapping_integrity(tmp_path):
    c, q, _, stats = inputs()
    tag = "dummy"
    record = dict(result="trained")
    saved = {"files": {tag: {**record, "baseline": "old"}}}
    m = torch.arange(c["train_size"])
    assert binding(saved, tag, m)["changed"] == 0
    a, b = [binding(saved, tag, m.roll(i)) for i in (1, 2)]
    assert a["changed"] == b["changed"] == len(m)
    assert a["mapping_sha256"] != b["mapping_sha256"]
    path = tmp_path / (tag + ".pt")
    torch.save(dict(neutral=q["four"]), path)
    rec = dict(checkpoint="trained", heldout_checks=10, max_whole_error=0.0, derived=checksum(path))

    def load(row):
        return read_views(
            SimpleNamespace(control_features=tmp_path),
            dict(files={tag: row}),
            tag,
            record,
            q["four"],
            stats["count"],
            10,
        )

    assert torch.equal(load(rec), q["four"])
    for k, value in (
        ("checkpoint", "old"),
        ("heldout_checks", 0),
        ("max_whole_error", 0.1),
        ("derived", "other"),
    ):
        with pytest.raises(ValueError):
            load({**rec, k: value})


def test_identity_guard_ignores_wall_time_only():
    c, _, _, _ = inputs()
    c.update(
        eligible=torch.ones(10),
        extra=torch.ones(10),
        reference=torch.ones(10),
        audit={},
        model_state={"layer": torch.randn(3)},
        probe_state={"weight": torch.randn(3)},
    )
    c["ssl"]["wall_seconds"] = 9
    q = deepcopy(c)
    q["ssl"]["wall_seconds"] = 13
    exact_replay(q, c)
    q["model_state"]["layer"][0] += 1
    with pytest.raises(AssertionError):
        exact_replay(q, c)
    q = deepcopy(c)
    q["ssl"]["epochs"] += 1
    with pytest.raises(ValueError):
        exact_replay(q, c)


@pytest.mark.parametrize("large", [True, False])
def test_both_historical_references_reject_score_drift(large):
    row = dict(c=0.68, nll=0.82)
    scores = {k: row.copy() for k in CONTROL_NAMES}
    scores.update({"matched_" + k: row.copy() for k in CHANGED})
    if large:
        ref = {
            k: row.copy()
            for k in (
                "matched_wsi",
                "rna",
                "matched_direct",
                "matched_late",
                "matched_new",
                "branch_joint",
                "branch_late",
            )
        }
    else:
        ref = {k: row.copy() for k in (*CONTROL_NAMES, "new_small", "new_small_four")}
    verify_scores(scores, ref, large)
    ref["branch_late" if large else "new_small_four"]["nll"] += 0.002
    with pytest.raises(AssertionError):
        verify_scores(scores, ref, large)
