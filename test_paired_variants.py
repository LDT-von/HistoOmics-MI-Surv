"""Train/validation isolation and fixed-vector ablations for two post-training comparisons."""

from copy import deepcopy

import numpy as np
import pytest
import torch
from threadpoolctl import threadpool_limits

from scripts.miib_subbags import VIEWS
from scripts.paired_rna_query import VARIANT, check_candidate, evaluate_pair
from scripts.paired_subbags import predictions, stability
from survival_readout import Readout


def inputs():
    n, total = 32, 42
    rng = torch.Generator().manual_seed(280)

    def rand(*shape):
        return torch.randn(*shape, generator=rng)

    history = [dict(epoch=i + 1, batches=4) for i in range(20)]
    c = dict(
        seed=13,
        indices=torch.randperm(total, generator=rng),
        train_size=n,
        four=rand(total, 32),
        rna=rand(total, 13),
        mean=rand(total, 8),
        std=rand(total, 8).abs(),
        logits=rand(total - n, 4),
        time=torch.arange(1, total + 1, dtype=torch.float32),
        event=(torch.arange(total) % 3 != 1).float(),
        model_kwargs=dict(width=8, heads=2, rna_dim=13),
        ssl=dict(history=history, epochs=20, geometry_weight=1.0, optimizer_steps=80),
        history=history[:15],
    )
    q = deepcopy(c)
    q.update(
        variant=VARIANT,
        four=rand(total, 32),
        unconditioned_synergy=rand(total, 8),
        probe_state=dict(weight=rand(4, 32), bias=rand(4)),
    )
    q["logits"] = torch.nn.functional.linear(q["four"][n:], **q["probe_state"])
    views = {k: rand(total, 32) for k in VIEWS}
    views["first"] = c["four"]
    stats = dict(count=torch.full((total,), 16), mean=rand(total, 8), std=rand(total, 8).abs())
    return c, q, views, stats


def test_candidate_identity_and_probe_replay_checks():
    c, q, _, _ = inputs()
    check_candidate(c, q)
    bad = deepcopy(q)
    bad["indices"] = bad["indices"].roll(1)
    with pytest.raises(ValueError):
        check_candidate(c, bad)
    bad = deepcopy(q)
    bad["history"].pop()
    with pytest.raises(ValueError):
        check_candidate(c, bad)
    bad = deepcopy(q)
    bad["logits"][-1, 0] += 0.1
    with pytest.raises(AssertionError):
        check_candidate(c, bad)


def test_fixed_risk_statistics_only_on_eligible_rows():
    h = Readout({"a": np.array([1.0])}, {"a": np.ones((1, 1))}, np.array([9.0, 10.0, 11.0, 12.0]))
    values = dict(first=[97, 1, 2, 3], second=[43, 3, 2, 1], even=[4, 1, 2, 3], odd=[33, 1, 2, 3])
    z = stability(
        h,
        {k: dict(a=np.array(v)[:, None]) for k, v in values.items()},
        np.array([False, True, True, True]),
    )
    assert z["single_correlation"] == pytest.approx(-1)
    assert z["single_relative"] == pytest.approx(2.0)
    assert z["pooled_correlation"] == pytest.approx(1.0)
    assert z["pooled_rms"] == 0.0


def test_holdout_outcomes_and_other_patients_cannot_change_fixed_predictions():
    c, q, views, stats = inputs()

    def both():
        with threadpool_limits(limits=1):
            a, _ = evaluate_pair(c, q)
            b, _ = predictions(c, views, stats)
        for k in ("direct", "late_equal", "rna", "wsi"):
            np.testing.assert_allclose(a[k], b[k], atol=1e-10)
        np.testing.assert_allclose(a["geometry_joint"], b["first_joint"], atol=1e-10)
        return a, b

    before = both()
    n = c["train_size"]
    c["time"][n:] = 0
    c["event"][n:] = 0
    for k in ("rna", "mean", "std"):
        c[k][-1] *= 3
    for k in ("four", "unconditioned_synergy"):
        q[k][-1] *= 3
    for x in views.values():
        x[-1] *= 3
    for k in ("mean", "std"):
        stats[k][c["indices"][-1]] *= 3
    after = both()
    for a, b in zip(before, after):
        for k in a:
            np.testing.assert_array_equal(a[k][:-1], b[k][:-1])
    assert not np.allclose(before[0]["query_joint"][-1], after[0]["query_joint"][-1])
    assert not np.allclose(before[1]["large_average"][-1], after[1]["large_average"][-1])


def test_identical_representations_eliminate_all_paired_differences():
    c, q, views, stats = inputs()
    q["four"] = c["four"]
    q["unconditioned_synergy"] = c["four"].chunk(4, 1)[3]
    views = {k: c["four"] for k in views}
    for k in ("mean", "std"):
        stats[k][c["indices"]] = c[k]
    with threadpool_limits(limits=1):
        a, _ = evaluate_pair(c, q)
        b, d = predictions(c, views, stats)
    for name in ("synergy", "joint", "residual", "four"):
        for arm in ("query", "off"):
            np.testing.assert_array_equal(a["geometry_" + name], a[arm + "_" + name])
    for k in ("average_joint", "whole_joint", "large_average", "large_whole"):
        np.testing.assert_array_equal(b["first_joint"], b[k])
    for metric in d.values():
        assert metric["single_rms"] == metric["pooled_rms"] == 0
