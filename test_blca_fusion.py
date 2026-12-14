"""Synthetic checks for RNA penalties, fixed offsets and same-fold replay."""

import copy
import json
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import minimize
import torch

from cancer_parity import dct_bin_edges, discretize_labels, discrete_nll
from scripts import blca_fusion as fusion
from scripts import blca_head_audit as audit
from survival_readout import (
    COMBINED,
    DIRECT,
    FOUR,
    MODALITIES,
    RIDGE,
    _cox_risk_sets,
    _offsets,
    _weighted_targets,
    feature_blocks,
    fit_readout,
)
import test_four_cls_heads as synthetic

cohort_files = synthetic.cohort_files
one_cpu_thread = synthetic.one_cpu_thread
original_pair = synthetic.original_pair


def sample():
    x, t, e, _ = synthetic.sample()
    n = 48
    rng = np.random.default_rng(441)
    blocks = feature_blocks(x, rng.normal(size=(64, 17)), rng.normal(size=(64, 3)), rng.uniform(size=(64, 3)))
    return blocks, t[:n], e[:n], discretize_labels(t[:n], dct_bin_edges(t[:n], e[:n]))


def test_report_delta_rounding_and_provenance():
    source = Path(__file__).parent / "results/blca_heads_5090_uni/fold0_s13.json"
    row = json.loads(source.read_text(encoding="utf-8"))
    assert row["revision"] == "8b760367ebf5ac3b4e3977e36041cff854dc44c6"
    assert len(row["scores"]) == 11 and len(row["comparisons"]) == 15
    for key, info in row["comparisons"].items():
        a, b = key.split("_vs_")
        for metric in ("c", "nll"):
            assert round(row["scores"][a][metric] - row["scores"][b][metric], 5) == info[metric]


def test_penalties_hold_other_blocks_fixed():
    for name, original in (("rna", MODALITIES["rna"]), ("direct", DIRECT), ("joint", COMBINED)):
        weights, ridge = fusion.group_design(fusion.PLAN[name])
        assert weights == pytest.approx(original)
        assert ridge == pytest.approx(RIDGE)
    for key, plan in fusion.PLAN.items():
        weights, ridge = fusion.group_design(plan)
        assert sum(weights.values()) == pytest.approx(1)
        for group, multiplier in zip((MODALITIES["rna"], MODALITIES["wsi"], FOUR), plan):
            for block, fraction in group.items():
                if not multiplier:
                    assert block not in weights
                else:
                    assert ridge / weights[block] == pytest.approx(multiplier * RIDGE / fraction)
        if key.startswith("frozen_"):
            extra, reg = fusion.group_design((0, *plan[1:]))
            assert "rna" not in extra
            for block in extra:
                assert reg / extra[block] == pytest.approx(ridge / weights[block])
    for plan in ((0, 0, 0), (1, -1, 0), (1, 2, np.nan), (1, 2)):
        with pytest.raises(ValueError):
            fusion.group_design(plan)


def test_frozen_rna_matches_independent_primal_solver():
    blocks, t, e, y = sample()
    n = len(t)
    train = {k: x[:n] for k, x in blocks.items()}
    predictions = fusion.predict_fusion(blocks, t, e, y)
    rna = fit_readout(train, t, e, y, {"rna": 1.0})
    offset = rna.predict(blocks)[:, 0] - rna.intercept[0]
    for include_four, key in enumerate(("frozen_no_cls", "frozen_joint")):
        parts = []
        weights = dict(MODALITIES["wsi"])
        if include_four:
            weights.update(FOUR)
        for name, fraction in weights.items():
            x = blocks[name] - train[name].mean(0)
            parts.append(x * np.sqrt(fraction / np.square(x[:n]).sum(1).mean()))
        X = np.column_stack(parts)
        loss = _cox_risk_sets(t, e)

        def cost(beta):
            value, gradient = loss(offset[:n] + X[:n] @ beta)
            return value + 0.045 * (beta @ beta), X[:n].T @ gradient + 0.09 * beta

        solve = minimize(cost, np.zeros(X.shape[1]), jac=True, method="BFGS", options=dict(gtol=1e-8))
        assert np.linalg.norm(solve.jac) < 1e-6
        risk = offset + X @ solve.x
        bias = _offsets(risk[:n], *_weighted_targets(y, e))
        np.testing.assert_allclose(predictions[key], risk[n:, None] + bias, atol=2e-5, rtol=0)
        assert np.max(np.abs(predictions[key] - predictions["rna"])) > 1e-3
    assert np.max(np.abs(predictions["frozen_joint"] - predictions["frozen_no_cls"])) > 1e-3


def test_zero_blocks_and_individual_inference():
    blocks, t, e, y = sample()
    before = fusion.predict_fusion(blocks, t, e, y)
    for x in blocks.values():
        x[len(t) + 1 :] *= -75
    now = fusion.predict_fusion(blocks, t, e, y)
    for k in before:
        np.testing.assert_allclose(before[k][0], now[k][0], atol=1e-9)
    blocks, t, e, y = sample()
    for k in FOUR:
        blocks[k][:] = 0
    no_cls = fusion.predict_fusion(blocks, t, e, y)
    np.testing.assert_array_equal(no_cls["frozen_joint"], no_cls["frozen_no_cls"])
    for k in MODALITIES["wsi"]:
        blocks[k][:] = 0
    zero = fusion.predict_fusion(blocks, t, e, y)
    for k in ("frozen_joint", "frozen_no_cls", "direct_aligned", "joint_aligned", "no_cls_aligned"):
        np.testing.assert_allclose(zero[k], zero["rna"], atol=1e-5, rtol=0)


def test_fusion_predictions_ignore_all_validation_outcomes(monkeypatch):
    x, t, e, _ = synthetic.sample()
    blocks, train_t, train_e, _ = sample()
    n = len(train_t)
    stats = {key: blocks[key] for key in ("mean", "std")}
    predictions = []
    original = audit.score

    def capture(z, outcomes):
        predictions.append(z)
        return original(z, outcomes)

    monkeypatch.setattr(audit, "score", capture)
    for val in ((t[n:], e[n:]), (t[n:][::-1].copy(), 1 - e[n:])):
        ref = dict(train=(train_t, train_e), val=val)
        audit.compare_heads(
            torch.tensor(x),
            np.zeros((len(t) - n, 4)),
            torch.tensor(blocks["rna"]),
            stats,
            ref,
            dct_bin_edges(train_t, train_e),
            {},
            audit_fusion=True,
        )
    assert "frozen_joint" in predictions[0]
    for key in predictions[0]:
        np.testing.assert_array_equal(predictions[0][key], predictions[1][key])


def test_paired_nll_interval_uses_per_patient_weighted_loss():
    rng = np.random.default_rng(29)
    pred = {"a": rng.normal(size=(24, 4)), "b": rng.normal(size=(24, 4))}
    y = rng.integers(0, 4, size=24)
    e = np.repeat([0, 1], 12)
    diffs = []
    for i in range(24):
        values = [
            discrete_nll(torch.as_tensor(z[i : i + 1]), [y[i]], [1 - e[i]]).item() for z in pred.values()
        ]
        diffs.append(values[0] - values[1])
    row = {"a_vs_b": {"nll": np.mean(diffs)}}
    fusion.nll_intervals(pred, (None, e, y), row, 2000)
    counts = np.random.default_rng(3).multinomial(24, np.ones(24) / 24, size=2000)
    expected = np.quantile((counts * diffs).mean(1), [0.025, 0.975])
    got = row["a_vs_b"]["nll_interval"]
    np.testing.assert_allclose([got["lower"], got["upper"]], expected)
    row["a_vs_b"]["nll"] += 1
    with pytest.raises(ValueError, match="NLL"):
        fusion.nll_intervals(pred, (None, e, y), row, 2000)


@pytest.fixture(scope="module")
def previous(cohort_files, original_pair):
    head = audit.replay_matched(*cohort_files, original_pair, torch.device("cpu"), epochs=1, probe_epochs=1)
    # Exercise the production metadata check with tiny synthetic fixtures.
    return dict(head, ssl_epochs=20, probe_epochs=15)


def test_preflight_guard(previous, original_pair, cohort_files, tmp_path, monkeypatch, capsys):
    prior, heads = tmp_path / "prior.json", tmp_path / "heads.json"
    prior.write_text(json.dumps(original_pair))
    heads.write_text(json.dumps(previous))
    monkeypatch.setattr(audit.base, "discover", lambda args: iter([("blca", 0, *cohort_files)]))
    monkeypatch.setattr(audit.base, "fit_arm", lambda *a: pytest.fail("unexpected training"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: pytest.fail("unexpected GPU check"))
    args = ["--fusion", "--prior", str(prior), "--heads", str(heads)]
    audit.main(args)
    assert "11 head scores checked" in capsys.readouterr().out
    assert set(tmp_path.iterdir()) == {prior, heads}
    with pytest.raises(FileExistsError):
        audit.main(args + ["--replay-matched", "--out", str(heads)])
    for field, value in (("seed", 3), ("ssl_pairing", "control"), ("first_bag_only", False)):
        heads.write_text(json.dumps({**previous, field: value}))
        with pytest.raises(ValueError, match="head audit"):
            audit.main(args)
    bad = copy.deepcopy(previous)
    bad["scores"]["rna"]["c"] -= 0.1
    heads.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="zero-error"):
        audit.main(args)


def test_matched_fusion_end_to_end(previous, cohort_files, original_pair, monkeypatch):
    runs = []
    original = audit.base.fit_arm

    def record(*args):
        assert torch.equal(args[5], torch.arange(len(args[5])))
        runs.append(args[6])
        return original(*args)

    monkeypatch.setattr(audit.base, "fit_arm", record)
    monkeypatch.setattr(audit.base, "large_features", lambda *a: pytest.fail("unexpected large bag"))
    row = audit.replay_matched(
        *cohort_files, original_pair, torch.device("cpu"), epochs=1, probe_epochs=1, previous=previous
    )
    assert runs == [13]
    assert row["primary"] == "frozen_joint_vs_rna"
    assert len(row["scores"]) == 21
    assert len(row["comparisons"]) == len(set(fusion.CONTRASTS)) == 25
    for metric in ("c", "nll"):
        comparisons = row["comparisons"]
        total = comparisons["joint_vs_direct"][metric]
        assert total == pytest.approx(
            comparisons["joint_vs_no_cls_strong"][metric] + comparisons["no_cls_strong_vs_direct"][metric]
        )
    assert len(row["reference_abs_errors"]) == 11
    assert all(info["c"] == info["nll"] == 0 for info in row["reference_abs_errors"].values())
    assert "TCGA-" not in json.dumps(row, allow_nan=False)
    for info in row["comparisons"].values():
        assert info["c_interval"]["delta"] == pytest.approx(info["c"])
        assert info["nll_interval"]["valid_repeats"] == 2000
    for model, result in row["decomposition"].items():
        for metric, parts in result.items():
            assert parts["total"] == pytest.approx(row["comparisons"][model + "_vs_rna"][metric])
            assert parts["total"] == pytest.approx(
                parts["penalty_on_rna_only"] + parts["added_features_at_strong"]
            )
            assert parts["total"] == pytest.approx(
                parts["added_features_at_base"] + parts["penalty_in_fusion"]
            )
            assert parts["interaction"] == pytest.approx(
                parts["penalty_in_fusion"] - parts["penalty_on_rna_only"]
            )
