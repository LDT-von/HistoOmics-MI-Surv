"""Same-patient interpretation on synthetic data only."""

import json

import numpy as np
import pytest
import torch

from scripts import blca_head_audit as audit
from scripts import miib_branches as branch
from scripts.four_cls_heads import INDEPENDENT_RIDGE, four_blocks
from survival_readout import CLS, FOUR, fit_readout
import test_blca_fusion as synthetic

one_cpu_thread = synthetic.one_cpu_thread
cohort_files = synthetic.cohort_files
original_pair = synthetic.original_pair
previous = synthetic.previous


def test_fixed_branch_removal_and_train_centered_difference():
    blocks, t, e, y = synthetic.sample()
    n = len(t)
    tr = {k: v[:n] for k, v in blocks.items()}
    va = {k: v[n:] for k, v in blocks.items()}
    head = fit_readout(tr, t, e, y, FOUR, objective="discrete", ridge=INDEPENDENT_RIDGE)
    singles = 2 * blocks["wsi_cls"] + blocks["rna_cls"]
    predictions, attrs = branch.branch_audit(head, blocks, singles, t, e, y)
    assert attrs["max_reconstruction_error"] < 1e-10
    for k in CLS:
        muted = {**va, k: np.broadcast_to(head.centers[k], va[k].shape)}
        np.testing.assert_allclose(predictions["without_" + k], head.predict(muted), atol=1e-12)
        diff = head.predict(va) - head.predict(muted)
        np.testing.assert_allclose(attrs["branches"][k]["mean_abs_by_bin"], np.abs(diff).mean(0))
    additive = va.copy()
    for k, s in (("fusion", blocks["wsi_cls"] + blocks["rna_cls"]), ("synergy", singles)):
        additive[k] = s[n:] - s[:n].mean(0) + head.centers[k]
    np.testing.assert_allclose(predictions["additive"], head.predict(additive), atol=1e-12)
    changed = {k: v.copy() for k, v in blocks.items()}
    for v in changed.values():
        v[n + 1 :] *= -100
    singles[n + 1 :] += 300
    again, _ = branch.branch_audit(head, changed, singles, t, e, y)
    for k in predictions:
        np.testing.assert_allclose(predictions[k][0], again[k][0], atol=1e-10)


def test_additive_encodings_have_zero_interaction_and_refits_match_zero_block_fit():
    blocks, t, e, y = synthetic.sample()
    n = len(t)
    blocks["fusion"] = blocks["wsi_cls"] + blocks["rna_cls"] + 5.0
    singles = 2 * blocks["wsi_cls"] - blocks["rna_cls"]
    blocks["synergy"] = singles - 3.0

    def fit(data):
        tr = {k: v[:n] for k, v in data.items()}
        return fit_readout(tr, t, e, y, FOUR, objective="discrete", ridge=INDEPENDENT_RIDGE)

    head = fit(blocks)
    va = {k: v[n:] for k, v in blocks.items()}
    result, _ = branch.branch_audit(head, blocks, singles, t, e, y)
    np.testing.assert_allclose(result["additive"], head.predict(va), atol=1e-12)
    muted = dict(blocks, synergy=np.zeros_like(singles))
    np.testing.assert_allclose(result["refit_no_synergy"], fit(muted).predict(va), atol=1e-4)
    muted["fusion"] = np.zeros_like(singles)
    np.testing.assert_allclose(result["refit_modal_only"], fit(muted).predict(va), atol=1e-4)
    with pytest.raises(ValueError, match="four-CLS"):
        branch.branch_audit(head, blocks, singles[:-1], t, e, y)


def test_real_pool_single_inputs_match_direct_patient_calls():
    model = audit.base.FlexibleMIIB(16, 21, 8).eval()
    bags = [audit.base.RealBag(torch.randn(i, 16)) for i in (2, 5, 7)]
    rna = torch.randn(len(bags), 21)
    with torch.no_grad():
        observed = branch.synergy_single_inputs(model, bags, rna, torch.device("cpu"))
        for i, bag in enumerate(bags):
            w = bag.x[None] + model.path_type
            r = model.rna_input(rna[i : i + 1])
            expected = model.synergy(w) + model.synergy(r)
            np.testing.assert_allclose(observed[i], expected[0].numpy())
            actual = four_blocks(model.four_cls([bag.x[None]], rna[i : i + 1]).numpy())
            np.testing.assert_allclose(actual["wsi_cls"], model.fusion(w).numpy())
            np.testing.assert_allclose(actual["rna_cls"], model.fusion(r).numpy())


def test_interpret_preflight_and_output_guard(
    original_pair, previous, cohort_files, tmp_path, monkeypatch, capsys
):
    prior, heads = tmp_path / "prior.json", tmp_path / "head.json"
    prior.write_text(json.dumps(original_pair))
    heads.write_text(json.dumps(previous))
    monkeypatch.setattr(audit.base, "discover", lambda args: iter([("blca", 0, *cohort_files)]))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: pytest.fail("GPU accessed"))
    monkeypatch.setattr(audit.base, "fit_arm", lambda *a: pytest.fail("Unexpected training"))
    args = ["--interpret", "--prior", str(prior), "--heads", str(heads)]
    audit.main(args + ["--preflight"])
    assert "11 head scores checked" in capsys.readouterr().out
    assert set(tmp_path.iterdir()) == {prior, heads}
    with pytest.raises(SystemExit):
        audit.main(args + ["--fusion"])
    with pytest.raises(FileExistsError):
        audit.main(args + ["--replay-matched", "--out", str(prior)])
    heads.write_text(json.dumps({**previous, "ssl_pairing": "control"}))
    with pytest.raises(ValueError, match="matched run"):
        audit.main(args)


def test_one_matched_interpretation_only(original_pair, previous, cohort_files, monkeypatch):
    original = audit.base.fit_arm
    count = []

    def record(*args):
        count.append(args[6])
        assert torch.equal(args[5], torch.arange(len(args[5])))
        return original(*args)

    monkeypatch.setattr(audit.base, "fit_arm", record)
    monkeypatch.setattr(audit.fusion, "predict_fusion", lambda *a: pytest.fail("Unexpected RNA offset"))
    monkeypatch.setattr(audit.base, "large_features", lambda *a: pytest.fail("Unexpected extra bag"))
    row = audit.replay_matched(
        *cohort_files,
        original_pair,
        torch.device("cpu"),
        epochs=1,
        probe_epochs=1,
        previous=previous,
        interpret=True,
    )
    assert count == [13]
    assert len(row["reference_abs_errors"]) == 11
    assert all(err == {"c": 0, "nll": 0} for err in row["reference_abs_errors"].values())
    assert row["primary"] == "independent_vs_without_synergy"
    assert "frozen_joint" not in row["scores"]
    assert set(row["attribution"]["branches"]) == set(CLS)
    assert row["alignment"]["val"]["n"] == row["val_size"]
    assert len(row["comparisons"]) == len(branch.CONTRASTS)
    for pair, info in row["comparisons"].items():
        a, b = pair.split("_vs_")
        assert row["scores"][a]["c"] - row["scores"][b]["c"] == pytest.approx(info["c_interval"]["delta"])
        assert info["nll_interval"]["valid_repeats"] == 2000
    assert "TCGA-" not in json.dumps(row, allow_nan=False)
