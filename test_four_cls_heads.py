"""No patient data. Numerical and isolation checks for the first-bag readout audit."""

import json

import numpy as np
import pytest
from scipy.optimize import check_grad
from threadpoolctl import threadpool_limits
import torch

from cancer_parity import dct_bin_edges, discretize_labels
from scripts import blca_head_audit as audit
from scripts.four_cls_heads import (
    _pooled_loss,
    fit_heads,
    fit_pooled,
    four_blocks,
    DEVIATION_FACTOR,
    INDEPENDENT_RIDGE,
)
from survival_readout import FOUR, RIDGE, _weighted_targets, fit_readout
import test_server_pairing as synthetic


cohort_files = synthetic.cohort_files
one_cpu_thread = synthetic.one_cpu_thread


def sample():
    rng = np.random.default_rng(345)
    x = rng.normal(size=(64, 12))
    t = np.arange(1, len(x) + 1, dtype=float)
    e = np.tile([1, 0, 1, 1], 16)
    return x, t, e, discretize_labels(t, dct_bin_edges(t, e))


def test_pooled_gradient_and_equal_penalty_on_common_direction():
    x, _, e, y = sample()
    targets, weights = _weighted_targets(y, e)
    theta = np.random.default_rng(729).normal(size=x.shape[1] * 4 + 4)

    def objective(b):
        return _pooled_loss(b, x, targets, weights, DEVIATION_FACTOR)

    assert check_grad(lambda b: objective(b)[0], lambda b: objective(b)[1], theta) < 2e-6
    beta = np.repeat(theta[: x.shape[1]], 4)
    common = np.r_[beta, theta[-4:]]
    assert objective(common)[0] == pytest.approx(_pooled_loss(common, x, targets, weights, 1)[0])
    assert INDEPENDENT_RIDGE * (beta @ beta) == pytest.approx(RIDGE * (theta[:12] @ theta[:12]))


def test_pooled_recovers_independent_and_moves_towards_shared():
    x, t, e, y = sample()
    blocks = four_blocks(x)
    heads = fit_heads(x, t, e, y)
    independent = fit_pooled(blocks, e, y, factor=1)
    np.testing.assert_allclose(
        independent.predict(blocks),
        heads["independent"].predict(blocks),
        atol=1e-4,
        rtol=0,
    )

    def spread(head):
        return sum(np.square(b - b.mean(axis=1, keepdims=True)).sum() for b in head.coefficients.values())

    strong = fit_pooled(blocks, e, y, factor=1000)
    assert spread(strong) < spread(heads["pooled"]) < spread(independent)
    np.testing.assert_allclose(strong.predict(blocks), heads["shared"].predict(blocks), atol=0.005)
    historical = fit_readout(blocks, t, e, y, FOUR, objective="discrete")
    np.testing.assert_allclose(historical.predict(blocks), heads["historical_discrete"].predict(blocks))


def test_no_validation_statistics_in_prediction_and_train_rescaling_invariance():
    x, t, e, y = sample()
    val = np.random.default_rng(871).normal(size=(5, 12))
    head = fit_heads(x, t, e, y)["pooled"]
    baseline = head.predict(four_blocks(val))
    altered = val.copy()
    altered[1:] *= 500
    np.testing.assert_allclose(head.predict(four_blocks(altered))[:1], baseline[:1], atol=1e-10)
    scale = np.repeat([3.0, 0.12, 12.0, 1.1], 3)
    modified = fit_pooled(four_blocks(x * scale + 7), e, y)
    np.testing.assert_allclose(modified.predict(four_blocks(val * scale + 7)), baseline, atol=1e-7)


def test_opposite_early_and_late_hazards_do_not_force_one_direction():
    # Two equally sized groups. Each quartile has 80 events and 80 rows are censored last.
    # In the + group 60 fail early but only 5 fail in the last bin, versus 20 and 75.
    x = np.zeros((400, 4))
    for i, count in enumerate((60, 45, 25, 5, 65)):
        x[80 * i : 80 * (i + 1), 0] = np.where(np.arange(80) < count, 1, -1)
    t = np.arange(400, dtype=float)
    e = (t < 320).astype(float)
    y = discretize_labels(t, dct_bin_edges(t, e))
    heads = fit_heads(x, t, e, y)
    examples = four_blocks(np.array([[1, 0, 0, 0], [-1, 0, 0, 0]]))
    plus, minus = heads["pooled"].predict(examples)
    assert plus[0] > minus[0] and plus[-1] < minus[-1]
    for key in ("shared", "cox"):
        a, b = heads[key].predict(examples)
        np.testing.assert_allclose(a - b, a[0] - b[0])


def test_invalid_inputs_fail():
    x, _, e, y = sample()
    with pytest.raises(ValueError, match="matrix"):
        four_blocks(x[:, :-1])
    with pytest.raises(ValueError, match="bin"):
        fit_pooled(four_blocks(x), e, np.zeros_like(y))
    with pytest.raises(ValueError, match="penalty"):
        fit_pooled(four_blocks(x), e, y, factor=0)
    x[0, 0] = np.nan
    with pytest.raises(ValueError, match="block"):
        fit_pooled(four_blocks(x), e, y)


@pytest.fixture(scope="module")
def original_pair(cohort_files):
    manifest, ref, report = cohort_files
    row = synthetic.run(manifest, ref, report)
    return dict(row, **audit.CELL, protocol="test", data_hash=audit.base.fingerprint(report["input_sha256"]))


@pytest.mark.parametrize(
    "key,value",
    [
        ("data_hash", "other"),
        ("fold", 1),
        ("seed", 29),
        ("encoder", "uni2-h"),
        ("cancer", "luad"),
        ("val_size", 100),
    ],
)
def test_wrong_source_is_rejected(cohort_files, original_pair, key, value):
    with pytest.raises(ValueError):
        audit.reference_scores({**original_pair, key: value}, cohort_files[2])


def test_preflight_does_not_fit_or_write(cohort_files, original_pair, monkeypatch, tmp_path, capsys):
    path = tmp_path / "prior.json"
    path.write_text(json.dumps(original_pair))

    def discover(args):
        assert (args.encoder, args.cancers, args.folds) == ("uni", ["blca"], [0])
        yield "blca", 0, *cohort_files

    monkeypatch.setattr(audit.base, "discover", discover)
    monkeypatch.setattr(audit, "replay_matched", lambda *a: pytest.fail("unexpected replay"))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: pytest.fail("unexpected CUDA check"))
    audit.main(["--prior", str(path), "--out", str(tmp_path / "new" / "result.json")])
    assert "No training" in capsys.readouterr().out
    assert list(tmp_path.iterdir()) == [path]
    prior_bytes = path.read_bytes()
    with pytest.raises(FileExistsError):
        audit.main(["--prior", str(path), "--out", str(path), "--replay-matched"])
    assert path.read_bytes() == prior_bytes
    with pytest.raises(SystemExit):
        audit.main(["--preflight", "--replay-matched"])
    assert len(audit.version()) == 64


def test_one_matched_replay_reproduces_first_bag_only(cohort_files, original_pair, monkeypatch):
    count = []
    original = audit.base.fit_arm

    def record_arm(*args):
        assert torch.equal(args[5], torch.arange(len(args[5])))
        count.append(args[6])
        return original(*args)

    monkeypatch.setattr(audit.base, "fit_arm", record_arm)
    monkeypatch.setattr(audit.base, "large_features", lambda *a: pytest.fail("unexpected large bag"))
    with threadpool_limits(limits=1):
        row = audit.replay_matched(
            *cohort_files, original_pair, torch.device("cpu"), epochs=1, probe_epochs=1
        )
    assert count == [13]
    assert len(row["reference_abs_errors"]) == 7
    for diff in row["reference_abs_errors"].values():
        assert diff["c"] == 0 and diff["nll"] < 1e-7
    assert "pooled" in row["scores"] and "probe" in row["scores"]
    assert "TCGA-" not in json.dumps(row, allow_nan=False)
    for name, info in row["comparisons"].items():
        a, b = name.split("_vs_")
        assert info["nll"] == pytest.approx(row["scores"][a]["nll"] - row["scores"][b]["nll"])
        assert info["c_interval"]["delta"] == pytest.approx(info["c"])
        assert info["c_interval"]["valid_repeats"] > 0


def test_changed_probe_or_small_bag_is_not_silently_accepted(cohort_files, original_pair):
    import copy

    prior = copy.deepcopy(original_pair)
    prior["small_scores"]["matched_four"]["nll"] += 0.05
    with pytest.raises(ValueError, match="mismatch for cox"):
        audit.replay_matched(*cohort_files, prior, torch.device("cpu"), epochs=1, probe_epochs=1)


def test_direct_and_rna_do_not_enter_the_four_head_fit(monkeypatch):
    x, t, e, _ = sample()
    train, val = slice(None, 48), slice(48, None)
    ref = {"train": (t[train], e[train]), "val": (t[val], e[val])}
    edges = dct_bin_edges(*ref["train"])
    rng = np.random.default_rng(124)
    rna = torch.tensor(rng.normal(size=(64, 20)))
    stats = {name: rng.normal(size=(64, 3)) for name in ("mean", "std")}
    probe = rng.normal(size=(16, 4))
    frozen = torch.tensor(x)
    before = audit.compare_heads(frozen, probe, rna, stats, ref, edges, {})
    rna[train] *= -1
    stats["mean"] *= -1
    after = audit.compare_heads(frozen, probe, rna, stats, ref, edges, {})
    for key in ("pooled", "independent", "historical_discrete", "shared", "cox", "probe"):
        assert before["scores"][key] == after["scores"][key]
    assert before["scores"]["direct"] != after["scores"]["direct"]

    predictions = []
    original = audit.score

    def capture(z, outcomes):
        predictions.append(z)
        return original(z, outcomes)

    monkeypatch.setattr(audit, "score", capture)
    audit.compare_heads(frozen, probe, rna, stats, ref, edges, {})
    ref["val"] = (t[val][::-1].copy(), 1 - e[val])
    audit.compare_heads(frozen, probe, rna, stats, ref, edges, {})
    for key in predictions[0]:
        np.testing.assert_array_equal(predictions[0][key], predictions[1][key])
