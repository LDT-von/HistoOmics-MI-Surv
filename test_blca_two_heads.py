import json
import numpy as np
import pytest
import torch
import test_server_pairing as synthetic
from scripts import blca_two_heads as two

one_cpu_thread = synthetic.one_cpu_thread
cohort_files = synthetic.cohort_files


def test_plateau(tmp_path, monkeypatch):
    # Constant forward loss, but retain real gradients and both view calls.
    def constant(loss):
        return loss - loss.detach() + 1.0

    for name in ("miib_loss", "cls_geometry_loss"):
        original = getattr(two.miib, name)
        monkeypatch.setattr(two.miib, name, lambda *args, fn=original: constant(fn(*args)))
    bags = [two.base.RealBag(torch.randn(12, 16)) for _ in range(4)]
    _, info = two.train_encoder(bags, bags, torch.randn(4, 23), torch.device("cpu"), tmp_path)
    assert info["stop"] == "plateau" and info["epochs"] == 20 and info["best_epoch"] == 1
    history = [json.loads(line) for line in (tmp_path / "history.jsonl").read_text().splitlines()]
    assert history[-1]["lr"] == pytest.approx(history[0]["lr"] / 4)


def test_preflight(monkeypatch, tmp_path):
    def discover(args):
        assert (args.encoder, args.cancers, args.folds) == ("uni", ["blca"], list(range(5)))
        return [("blca", i, None, None, {}) for i in args.folds]

    monkeypatch.setattr(two.base, "discover", discover)
    monkeypatch.setattr(two.sys, "argv", ["script", "--out", str(tmp_path), "--preflight"])
    two.main()
    assert not list(tmp_path.iterdir())


def test_frozen_pair(cohort_files, tmp_path, monkeypatch):
    count = []
    original = two.miib.encode_probe_features

    def capture(model, *args):
        assert not model.training and not any(p.requires_grad for p in model.parameters())
        count.append(original(model, *args))
        return count[-1]

    monkeypatch.setattr(two.miib, "encode_probe_features", capture)
    row = two.run_fold(*cohort_files, 0, torch.device("cpu"), tmp_path, limit=2)
    assert len(count) == 1 and row["ssl"]["steps"] == 4 and row["ssl"]["stop"] == "limit"
    assert set(row["scores"]) == {"four", "single_fusion"}
    assert row["heads"]["four"]["width"] == 64 and row["heads"]["single_fusion"]["width"] == 16
    with np.load(tmp_path / "four_best.npz") as a, np.load(tmp_path / "single_fusion_best.npz") as b:
        for key in ("center", "scale"):
            np.testing.assert_array_equal(a[key][:16], b[key])
        assert list(b["keys"]) == ["fusion"]
    for tag in ("best", "last"):
        state = torch.load(tmp_path / f"encoder_{tag}.pt", weights_only=True)
        assert state["epoch"] == row["ssl"]["best_epoch" if tag == "best" else "epochs"]


def test_training_only_and_reference(tmp_path):
    x = np.random.default_rng(13).normal(size=(80, 32))
    t = np.arange(1, 81, dtype=float)
    e = (t % 3 != 0).astype(float)
    edges = np.array([-np.inf, 15, 30, 45, np.inf])
    train = t[:60], e[:60]
    ref = dict(train=train, val=(t[60:], e[60:]))
    two.compare(x, ref, edges, tmp_path, 0)
    other = tmp_path / "other"
    other.mkdir()
    two.compare(x, dict(train=train, val=(t[60:][::-1].copy(), e[60:])), edges, other, 0)
    for name, weights, ridge in (("four", two.sr.FOUR, 0.0075), ("single_fusion", {"fusion": 1.0}, 0.03)):
        fit = two.sr.fit_readout(
            two.four_blocks(x[:60]),
            *train,
            two.base.discretize_labels(train[0], edges),
            weights,
            objective="discrete",
            ridge=ridge,
        )
        with np.load(tmp_path / f"{name}_best.npz") as a, np.load(other / f"{name}_best.npz") as b:
            for k in a.files:
                np.testing.assert_array_equal(a[k], b[k])
            z = ((x[:, : len(a["center"])] - a["center"]) * a["scale"]) @ a["coef"] + a["intercept"]
            np.testing.assert_allclose(z, fit.predict(two.four_blocks(x)), atol=1e-4)


def test_queue_resume_and_corruption(tmp_path, monkeypatch):
    calls = []

    def fake(m, r, h, fold, device, folder):
        calls.append(fold)
        np.save(folder / "delta.npy", np.full(2000, fold / 100))
        return dict(
            scores={k: dict(c=0.6, nll=0.9) for k in two.HEADS},
            heads={k: dict(converged=True) for k in two.HEADS},
            ssl=dict(stop="plateau"),
            four_minus_single=dict(c=fold / 100, nll=0),
        )

    monkeypatch.setattr(two, "run_fold", fake)
    tasks = [("blca", i, None, None, dict(input_sha256={})) for i in range(5)]
    with pytest.raises(ValueError, match="five complete"):
        two.queue(tasks[:2], tmp_path, None)
    two.queue(tasks, tmp_path, None)
    assert calls == list(range(5))
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["conditional_delta_c_95"] == pytest.approx([0.02, 0.02])
    (tmp_path / "fold1" / "delta.npy").write_bytes(b"bad")
    with pytest.raises(ValueError, match="damaged"):
        two.queue(tasks, tmp_path, None)
