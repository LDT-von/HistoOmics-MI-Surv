import json
import numpy as np
import pytest
import torch
import test_server_pairing as synthetic
from scripts import blca_two_heads as two

one_cpu_thread = synthetic.one_cpu_thread
cohort_files = synthetic.cohort_files


@pytest.mark.parametrize("rising", [True, False])
def test_plateau(tmp_path, monkeypatch, rising):
    # Control the scalar and drift but keep real gradients and both view calls.
    original = two.miib.miib_loss
    geometry = two.miib.cls_geometry_loss
    calls = 0

    def objective(*args, **kwargs):
        nonlocal calls
        calls += 1
        loss, terms = original(*args, **kwargs)
        return loss - loss.detach() + 1 + int(rising) * calls * 0.01, terms

    def fixed(*args):
        loss = geometry(*args)
        return loss - loss.detach() + 1

    monkeypatch.setattr(two.miib, "miib_loss", objective)
    monkeypatch.setattr(two.miib, "cls_geometry_loss", fixed)
    monkeypatch.setattr(two.convergence.Monitor, "representations", lambda *args: diagnostics())
    bags = [two.base.RealBag(torch.randn(12, 16)) for _ in range(4)]
    model, info = two.train_encoder(bags, bags, torch.randn(4, 23), torch.device("cpu"), tmp_path, limit=34)
    assert info["best_epoch"] == 20
    if rising:
        assert info["stop"] == "max_epochs" and info["epochs"] == 34 and info["selected_epoch"] == 20
        assert info["final"]["trend"] == "degrading"
    else:
        assert info["stop"] == "stable" and info["epochs"] == info["selected_epoch"] == 32
    tag = "best" if rising else "last"
    saved = torch.load(tmp_path / f"encoder_{tag}.pt", weights_only=True)
    assert all(torch.equal(v, saved["model_state"][k]) for k, v in model.state_dict().items())
    history = [json.loads(line) for line in (tmp_path / "history.jsonl").read_text().splitlines()]
    assert history[-1]["lr"] == pytest.approx(history[0]["lr"] / 4)
    assert all(h["best_epoch"] is None for h in history[:19])


def test_monitor_does_not_change_training():
    bags = [two.base.RealBag(torch.randn(12, 16)) for _ in range(8)]
    model = two.base.FlexibleMIIB(width=16, rna_dim=23, heads=8).train()
    rna = torch.randn(8, 23)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    args = (model, bags, bags, rna, torch.device("cpu"))
    state = torch.get_rng_state()
    value = two.fixed_training_loss(*args)
    assert torch.equal(state, torch.get_rng_state())
    torch.rand(51)
    assert value == two.fixed_training_loss(*args)
    assert model.training and all(p.grad is None for p in model.parameters())
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())


def diagnostics(drift=0.0, variance=1.0):
    return {
        k: dict.fromkeys(two.sr.CLS, v)
        for k, v in [("drift_1", drift), ("drift_window", drift), ("cls_variance", variance)]
    }


@pytest.mark.parametrize("mode", ["drift", "collapse", "improving", "oscillating"])
def test_not_stable(mode):
    monitor = two.convergence.Monitor([None] * 4, torch.randn(4, 16), 256)
    diag = diagnostics(0.2 if mode == "drift" else 0.0, 0.0 if mode == "collapse" else 1.0)
    for i in range(45):
        loss = {"improving": 1.0 - i * 0.01, "oscillating": 1.0 + (-1) ** i * 0.1}.get(mode, 1.0)
        row = monitor.update(loss, diag)
        assert not row["stable"]


def test_loss_terms_unchanged():
    views = tuple(
        tuple(torch.nn.functional.normalize(torch.randn(8, 16, requires_grad=True)) for _ in range(4))
        for _ in range(2)
    )
    old = two.miib.miib_loss(views, two.miib.MIIB_SETTINGS)
    value, t = two.miib.miib_loss(views, two.miib.MIIB_SETTINGS, return_terms=True)
    assert all(not x.requires_grad for x in t.values())
    expected = (
        t["diversity"]
        - t["alignment"]
        - t["synergy_alignment"]
        - two.miib.MIIB_SETTINGS["entropy_weight"] * (t["entropy"] + t["synergy_entropy"])
    )
    assert torch.equal(old, value) and torch.equal(expected, value)
    assert all(
        torch.equal(a, b)
        for a, b in zip(torch.autograd.grad(old, views[0]), torch.autograd.grad(value, views[0]))
    )


def test_preflight(monkeypatch, tmp_path):
    def discover(args):
        assert (args.encoder, args.cancers, args.folds) == ("uni", ["blca"], list(range(5)))
        return [("blca", i, None, None, {"input_sha256": {}}) for i in args.folds]

    monkeypatch.setattr(two.base, "discover", discover)
    monkeypatch.setattr(two.sys, "argv", ["script", "--out", str(tmp_path), "--preflight"])
    two.main()
    assert not list(tmp_path.iterdir())


def test_frozen_pair(cohort_files, tmp_path, monkeypatch):
    count = []
    original = two.miib.encode_probe_features

    def capture(model, *args):
        assert not model.training
        if any(p.requires_grad for p in model.parameters()):
            assert len(args[0]) == 16
            return original(model, *args)
        count.append(original(model, *args))
        return count[-1]

    monkeypatch.setattr(two.miib, "encode_probe_features", capture)
    row = two.run_fold(*cohort_files, 0, torch.device("cpu"), tmp_path, limit=20)
    assert len(count) == 1 and row["ssl"]["steps"] == 40 and row["ssl"]["stop"] == "max_epochs"
    assert set(row["ssl"]["final"]["drift_window"]) == set(two.sr.CLS)
    assert set(row["scores"]) == {"four", "single_fusion"}
    assert row["heads"]["four"]["width"] == 64 and row["heads"]["single_fusion"]["width"] == 16
    with np.load(tmp_path / "four_best.npz") as a, np.load(tmp_path / "single_fusion_best.npz") as b:
        np.testing.assert_array_equal(a["center"][:16], b["center"])
        np.testing.assert_allclose(2 * a["scale"][:16], b["scale"])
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
    for name, weights, ridge in (("four", two.sr.FOUR, 0.0075), ("single_fusion", {"fusion": 1.0}, 0.0075)):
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
        for file in two.ARTIFACTS:
            (folder / file).write_bytes(b"sample")
        np.save(folder / "delta.npy", np.full(2000, fold / 100))
        return dict(
            scores={k: dict(c=0.6 + (fold / 100 if k == "four" else 0), nll=0.9) for k in two.HEADS},
            heads={
                k: dict(converged=True, grad_inf=1e-9, inputs=v, ridge=0.0075, train_mean_squared_norm=1.0)
                for k, v in two.HEADS.items()
            },
            ssl=dict(stop="stable", best_epoch=20, selected_epoch=32, epochs=32, final=dict(stable=True)),
            four_minus_single=dict(c=fold / 100, nll=0),
        )

    monkeypatch.setattr(two, "run_fold", fake)
    tasks = [("blca", i, None, None, dict(input_sha256={})) for i in range(5)]
    with pytest.raises(ValueError, match="five complete"):
        two.queue(tasks[:2], tmp_path, torch.device("cpu"))
    two.queue(tasks, tmp_path, torch.device("cpu"))
    two.queue(tasks, tmp_path, None)
    assert calls == list(range(5))
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["conditional_delta_c_95"] == pytest.approx([0.02, 0.02])
    assert summary["status"] == "all_stable"
    summary["folds"][1]["heads"]["four"]["converged"] = False
    with pytest.raises(ValueError, match="unconverged"):
        two.summarize(summary["folds"], np.zeros((5, 2000)))
    for file in ("summary.json", "fold0/report.json", "fold1/encoder_best.pt", "fold2/report.sha256"):
        path = tmp_path / file
        old = path.read_bytes()
        path.write_bytes(b"{}")
        with pytest.raises(ValueError):
            two.queue(tasks, tmp_path, None)
        path.write_bytes(old)
    (tmp_path / "fold1" / "delta.npy").write_bytes(b"bad")
    with pytest.raises(ValueError, match="damaged"):
        two.queue(tasks, tmp_path, None)


def test_failure_not_published(tmp_path, monkeypatch):
    def fail(*args):
        raise RuntimeError("injected failure")

    monkeypatch.setattr(two, "run_fold", fail)
    with pytest.raises(RuntimeError, match="injected"):
        two.queue([("blca", 0, None, None, dict(input_sha256={}))], tmp_path, torch.device("cpu"))
    assert not (tmp_path / "summary.json").exists() and not (tmp_path / "fold0").exists()
    assert len(list(tmp_path.glob(".fold0-*/failure.json"))) == 1
