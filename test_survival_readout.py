import numpy as np
import pytest
from scipy.optimize import check_grad

from survival_readout import _cox_risk_sets, fit_readout, feature_blocks, COMBINED, DIRECT, MODALITIES, RIDGE
from scripts.compare_survival_readouts import compare


def fixture():
    g = np.random.default_rng(552)
    return dict(
        time=np.arange(1, 61, dtype=float),
        event=np.array([1.0, 1.0, 0.0] * 20),
        mean=g.normal(size=(60, 8)),
        std=g.uniform(size=(60, 8)),
        rna=g.normal(size=(60, 23)),
        four=g.normal(size=(60, 32)),
        train_size=45,
        logits=g.normal(size=(15, 4)),
        seed=3,
        ssl_epochs=20,
    )


@pytest.mark.parametrize("weights", [DIRECT, COMBINED])
def test_zero_added_blocks_isolate_the_effective_rna_penalty(weights):
    # Non-RNA blocks contain no signal. Only block scaling can change the RNA fit.
    c = fixture()
    blocks = feature_blocks(*(c[k] for k in ("four", "rna", "mean", "std")))
    for key in blocks:
        if key != "rna":
            blocks[key].fill(0)
    n = c["train_size"]
    train = {k: v[:n] for k, v in blocks.items()}
    val = {k: v[n:] for k, v in blocks.items()}
    t, e = c["time"][:n], c["event"][:n]

    def predict(w, ridge):
        return fit_readout(train, t, e, (t - 1) // 12, w, ridge=ridge).predict(val)

    rna = MODALITIES["rna"]
    fraction = weights["rna"]
    joint = predict(weights, RIDGE)
    base = predict(rna, RIDGE)
    assert np.max(np.abs(joint - base)) > 0.01
    np.testing.assert_allclose(joint, predict(rna, RIDGE / fraction), atol=1e-4, rtol=0)
    aligned = predict(weights, RIDGE * fraction)
    np.testing.assert_allclose(aligned, base, atol=1e-4, rtol=0)
    i, j = np.triu_indices(len(base), 1)
    order = np.sign(base[i, 0] - base[j, 0])
    assert np.any(order * (joint[i, 0] - joint[j, 0]) < 0)
    np.testing.assert_array_equal(np.sign(aligned[i, 0] - aligned[j, 0]), order)


def test_breslow_tied_time_and_gradient():
    t = np.array([1, 1, 1, 2, 3])
    e = np.array([1.0, 0.0, 1.0, 1.0, 0.0])
    risk = np.log([2.0, 3.0, 4.0, 5.0, 6.0])
    loss = _cox_risk_sets(t, e)
    expected = (2 * np.log(20) + np.log(11) - np.log(2 * 4 * 5)) / 3
    assert np.isclose(loss(risk)[0], expected)
    assert check_grad(lambda x: loss(x)[0], lambda x: loss(x)[1], risk) < 2e-6
    np.testing.assert_allclose(loss(risk + 10000)[0], expected, atol=1e-9)


@pytest.mark.parametrize("objective", ["cox", "shared", "discrete"])
def test_numerics_and_individual_inference(objective):
    c = fixture()
    x = feature_blocks(*(c[k] for k in ["four", "rna", "mean", "std"]))
    x["mean"][:] = 0
    t = c["time"]
    model = fit_readout(x, t, c["event"], (t - 1) // 15, COMBINED, objective=objective)
    assert np.isfinite(model.predict(x)).all()
    np.testing.assert_allclose(
        model.predict(x)[:1], model.predict({k: v[:1] for k, v in x.items()}), atol=1e-10
    )
    if objective != "discrete":
        z = model.predict(x)
        np.testing.assert_allclose(np.diff(z, axis=1).std(0), 0.0, atol=1e-10)


def test_no_held_out_label_or_other_patient_leakage():
    c = fixture()
    _, prev = compare(c)
    c["event"][45:] = 1
    c["time"][45:] = c["time"][45:][::-1]
    for key in ("rna", "mean", "std", "four"):
        c[key][46:] *= -10
    _, now = compare(c)
    for key in prev.keys() - {"time", "event"}:
        assert prev[key][0] == pytest.approx(now[key][0], abs=1e-10)


def test_censored_all_rejected():
    with pytest.raises(ValueError):
        fit_readout({"x": np.ones((5, 2))}, np.arange(5), np.zeros(5), np.zeros(5), {"x": 1.0})


def test_cox_uses_larger_risk_for_earlier_events():
    t = np.arange(1, 81)
    blocks = {"x": t[:, None]}
    head = fit_readout(blocks, t, np.ones(len(t)), (t - 1) // 20, {"x": 1.0})
    assert (np.diff(head.predict(blocks), axis=0) < 0).all()


def test_fivefold_queue_protocol(tmp_path):
    import json
    from scripts.replay_survival_queue import jobs

    for fold in range(5):
        root = tmp_path / "uni" / "blca" / f"fold_{fold}"
        root.mkdir(parents=True)
        report = dict(
            fold=f"blca_fold{fold}",
            pathology_features="uni",
            results={"four": {}},
            ssl={"epochs": 20},
            probe_epochs=15,
            initialization_seed=3,
            patient_batch_size=8,
            patch_budget=4096,
            schedule_seed=3,
        )
        (root / "report.json").write_text(json.dumps(report))
    assert set(jobs(tmp_path, "uni", None)["blca"]) == set(range(5))
    report["probe_epochs"] = 5
    (root / "report.json").write_text(json.dumps(report))
    with pytest.raises(ValueError, match="protocol"):
        jobs(tmp_path, "uni", None)


@pytest.mark.parametrize("fusion", ["joint", "late_equal"])
def test_direct_fit_reload_padding_and_rejection(tmp_path, fusion):
    import torch
    import json
    from scripts.train_direct_cox import run, predict_saved

    m = tmp_path / "manifest.csv"
    r = tmp_path / "survival_reference.csv"
    rows = ["patient_id,split,wsi_pt,rna_npy,time,event"]
    ref = ["patient_id,split,time,event"]
    g = np.random.default_rng(44)
    for i in range(18):
        s = "train" if i < 12 else "val"
        z = g.normal(size=13).astype(np.float32)
        x = g.normal(size=(1 + i % 3, 8)).astype(np.float32)
        torch.save(torch.tensor(x), tmp_path / f"{i}.pt")
        np.save(tmp_path / f"{i}.npy", z)
        rows.append(f"id{i},{s},{i}.pt,{i}.npy,{i + 1},1")
        ref.append(f"id{i},{s},{i + 1},1")
    m.write_text("\n".join(rows))
    r.write_text("\n".join(ref))
    dest = tmp_path / "out"
    run(m, r, 10, dest, fusion=fusion)
    report = json.loads((dest / "report.json").read_text())
    assert report["val_patients"] == 6 and report["fusion"] == fusion
    logits = predict_saved(dest / "direct_cox.npz", z[None], x.mean(0)[None], x.std(0)[None])
    import csv

    with (dest / "direct_val_predictions.csv").open() as f:
        last = next(row for row in csv.DictReader(f) if row["patient_id"] == "id17")
    np.testing.assert_allclose(
        np.cumprod(1 / (1 + np.exp(logits[0]))),
        [float(last[f"survival_bin_{k}"]) for k in range(4)],
        atol=1e-6,
    )
    m.write_text("\n".join(rows).replace(",val,", ",test,"))
    with pytest.raises(ValueError, match="train and validation"):
        run(m, r, 10, tmp_path / "no")
