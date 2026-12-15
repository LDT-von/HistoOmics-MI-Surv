"""Synthetic fold with real optimization, frozen reference replay and no external inputs."""
import json

import numpy as np
import torch

from scripts import noon234 as n
import test_server_pairing as synthetic

one_cpu_thread = synthetic.one_cpu_thread
cohort_files = synthetic.cohort_files


def test_noon_replay(cohort_files, tmp_path, monkeypatch):
    v, m = n.v, n.m
    manifest, reference, report = cohort_files
    task = ("blca", 2, manifest, reference, report)
    monkeypatch.setattr(v, "OUT", tmp_path / "base")
    folder = v.OUT / "fold2"
    folder.mkdir(parents=True)
    torch.manual_seed(13)
    kwargs = dict(width=16, rna_dim=23, heads=8)
    model = m.base.FlexibleMIIB(**kwargs)
    state = dict(model_kwargs=kwargs, model_state=model.state_dict(), epoch=100)
    torch.save(state, folder / "encoder_best.pt")
    old = dict(ssl=dict(selected_epoch=100, stop="max_epochs"), scores={"four":dict(c=.57, nll=.85)})
    device = torch.device("cpu")

    def fit(features, ref, edges, folder, fold, old):
        best, head = n.o.fit_new(features, ref["train"], edges, folder)
        t,e = ref["val"]
        z = n.r.logits(features[-len(t):].astype(float), head)
        score = v.metrics(z, t, e, m.base.discretize_labels(t, edges))[0]
        return dict(scores={"four": score}, references=dict(v2=old["scores"]["four"]), selected=best)

    monkeypatch.setattr(m, "evaluate", fit)
    base = m.replay(task, folder, device, old)
    def reference(_):
        with np.load(folder / "four.npz") as params:
            return base, dict(params), folder / "encoder_best.pt"
    monkeypatch.setattr(n, "reference", reference)
    monkeypatch.setattr(n, "LIMIT", 20)
    dest = tmp_path / "fold2"
    dest.mkdir()
    row = n.replay(task, dest, device, old)
    assert row["ssl"]["epochs"] == 20 and row["ssl"]["steps"] == 20
    assert row["references"]["r100"] == base["scores"]["four"]
    history = [json.loads(line) for line in (dest / "history.jsonl").read_text().splitlines()]
    assert len(history) == 20 and history[-1]["patients"] == 16
    assert all(h["start"] <= h["updates_end"] <= h["end"] for h in history)
    assert all(np.isclose(h["geometry"], h["original_geometry"]+.25*h["offdiag"]) for h in history)
    assert list(row["scores"]) == ["four"] and len(np.load(dest / "paired_delta.npy")) == 2000
    assert 0 <= row["scores"]["four"]["c"] <= 1
    m.base.publish(dest / "report.json", row)


def test_benchmark_is_disposable():
    primary, alternate = [[n.m.base.RealBag(torch.randn(12,16)) for _ in range(32)] for _ in range(2)]
    rna = torch.randn(32,23)
    device = torch.device("cpu")
    cache = n.Resident(primary, alternate, rna, device)
    kwargs = dict(width=16, rna_dim=23, heads=8)
    before, _ = n.initialize(kwargs, device)
    order = torch.get_rng_state()
    with torch.random.fork_rng(devices=[]):
        perf = n.benchmark(cache, kwargs, primary, alternate, rna, device)
    assert torch.equal(torch.get_rng_state(), order)
    after, _ = n.initialize(kwargs, device)
    for k, t in before.state_dict().items():
        assert torch.equal(t, after.state_dict()[k])
    assert [p["steps"] for p in perf.values()] == [4,4,2]
    assert all(p["patients"] == 32 and p["patients_per_second"] > 0 for p in perf.values())


def test_telemetry_transient_and_empty(tmp_path):
    from scripts import noon234_report as measure
    samples = [dict(time=a, gpu_pct=b, memory_mib=c, power_w=d) for a,b,c,d in
               [(1, 91, 5000, 240), (2, 51, 6000, ""), (3, 0, 15, 18)]]
    output = measure.utilization(samples, [(1, 3)])
    assert output["gpu_pct"]["mean"] == 71 and output["power_w"]["valid"] == 1
    assert measure.utilization(samples, [(7, 9)]) == {"samples": 0}
    rows = []
    for f in (2,3,4):
        folder = tmp_path / f"fold{f}"
        folder.mkdir()
        prior = dict(c=.65, nll=.84)
        row = dict(fold=f, seconds=5, ssl=dict(epochs=1, steps=19, cache_mib=624, peak_allocated_mib=3400),
                   references=dict(r100=prior), scores=dict(four=prior), changes=dict(r100=dict(c=0.,nll=0.)),
                   paired_vs_r100_ci95=[0.,0.], gap=.03)
        rows.append(row)
        epoch = dict(epoch=1, steps=19, batch=16, start=1, updates_end=3, end=4, seconds=3.,
                     train_seconds=2., monitor_seconds=.8, patients=304)
        (folder / "history.jsonl").write_text(json.dumps(epoch)+"\n")
        (folder / "timing.jsonl").write_text(json.dumps(dict(phase="ssl_total",seconds=3.))+"\n")
        n.m.base.publish(folder/"report.json", row)
    n.m.base.publish(tmp_path/"summary.json",dict(folds=rows,macro=dict(four=prior),seconds=15.))
    n.m.base.publish(tmp_path/"fold2"/"benchmark.json",
                     dict(original8=dict(patients_per_second=50),cached16=dict(patients_per_second=80)))
    result = measure.summarize(tmp_path,samples)
    assert result["speed_ratio_vs_original8"]["cached16"] == 1.6
    assert result["folds"][0]["train_patients_per_s"] == 152.
    assert result["folds"][1]["monitoring_and_save_gpu"]["gpu_pct"]["mean"] == 0.
