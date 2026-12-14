"""Small paired CPU smoke test, with a synthetic V2 checkpoint and cached third-round head."""
import json
from pathlib import Path

from scripts import offdiag234 as o
import numpy as np
import torch
import test_server_pairing as synthetic

one_cpu_thread = synthetic.one_cpu_thread
cohort_files = synthetic.cohort_files


def test_original_ssl_terms_and_random_stream():
    v = o.v
    torch.manual_seed(13)
    model = o.m.base.FlexibleMIIB(width=16, rna_dim=23, heads=8)
    first, second = [[o.m.base.RealBag(torch.randn(12, 16)) for _ in range(8)] for _ in range(2)]
    data = (first, second, torch.randn(8, 23), torch.device("cpu"), torch.arange(8))
    state = {k: z.clone() for k, z in model.state_dict().items()}
    before = torch.get_rng_state()
    base, terms = v.ssl_batch(model, *data)
    after = torch.get_rng_state()
    model.load_state_dict(state)
    torch.set_rng_state(before)
    candidate, new = o.ssl_batch(model, *data)
    assert torch.equal(after, torch.get_rng_state())
    for k, z in terms.items():
        torch.testing.assert_close(new["original_geometry" if k == "geometry" else k], z)
    torch.testing.assert_close(candidate, base + o.WEIGHT * new["offdiag"])
    candidate.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_replay(cohort_files, tmp_path, monkeypatch):
    v, m = o.v, o.m
    device = torch.device("cpu")
    manifest, reference, report = cohort_files
    task = ("blca", 2, manifest, reference, report)
    monkeypatch.setattr(v, "OUT", tmp_path / "v2")
    (v.OUT / "fold2").mkdir(parents=True)
    torch.manual_seed(13)
    kwargs = dict(width=16, rna_dim=23, heads=8)
    model = m.base.FlexibleMIIB(**kwargs)
    torch.save(dict(model_kwargs=kwargs, model_state=model.state_dict(), epoch=100),
               v.OUT / "fold2" / "encoder_best.pt")
    old = dict(ssl=dict(selected_epoch=100, stop="max_epochs"), scores={"four":dict(c=.57,nll=.85)})
    prior = tmp_path / "rank234"
    folder = prior / "fold2"
    folder.mkdir(parents=True)
    monkeypatch.setenv("RANK234_DIR", str(prior))

    def make_report(features, ref, edges, folder, fold, old):
        best, head = o.fit_new(features, ref["train"], edges, folder)
        t, e = ref["val"]
        z = o.r.logits(features[-len(t):].astype(float), head)
        metrics = v.metrics(z, t, e, m.base.discretize_labels(t, edges))[0]
        return dict(scores={"four": metrics}, references=dict(v2=old["scores"]["four"]), selected=best)

    monkeypatch.setattr(m, "evaluate", make_report)
    rank = m.replay(task, folder, device, old)
    m.base.publish(folder / "report.json", dict(fold=2, **rank))
    m.base.publish(prior / "summary.json", dict(folds=[dict(fold=f, **rank) for f in m.FOLDS]))
    full = v.run_fold
    monkeypatch.setattr(v, "run_fold", lambda *args: full(*args, limit=20))
    dest = tmp_path / "offdiag234"
    dest.mkdir()
    row = o.replay(task, dest, device, old)
    assert row["ssl"]["epochs"] == 20 and row["ssl"]["steps"] == 40
    assert row["references"]["round3"] == rank["scores"]["four"]
    history = [json.loads(line) for line in (dest / "history.jsonl").read_text().splitlines()]
    assert len(history) == 20
    assert all(np.isclose(s["geometry"], s["original_geometry"]+.25*s["offdiag"]) for s in history)
    assert list(row["scores"]) == ["four"] and len(np.load(dest / "paired_delta.npy")) == 2000
    assert 0 <= row["scores"]["four"]["c"] <= 1
    m.base.publish(dest / "report.json", row)
