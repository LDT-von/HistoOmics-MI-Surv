"""CPU and invented inputs only. Never discover a real manifest or start a job."""
import io
import json
import signal
from types import SimpleNamespace
from unittest.mock import patch, Mock

import numpy as np
import pytest
import torch

from scripts import risk_paired234 as p, risk_paired_guard as g

m, q, v, r = p.m, p.q, p.v, p.r


def test_pair_credit():
    # One observed failure. Four comparators, including one censored at the event time.
    t, e = np.array([1., 1., 2., 3., 4.]), np.array([1, 0, 0, 0, 0])
    a, b = np.array([0., 1., -1., 0., -1.]), np.array([0., -1., 1., -1., 1e-10])
    assert p.credit(t, e, a, b, .625, .625) == dict(
        pairs=4, corrected=1, broken=1, half_gain=1, half_loss=1, unchanged=0, net=0.)
    with pytest.raises(ValueError, match="counts"):
        p.credit(t, e, a, b, .625, 1.)
    with pytest.raises(ValueError, match="Non-finite"):
        p.credit(t, e, a, b*np.nan, .625, 1.)


def test_reject_mismatched_reference():
    prior = dict(fold=2, ssl=dict(steps=3800), selected=dict(factor=1, alpha=2, inner=[0]*4))
    with patch.object(q.n, "reference", return_value=(prior, None, None)):
        assert p.reference(2)[0] is prior
        prior["selected"]["alpha"] = .5
        with pytest.raises(ValueError, match="frozen"):
            p.reference(2)
    with pytest.raises(ValueError, match="metric"):
        p.check_metric(dict(c=.6, nll=.7, pairs=6), dict(c=.6, nll=.8, pairs=6))


def test_input_scope():
    with pytest.raises(ValueError, match="Fixed task"):
        list(p.scoped_tasks(SimpleNamespace(cancers=["blca"], encoder="uni", folds=[1, 2, 3], inputs=None)))


@pytest.mark.parametrize("status,pids", [("GPU-1, RTX 5090, 1", ""), ("GPU-1, RTX 5090, 0", "8"),
                                         ("GPU-2, RTX 4090, 0", "")])
def test_busy_or_wrong_gpu(status, pids):
    with patch.object(g.sp, "check_output", side_effect=[status, pids]), pytest.raises(RuntimeError):
        g.idle()


def test_single_use(tmp_path):
    g.single_use(tmp_path)
    for label, mark in [(g.ROOT, ".started"), (g.ROOT, g.ROOT), ("risk234", "risk234.log")]:
        base = tmp_path / label / mark
        root = base / ("HistoOmics-"+label+".aBcdEF01")
        root.mkdir(parents=True)
        (root / mark).touch()
        with pytest.raises(RuntimeError, match="duplicate"):
            g.single_use(base)


def test_time_and_stop(monkeypatch):
    assert g.LIMIT == 1800 and g.HARD == g.dt.datetime.fromisoformat("2026-12-16T08:00:00+08:00").timestamp()
    monkeypatch.setenv("RISK_PAIRED_START", "1000")
    with patch.object(g.time, "time", return_value=1000.), patch.object(g.time, "monotonic", return_value=5.):
        s = g.Supervisor()
        assert s.remaining() == 1800-g.BUFFER
        with patch.object(g.time, "monotonic", return_value=1806.), patch.object(g, "idle") as gpu:
            assert s.run(io.StringIO()) == 124
            gpu.assert_not_called()
        with patch.object(g, "HARD", 1005.):
            assert s.run(io.StringIO()) == 124
        with patch.object(s, "remaining", side_effect=[2., -1.]), patch.object(g, "idle", return_value="GPU-X"), \
                patch.object(g.sp, "Popen") as start:
            assert s.step("fit", ["--run"], io.StringIO()) == 124
            start.assert_not_called()
        with patch.object(s, "step", side_effect=[0, 17]) as steps:
            assert s.run(io.StringIO()) == 17 and steps.call_count == 2
        s.stop(signal.SIGTERM, None)
        assert s.run(io.StringIO()) == 128+signal.SIGTERM


def test_child_cleanup(monkeypatch):
    monkeypatch.setenv("RISK_PAIRED_START", "1000")
    child = Mock(pid=77)
    child.poll.return_value = None
    child.wait.side_effect = [g.sp.TimeoutExpired("worker", 2), 0]
    with patch.object(g.time, "time", return_value=1000.), patch.object(g, "idle", return_value="GPU-X"), \
            patch.object(g.sp, "Popen", return_value=child) as proc, \
            patch.object(g.os, "killpg", create=True) as kill, patch.object(g.signal, "SIGKILL", 9, create=True):
        s = g.Supervisor()
        with patch.object(s, "remaining", side_effect=[30., 29., -1.]):
            assert s.step("fit", ["--run"], io.StringIO()) == 124
        assert proc.call_args.kwargs["start_new_session"]
        assert [call.args for call in kill.call_args_list] == [(77, signal.SIGTERM), (77, 9)]


class Bag:
    def __init__(self):
        self.x = torch.randn(7, 16)
        self.n_patches, self.feature_dim = self.x.shape

    def read_rows(self, ids):
        return self.x[ids].clone()

    def assert_unchanged(self):
        return True


def simulate(root, fold):
    rng = np.random.default_rng(13)
    bags = [Bag() for _ in range(380)]
    rna = torch.randn(380, 27)
    cohort = dict(train=dict(ids=list(range(304)), bags=bags[:304], rna=rna[:304]),
                  val=dict(ids=list(range(304, 380)), bags=bags[304:], rna=rna[304:]))
    t, e = rng.uniform(1., 120., 380), rng.binomial(1, .32, 380).astype(np.int64)
    ref = dict(train=(t[:304], e[:304]), val=(t[304:], e[304:]))
    edges = m.base.dct_bin_edges(*ref["train"], 4)
    report = dict(train_patients=304, validation_patients=76, validation_events=int(e[304:].sum()),
                  pathology_width=16, bin_edges=edges.tolist())
    device = torch.device("cpu")
    kw = dict(width=16, rna_dim=27, heads=8)
    model = m.base.FlexibleMIIB(**kw).eval().requires_grad_(False)
    norm = m.base.transform_rna(rna, m.base.fit_rna_scaler(rna[:304], "clamp"))
    folder = root / f"fold{fold}"
    folder.mkdir()
    ck = folder / "invented.pt"
    torch.save(dict(epoch=100, model_kwargs=kw, model_state=model.state_dict()), ck)
    x = v.miib.encode_probe_features(model, [m.base.RealBag(b.x) for b in bags], norm,
                                     dict(patch_chunk_size=256), device).numpy().astype(float)
    y = m.base.discretize_labels(t, edges)
    factor, alpha = p.CONFIG[fold]
    base = r.solve(r.design(x[:304]), *ref["train"], y[:304], factor, alpha)
    score = v.metrics(r.logits(x[304:], base), *ref["val"], y[304:])[0]
    inner = []
    for a, b in m.StratifiedKFold(4, shuffle=True, random_state=13).split(x[:304], e[:304]):
        old = r.solve(r.design(x[a]), t[a], e[a], y[a], factor, alpha)
        inner.append(v.metrics(r.logits(x[b], old), t[b], e[b], y[b])[0])
    prior = dict(fold=fold, ssl=dict(selected_epoch=100, steps=3800), references=dict(v2=score),
                 selected=dict(factor=factor, alpha=alpha, inner=inner), scores=dict(four=score))

    def read(manifest, mode, *, include_test):
        assert manifest == "invented" and mode == "single_view" and include_test is False
        return cohort

    with patch.object(q.n, "reference", return_value=(prior, base, ck)), \
            patch.object(m.base, "identity", return_value={"cohort_input": "mock"}), \
            patch.object(m.base, "load_stream_manifest", read), \
            patch.object(m.base, "stream_cohort_fingerprint", return_value="mock"), \
            patch.object(m.base, "read_reference", return_value=ref), patch.object(m.base, "close"), \
            patch.object(r, "choose", side_effect=AssertionError("No selection")), \
            patch.object(q, "solve", wraps=q.solve) as solve:
        row = p.replay(("blca", fold, "invented", None, report), folder, device, dict(scores=prior["scores"]))
        assert len(solve.call_args_list) == 5
        assert all(call.args[4:6] == (factor, alpha) for call in solve.call_args_list)
        assert [len(call.args[1]) for call in solve.call_args_list] == [228]*4 + [304]
    assert row["audit"]["batches"] == 38 and row["solver"]["max_grad"] <= 1e-7
    assert row["r100"] == score and row["transitions"]["pairs"] == score["pairs"]
    assert set(row["scores"]) == {"four"}
    result = dict(fold=fold, **row)
    m.base.publish(folder / "report.json", result)
    return result


def test_full_replay(tmp_path):
    torch.set_num_threads(2)
    torch.random.default_generator.manual_seed(13)
    with v.threadpool_limits(1):
        rows = [simulate(tmp_path, f) for f in (2, 3, 4)]
        macro = {k: float(np.mean([row["scores"]["four"][k] for row in rows])) for k in ("c", "nll")}
        m.base.publish(tmp_path / "summary.json",
                       dict(folds=rows, macro=dict(four=macro), gap=.68-macro["c"], seconds=1.))
        p.report(tmp_path)
    brief = json.loads((tmp_path / "paired_brief.json").read_text(encoding="utf8"))
    assert len(brief["folds"]) == 3 and brief["study"] == "risk_paired234"
    assert brief["macro_paired"]["c"]["valid"] == 2000
    for f in brief["folds"]:
        assert (f["factor"], f["alpha"]) == p.CONFIG[f["fold"]]
        assert f["max_sum_error"] < 1e-7 and 0 <= f["proxy"]["fraction"] <= 1
        assert abs(f["delta"]["c"]-f["transitions"]["net"]/f["transitions"]["pairs"]) < 1e-12
    for key in ("c", "nll"):
        assert abs(brief["macro_delta"][key] - (macro[key]-brief["r100"][key])) < 1e-12
