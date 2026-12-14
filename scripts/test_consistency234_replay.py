"""CPU-only synthetic checks. No production files or GPU needed."""
import numpy as np
import pytest
from scripts import consistency234 as c


def sample():
    rng = np.random.default_rng(13)
    n = 160
    x = rng.normal(size=(n+40, 64))
    alt = x[:n].copy()
    alt[:, :32] += rng.normal(size=(n, 32))
    t = rng.uniform(0., 4., n+40)
    e = rng.binomial(1, .48, n+40).astype(float)
    return x, alt, t, e


def test_reduces_disagreement():
    x, alt, t, e = sample()
    n = len(alt)
    x = x[:n]
    args = (t[:n], e[:n], t[:n].astype(int), .25, .5)
    with c.v.threadpool_limits(1):
        original = c.r.solve(c.r.design(x), *args)
        same = c.fit(x, x.copy(), *args)
        robust = c.fit(x, alt, *args)

    def drift(head):
        return np.square(c.r.logits(x, head)-c.r.logits(alt, head)).mean()

    np.testing.assert_allclose(c.r.logits(x, same), c.r.logits(x, original), atol=1e-5)
    assert drift(robust) < drift(original)
    with pytest.raises(ValueError, match="RNA CLS"):
        c.evidence(x, alt[::-1], *args[:3])


def test_training_and_fallback(tmp_path):
    x, alt, t, e = sample()
    n = len(alt)
    ref = dict(train=(t[:n], e[:n]), val=(t[n:], e[n:]))
    y = t.astype(int)
    old = dict(ssl={"selected_epoch": 100}, scores={"four": dict(c=.5, nll=.95)})
    with c.v.threadpool_limits(1):
        selected = c.r.choose(x[:n], t[:n], e[:n], y[:n])[0]
        head = c.r.solve(c.r.design(x[:n]), t[:n], e[:n], y[:n], selected["factor"], selected["alpha"])
        score = c.v.metrics(c.r.logits(x[n:], head), t[n:], e[n:], y[n:])[0]
        prior = dict(selected=selected, references={"v2": old["scores"]["four"]},
                     ssl=old["ssl"], scores=dict(four=score))
        row = c.evaluate(x, x[:n].copy(), ref, np.arange(5), tmp_path, 2, old, (prior, head))
        assert row["enabled"] is False and row["scores"]["four"] == score
        assert row["changes"]["round3"] == {"c": 0, "nll": 0}
        assert row["paired_vs_round3_ci95"] == [0., 0.]
        assert (tmp_path / "evidence.json").is_file()
        info = c.evidence(x[:n], alt, t[:n], e[:n], y[:n])
        assert len(info["rows"]) == 4


def test_enabled_uses_one_head_and_rejects_broken_history(tmp_path, monkeypatch):
    x, alt, t, e = sample()
    n = len(alt)
    edges = np.arange(5)
    y = t.astype(int)
    ref = {"train": (t[:n], e[:n]), "val": (t[n:], e[n:])}
    old = dict(ssl={"selected_epoch": 100}, scores={"four": dict(c=.5, nll=.95)})
    with c.v.threadpool_limits(1):
        chosen = c.r.choose(x[:n], t[:n], e[:n], y[:n])[0]
        head = c.r.solve(c.r.design(x[:n]), t[:n], e[:n], y[:n], chosen["factor"], chosen["alpha"])
        metrics = c.v.metrics(c.r.logits(x[n:], head), t[n:], e[n:], y[n:])[0]
        prior = dict(selected=chosen, references={"v2": old["scores"]["four"]},
                     ssl=old["ssl"], scores=dict(four=metrics))
        summary = dict(folds=[dict(fold=f, **prior) for f in c.m.FOLDS])
        c.m.base.publish(tmp_path / "summary.json", summary)
        folder = tmp_path / "fold2"
        folder.mkdir()
        c.m.base.publish(folder / "report.json", summary["folds"][0])
        np.savez(folder / "four.npz", **head)
        previous = c.reference(tmp_path, 2)
        monkeypatch.setattr(c, "enable", lambda rows: True)
        output = tmp_path / "out"
        output.mkdir()
        row = c.evaluate(x, alt, ref, edges, output, 2, old, previous)
        assert row["enabled"] is True
        assert list(row["scores"]) == ["four"]
        with np.load(output / "four.npz") as saved:
            score = c.v.metrics(c.r.logits(x[n:], saved), t[n:], e[n:], y[n:])[0]
            assert score == row["scores"]["four"]
        (folder / "report.json").write_text('{"fold": 2}')
        with pytest.raises(ValueError, match="summary"):
            c.reference(tmp_path, 2)
