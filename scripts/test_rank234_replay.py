import json

import numpy as np
import pytest

from scripts import rank234 as r


def test_four_only_replay_and_validation_isolation(tmp_path, monkeypatch):
    rng = np.random.default_rng(13)
    n = 120
    x = rng.normal(size=(160, 256))
    t = rng.uniform(0, 4, len(x))
    e = rng.binomial(1, .4, len(x)).astype(float)
    y = t.astype(int)
    tr, va = np.arange(n), np.arange(n, len(t))
    edges = np.arange(5)
    ref = {"train": (t[tr], e[tr]), "val": (t[va], e[va])}
    old = {"scores": {"four": {"c": .54, "nll": .91}}}
    monkeypatch.setattr(r.m, "ROUND1", tmp_path)
    prior = tmp_path / "fold2"
    prior.mkdir()
    with r.v.threadpool_limits(1):
        check, params = r.m.fit(x, t, e, y, tr, va, (1, 4, 1, 1), 1)
        np.savez(prior / "four.npz", keys=r.v.sr.CLS, **params)
        report = dict(fold=2, scores=dict(four=check), baseline=old["scores"])
        r.m.base.publish(prior / "report.json", report)
        result = r.evaluate(x, ref, edges, tmp_path, 2, old)
        assert list(result["scores"]) == ["four"]
        assert result["changes"]["round1"]["c"] == pytest.approx(result["scores"]["four"]["c"]-check["c"])
        assert not list(tmp_path.glob("*single*"))
        grid = json.loads((tmp_path / "four_cv.json").read_text())
        assert len(grid) == 4 and grid[0] == result["selected"]
        with np.load(tmp_path / "four.npz", allow_pickle=False) as head:
            z = r.logits(x[va], head)
            score, _ = r.v.metrics(z, t[va], e[va], y[va])
            assert score == result["scores"]["four"]
            b = (x[va] - head["center"]) * head["scale"]
            terms = [a @ w for a, w in zip(np.split(b, 4, 1), np.split(head["coef"], 4))]
            np.testing.assert_allclose(sum(terms) + head["bias"], z, atol=1e-12)
        other = tmp_path / "other"
        other.mkdir()
        ref["val"] = (t[va][::-1].copy(), e[va])
        with pytest.raises(ValueError, match="replay mismatch"):
            r.evaluate(x, ref, edges, other, 2, old)
        assert (other / "four_cv.json").read_bytes() == (tmp_path / "four_cv.json").read_bytes()
        with np.load(tmp_path / "four.npz") as a, np.load(other / "four.npz") as b:
            for k in a.files:
                np.testing.assert_array_equal(a[k], b[k])
