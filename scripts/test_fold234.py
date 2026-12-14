import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scripts import fold234 as m


def test_replay():
    rng = np.random.default_rng(13)
    x = rng.normal(size=(160, 128))
    t = rng.uniform(0, 4, 160)
    e = rng.binomial(1, .5, 160).astype(float)
    ref = dict(train=(t[:120], e[:120]), val=(t[120:], e[120:]))
    edges = np.arange(5)
    with tempfile.TemporaryDirectory() as tmp, m.v.threadpool_limits(1), patch.object(m, "ROUND1", Path(tmp)):
        folder = Path(tmp)
        tr, va = np.arange(120), np.arange(120, 160)
        y = t.astype(int)
        baseline, _ = m.fit(x, t, e, y, tr, va, m.EQUAL, 1)
        old = dict(scores=dict(four=baseline))
        result = m.evaluate(x, ref, edges, folder, 2, old)
        m.base.publish(folder / "report.json", result)
        assert set(result["scores"]) == {"four"}
        assert sorted(p.name for p in folder.glob("*.npz")) == ["four.npz"]
        grid = json.loads((folder / "four_cv.json").read_text())
        assert len(grid) == 20
        for row in grid:
            splits = m.StratifiedKFold(4, shuffle=True, random_state=13).split(x[tr], e[tr])
            direct = [m.fit(x[tr], t[tr], e[tr], y[tr], a, b, row["weights"], row["factor"])[0]
                      for a, b in splits]
            c = np.average([s["c"] for s in direct], weights=[s["pairs"] for s in direct])
            nll = np.mean([s["nll"] for s in direct])
            np.testing.assert_allclose([row["c"], row["nll"]], [c, nll], rtol=0, atol=1e-6)
        prior = folder / "fold2"
        prior.mkdir()
        m.base.publish(prior / "report.json", dict(fold=2, **result))
        ref["val"] = (t[va][::-1], e[va])
        x[va] *= 2
        new = m.evaluate(x, ref, edges, folder, 2, old, verify=False)
        assert new["selected"] == result["selected"]
        assert new["round1"] == result["scores"]["four"]
        assert grid == json.loads((folder / "four_cv.json").read_text())


if __name__ == "__main__":
    test_replay()
