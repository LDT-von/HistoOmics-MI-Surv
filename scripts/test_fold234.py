import tempfile
from pathlib import Path
import numpy as np
from scripts import fold234 as m


def test_replay():
    rng = np.random.default_rng(13)
    x = rng.normal(size=(160, 32))
    t = rng.uniform(0, 4, 160)
    e = rng.binomial(1, .5, 160).astype(float)
    ref = dict(train=(t[:120], e[:120]), val=(t[120:], e[120:]))
    edges = np.arange(5)
    with tempfile.TemporaryDirectory() as tmp, m.v.threadpool_limits(1):
        folder = Path(tmp)
        old = m.v.compare(x, ref, edges, folder, 2)
        result = m.evaluate(x, ref, edges, folder, 2, old)
        m.base.publish(folder / "report.json", result)
        assert set(result["scores"]) == set(m.v.HEADS)
        assert len(m.json.loads((folder / "four_cv.json").read_text())) == 20


if __name__ == "__main__":
    test_replay()
