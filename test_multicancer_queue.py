"""Exercise all 50 queue slots with synthetic outputs and no GPU."""
import csv
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
from scripts import shared4096 as s


def fake_fold(task, dest, key, device):
    dest.mkdir(parents=True)
    assert task[:2] == (key["cancer"], key["fold"])


def fake_report(dest, key):
    assert dest == s.ROOT/key["cancer"]/f"fold{key['fold']}"
    return dict(fold=key["fold"], seconds=1, rna_dim=23,
                scores=dict(c=.7, nll=.8), final=dict(scores=dict(c=.6, nll=.9)))


tasks = [(c, i, None, None, {}) for c in s.CANCERS for i in range(5)]
with tempfile.TemporaryDirectory() as td, patch.object(s, "ROOT", Path(td)), \
        patch.object(s.base, "identity", return_value={}), \
        patch.object(s, "check_report", side_effect=fake_report), \
        patch.object(s, "run_pending", side_effect=fake_fold) as run:
    assert not s.queue(tasks, "test", None)
    assert not run.called
    assert s.queue(tasks, "test", "fake")
    assert run.call_count == 50
    assert s.queue(tasks, "test", "fake")
    assert run.call_count == 50
    with (s.ROOT/"summary.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert [r["cancer"] for r in rows] == s.CANCERS
    assert all(abs(float(r["val_peak_c_mean"])-.7)<1e-8 for r in rows)
print("50 slots, resume and summary OK")
