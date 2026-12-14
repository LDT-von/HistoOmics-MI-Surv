from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scripts.trajectory234 import train, v, torch


def test_sparse():
    class Tiny(torch.nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1))

    def batch(model, *args):
        loss = model.weight.square().sum()
        return loss, dict(miib=loss.detach(), geometry=loss.detach()*0)

    def encode(model, bags, rna, *args):
        return rna * model.weight.detach()

    rng = np.random.default_rng(13)
    n = 80
    bags = [SimpleNamespace(feature_dim=4)] * n
    rna = torch.tensor(rng.normal(size=(n, 16)))
    t = rng.uniform(0, 4, n)
    target = t, rng.binomial(1, .5, n).astype(float), t.astype(int)
    with tempfile.TemporaryDirectory() as tmp, patch.object(v.base, "FlexibleMIIB", Tiny), patch.object(
        v, "ssl_batch", batch
    ), patch.object(v.miib, "encode_probe_features", encode), v.threadpool_limits(1):
        folder = Path(tmp)
        model, info = train(bags, bags, rna, torch.device("cpu"), folder, 40, 2, target)
        assert info["selected_epoch"] in (20, 40)
        assert len(list(folder.glob("epoch*.pt"))) == 2
        assert not model.training and not model.weight.requires_grad


if __name__ == "__main__":
    test_sparse()
import test_server_pairing as synthetic
from scripts import trajectory234 as s

one_cpu_thread = synthetic.one_cpu_thread
cohort_files = synthetic.cohort_files


def test_full_trajectory(cohort_files, tmp_path, monkeypatch):
    manifest, reference, report = cohort_files
    monkeypatch.setattr(s.m, "ROUND1", tmp_path / "old")
    previous = {"scores": {"four": {"c": .5, "nll": .9}}}
    row = s.replay(("blca", 2, manifest, reference, report), tmp_path, torch.device("cpu"), previous)
    assert list(row["scores"]) == ["four"]
    assert row["ssl"]["epochs"] == 120
    assert row["ssl"]["selected_epoch"] in range(20, 121, 20)
    assert len(list(tmp_path.glob("epoch*.pt"))) == 6
    assert not list(tmp_path.glob("*single*"))
    assert row["train"] == 16 and row["val"] == 6
