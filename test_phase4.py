"""CPU-generated ablation tests, runnable against the isolated .pyz. No real inputs."""

import csv
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
APP = ROOT / "BLCA_Fold13_Phase4_B16_E100_ValEvery1.pyz"
if __name__ == "__main__":
    sys.path.insert(0, str(APP))

from scripts import phase4 as runner, phase4_model as m, phase4_reports as reports  # noqa: E402

s = runner.s
KW = dict(width=16, rna_dim=23, heads=8)
CPU = torch.device("cpu")


class Source:
    def __init__(self, n, width=16):
        self.n_patches, self.feature_dim = n, width
        self.x = torch.randn(n, width)
        self.paths = ["a", "b"]
        self._mapped = dict(zip(self.paths, self.x.chunk(2)))

    def assert_unchanged(self):
        pass


def train_readout(folder, arm):
    """Run all 100 epochs and all real Four solves on generated bags and labels."""
    torch.manual_seed(23)
    folder.mkdir()
    sources = [Source(12 + i % 3) for i in range(32)]
    rna = torch.randn(32, 23)
    scaler = s.base.fit_rna_scaler(rna, "clamp")
    rna = s.base.transform_rna(rna, scaler)
    cache = m.Training(sources, rna, CPU, arm)
    ssl = runner.train(cache, folder)
    assert (
        ssl["steps"] == 200
        and ssl["draws"] == 3200
        and len(list(folder.glob("snapshot*"))) == 100
    )
    ref = {
        k: (np.arange(1, n + 1, dtype=float), np.arange(n, dtype=float) % 2)
        for k, n in (("train", 32), ("val", 12))
    }
    edges = s.base.dct_bin_edges(*ref["train"], 4)
    va = dict(
        rna=torch.randn(12, 23),
        ids=list(range(12)),
        bags=[Source(15) for _ in range(12)],
    )
    with patch.object(s.n.o, "fit_new", wraps=s.n.o.fit_new) as fit:
        result, hashes = runner.score_snapshots(
            arm, cache.primary, rna, va, scaler, ref, edges, folder, CPU
        )
        assert fit.call_count == (200 if arm == "E5" else 100)
    assert len(hashes) == 100
    for label, stats in result.items():
        dest = folder if label == arm else folder / "Baseline"
        assert len((dest / "curve.csv").read_text().splitlines()) == 101
        state = torch.load(dest / "encoder_selected.pt", weights_only=True)
        assert state["epoch"] == stats["last"]["epoch"]
        assert stats["last"]["epoch"] == 100 and stats["peak5"]["epoch"] % 5 == 0
        frozen = runner.frozen_encoder(state, CPU)
        assert not frozen.training and not any(
            p.requires_grad for p in frozen.parameters()
        )
        assert hasattr(frozen, "synergy") == (arm != "E10")
        bags = [s.base.RealBag(x.x) for x in va["bags"]]
        valid = s.base.transform_rna(va["rna"], scaler)
        inputs = [src.x[None] + frozen.path_type for src in va["bags"]]
        genes = frozen.rna_input(valid)
        encoded = s.v.miib.encode_probe_features(
            frozen, bags, valid, dict(patch_chunk_size=4096), CPU
        )
        if label == "Baseline":
            expected = frozen.path_readout(frozen.synergy, inputs, genes)
        else:
            expected = frozen.clean_synergy(inputs, genes)
        torch.testing.assert_close(encoded[:, 48:], expected)
        with np.load(dest / "four.npz", allow_pickle=False) as head:
            logits = s.n.r.logits(encoded.double().numpy(), head)
        t, e = ref["val"]
        scores, risk = s.v.metrics(logits, t, e, s.base.discretize_labels(t, edges))
        assert (
            scores["c"] == stats["last"]["c_index"]
            and scores["nll"] == stats["last"]["nll"]
        )
        with (dest / "validation.csv").open() as fp:
            np.testing.assert_allclose(
                [float(r["risk"]) for r in csv.DictReader(fp)], risk
            )
    print("100 epochs, fresh fits and frozen risk replay OK", arm, flush=True)
    return hashes


def check():
    assert runner.LIMIT == reports.LIMIT == 100 and len(runner.JOB_ORDER) == 14
    assert reports.decision(dict(complete=False)) is None
    records, history, hashes = {}, {}, {}
    for arm in m.ARMS:
        torch.manual_seed(23)
        cache = m.Training(
            [Source(12) for _ in range(32)], torch.randn(32, 23), CPU, arm
        )
        model, opt = m.initialize(arm, KW, CPU)
        old = [p.clone() for p in model.interaction.parameters()]
        terms = m.update(model, opt, s.partial(cache.batch, epoch=1), torch.arange(16))
        assert runner.valid_grad(arm, terms)
        assert all(
            torch.equal(a, b) for a, b in zip(old, model.interaction.parameters())
        ) == (arm == "E13")
        assert hasattr(model, "synergy") == (arm != "E10")
        hashes[arm] = runner.backbone_digest(model.state_dict())
        if arm == "E12":
            x, y = torch.randn(1, 3, 16), torch.randn(1, 2, 16)
            target = 4 * torch.nn.functional.normalize(
                model.interaction.wsi(x) + model.interaction.rna(y), dim=-1
            )
            torch.testing.assert_close(target, model.clean_synergy([x], y))
        for fold in (1, 3):
            history[arm, fold] = [
                {k: float(v) for k, v in terms.items()} | {"lr": 0.0003, "loss": 1.0}
            ] * 100
    assert hashes["E5"] == hashes["E12"] == hashes["E13"] != hashes["E14"]
    for label in reports.LABELS:
        for fold in (1, 3):
            records[label, fold] = [
                dict(
                    epoch=i,
                    c_index=0.99 if i == 1 else (0.8 if label == "E9" else 0.7),
                    nll=1.0,
                    factor=1.0,
                    alpha=2.0,
                )
                for i in range(1, 101)
            ]
    with tempfile.TemporaryDirectory() as td:
        reports.export(Path(td), records, history, runner.CONFIG, "synthetic")
        data = json.loads((Path(td) / "summary/summary.json").read_text())
        assert len(data["deltas"]) == 700 and all(
            r["left"] != r["right"] for r in data["deltas"]
        )
        assert data["phase5"]["candidate"] == "E9" and len(data["epochs"]) == 800
    print("All seven arms, gradients, phase 5 ranking OK")


if __name__ == "__main__":
    torch.set_num_threads(1)
    check()
    for arm in sys.argv[1:]:
        with tempfile.TemporaryDirectory() as td:
            train_readout(Path(td) / arm, arm)
