"""Synthetic CPU checks for the five-fold 5090 package. No real patient files."""
import csv
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import numpy as np
import torch

if __name__ == "__main__":
    sys.path.insert(0, str(Path(sys.argv[1]).resolve()))

from scripts import shared4096 as s


class Source:
    def __init__(self, count):
        self.feature_dim, self.n_patches = 16, count
        self.paths = ["a", "b"]
        self.x = torch.randn(count, 16)
        self._mapped = dict(zip(self.paths, self.x.chunk(2)))

    def assert_unchanged(self):
        pass


def test_tail_batches():
    for count in range(288, 836):
        sizes = s.batch_sizes(count)
        assert sum(sizes) == count and set(sizes) <= {15,16,17}
    for count in (303, 304, 305):
        sizes = s.batch_sizes(count)
        assert sizes == (16,)*18 + (count - 288,)
        for _ in range(3):
            order = torch.randperm(count)
            assert torch.equal(torch.cat(order.split(sizes)).sort().values, torch.arange(count))
        device = torch.device("cpu")
        cache = s.SharedTraining([Source(8) for _ in range(count)], torch.randn(count, 23), device)
        assert tuple(map(len, cache.fixed_order)) == sizes
        model, opt = s.initialize(dict(width=16, rna_dim=23, heads=8), device)
        terms = s.n.update(model, opt, s.partial(cache.batch, epoch=1), cache.fixed_order[-1])
        assert terms["mean_grad_norm"] > 0 and cache.draws == sizes[-1]


def test_sampling():
    src = Source(16937)
    ids = s.indices(src.n_patches, 7, 1)
    assert len(ids) == 4096 and (np.diff(ids) > 0).all()
    assert np.array_equal(ids, s.indices(src.n_patches, 7, 1))
    assert not np.array_equal(ids, s.indices(src.n_patches, 7, 2))
    assert np.array_equal(s.indices(87, 7, 1), np.arange(87))
    assert np.array_equal(s.indices(16937, 7, None), np.arange(4096)*16937//4096)
    torch.testing.assert_close(s.read_rows(src, ids, "cpu"), src.x[ids])


def test_pair_and_gradient():
    device = torch.device("cpu")
    sources = [Source(5000)] + [Source(14+i%2) for i in range(15)]
    rna = torch.randn(16, 23)
    original = rna.clone()
    cache = s.SharedTraining(sources, rna, device)
    model, opt = s.initialize(dict(width=16, rna_dim=23, heads=8), device)
    views, noise = [], []
    next_view = s.v.RegionBatch.next_view
    randn = torch.randn_like

    def capture(path):
        rows = next_view(path)
        views.append(list(rows))
        return rows

    def perturb(x):
        result = randn(x)
        noise.append(result)
        return result

    with patch.object(s.v.RegionBatch, "next_view", capture), patch.object(torch, "randn_like", perturb):
        terms = s.n.update(model, opt, s.partial(cache.batch, epoch=1), torch.arange(16))
    assert terms["mean_grad_norm"] > 0 and len(views) == 2 and cache.draws == 16
    assert len(noise) == 34 and not torch.equal(noise[0], noise[17]) and not torch.equal(noise[16], noise[33])
    assert torch.equal(rna, original)
    for i, src in enumerate(sources):
        assert views[0][i] is views[1][i]
        assert torch.equal(views[0][i][0], src.x[s.indices(src.n_patches, i, 1)])
    torch.testing.assert_close(terms["geometry"], terms["original_geometry"] + .25*terms["offdiag"])
    assert cache.fixed(model) == cache.fixed(model)
    assert cache.draws == 16


def test_training_and_readout(tmp_path):
    device = torch.device("cpu")
    tr = [Source(12 + i%3) for i in range(32)]
    x = torch.randn(32, 23)
    scaler = s.base.fit_rna_scaler(x, "clamp")
    rna = s.base.transform_rna(x, scaler)
    cache = s.SharedTraining(tr, rna, device)
    ssl = s.train(cache, tmp_path, limit=100)
    assert ssl["steps"] == 200 and ssl["draws"] == 3200

    ref = {k: (np.arange(1, m+1, dtype=float), np.arange(m, dtype=float)%2)
           for k, m in (("train", 32), ("val", 12))}
    edges = s.base.dct_bin_edges(*ref["train"], 4)
    va = dict(rna=torch.randn(12, 23), ids=list(range(12)), bags=[Source(15) for _ in range(12)])
    row, last = s.score_snapshots(cache.primary, rna, va, scaler, ref, edges, tmp_path, device, 100)
    assert last["epoch"] == 100 and row["scores"]["c"] >= last["scores"]["c"]
    assert torch.load(tmp_path/"encoder_selected.pt", weights_only=True)["epoch"] == row["epoch"]
    assert len((tmp_path/"curve.csv").read_text().splitlines()) == 21
    points = [dict(epoch=i, scores=dict(c=.8 if i in (5, 35) else .7)) for i in range(5,101,5)]
    assert s.peak_row(points)["epoch"] == 5
    ssl["selected_epoch"] = row["epoch"]
    torch.save(scaler, tmp_path/"rna_scaler.pt")
    report = dict(key=dict(cancer="blca", fold=0), files={k: s.base.digest(tmp_path/k) for k in s.FILES},
                  result=dict(cancer="blca", fold=0, train=32, ssl=ssl, scores=row["scores"], final=last))
    s.base.publish(tmp_path/"report.json", report)
    assert s.check_report(tmp_path, report["key"])["scores"] == row["scores"]
    assert 0 <= row["scores"]["c"] <= 1
    with (tmp_path/"validation.csv").open() as handle:
        assert len(list(csv.DictReader(handle))) == 12
    result = s.summary([dict(fold=i, seconds=1, scores=dict(c=i/10, nll=1.), final=last) for i in range(5)])
    assert np.isclose(result["exploratory_val_peak_macro"]["c"]["mean"], .2)


def test_fivefold_preflight(tmp_path):
    rows = []
    splits = [0]*77 + [1]*75 + [2]*76 + [3]*76 + [4]*76
    for fold in range(5):
        path = tmp_path/f"fold{fold}"
        path.mkdir()
        patients = [(f"TCGA-AA-{i:04d}", "val" if splits[i] == fold else "train", i+1, i%2)
                    for i in range(len(splits))]
        names = ["patient_id", "split", "time", "event"]
        for filename in ("manifest.csv", "survival_reference.csv"):
            with (path/filename).open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(names)
                writer.writerows(patients)
        t, e = zip(*[(t, e) for _, split, t, e in patients if split == "train"])
        edges = s.base.dct_bin_edges(t, e, 4)
        report = dict(fold=f"blca_fold{fold}", pathology_features="uni", pathology_width=1024,
                      endpoint="DSS", rna_scaling="clamp", results=dict(four={}), ssl=dict(epochs=20),
                      probe_epochs=15, initialization_seed=3, patch_budget=4096, schedule_seed=3,
                      patient_batch_size=8, train_patients=len(t), validation_patients=splits.count(fold),
                      validation_events=sum(i%2 for i in range(380) if splits[i]==fold),
                      bin_edges=[None, *edges[1:-1], None],
                      input_sha256={f: s.base.digest(path/(f+".csv")) for f in ("manifest", "survival_reference")})
        (path/"report.json").write_text(json.dumps(report))
        rows.append(report)
    import shutil
    for cancer in s.CANCERS[1:]:
        for fold in range(5):
            path = tmp_path/f"{cancer}{fold}"
            shutil.copytree(tmp_path/f"fold{fold}", path)
            report = dict(rows[fold], fold=f"{cancer}_fold{fold}")
            (path/"report.json").write_text(json.dumps(report))
    with patch.object(s.base, "QUEUE", tmp_path), patch.object(s.base, "DEFAULT", tmp_path), \
            patch.object(s, "ROOT", tmp_path/"out"), patch.object(sys, "argv", [str(tmp_path/"x.pyz"), "--preflight"]):
        (tmp_path/"x.pyz").write_bytes(b"fixture")
        s.main()
        assert not s.ROOT.exists()
        rows[0]["bin_edges"][1] += 1
        (tmp_path/"fold0"/"report.json").write_text(json.dumps(rows[0]))
        try:
            s.main()
        except ValueError as err:
            assert "bin edges" in str(err)
        else:
            raise AssertionError("Mismatched archived training bins were accepted")


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(13)
    assert ".pyz" in s.__file__
    test_tail_batches()
    test_sampling()
    test_pair_and_gradient()
    with tempfile.TemporaryDirectory() as td:
        test_training_and_readout(Path(td))
        test_fivefold_preflight(Path(td))
    print("Packaged shared sampling, gradients, monitor, Four CV and summary OK")
