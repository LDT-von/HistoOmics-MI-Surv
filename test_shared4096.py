"""Synthetic CPU checks for the five-fold 5090 package. No real patient files."""
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import torch

if __name__ == "__main__":
    sys.path.insert(0, str(Path(sys.argv[1]).resolve()))

from scripts import shared4096 as s

ROOT = Path(__file__).resolve().parent
V1 = ROOT / "BLCA_5Fold_Shared4096_B16_E100_ValPeak5.pyz"
V1_SHA = "170aee38a9533ea7cb5dd4cfe412e45ad098d8c96771d6680bae7d90373edd12"


def test_bundle():
    assert s.NAME == V1.stem + "_synergy-transfer"
    assert s.ROOT == s.base.DEFAULT / s.NAME and s.ROOT.name != V1.stem
    assert s.base.digest(V1) == V1_SHA
    app = ROOT / (s.NAME + ".pyz")
    with ZipFile(V1) as old, ZipFile(app) as new:
        assert sorted(set(new.namelist()) - set(old.namelist())) == ["scripts/synergy_transfer.py"]
        assert new.testzip() is None and len(set(new.namelist())) == len(new.namelist())
        changed = {k for k in old.namelist() if old.read(k) != new.read(k)}
        assert changed == {"comparison_miib.py", "scripts/region_views.py", "scripts/shared4096.py"}
        for name in changed | {"scripts/synergy_transfer.py"}:
            assert new.read(name) == (ROOT/name).read_text(encoding="utf-8-sig").encode()
    if __name__ == "__main__":
        assert Path(sys.argv[1]).resolve() == app
        assert all(Path(module.__file__).is_relative_to(app) for module in (s, s.v.miib, s.transfer, s.n.r))


class Source:
    def __init__(self, count, width=16):
        self.feature_dim, self.n_patches = width, count
        self.paths = ["a", "b"]
        self.x = torch.randn(count, width)
        self._mapped = dict(zip(self.paths, self.x.chunk(2)))

    def assert_unchanged(self):
        pass


def test_tail_batches():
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
        terms = s.update(model, opt, s.partial(cache.batch, epoch=1), cache.fixed_order[-1])
        assert terms["mean_grad_norm"] > 0 and cache.draws == sizes[-1]
        assert terms["transfer_grad_wsi"] > 0 and terms["transfer_grad_rna"] > 0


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

    calls = []
    before = {k: p.detach().clone() for k, p in model.interaction.named_parameters()}
    path_type = model.path_type.detach().clone()
    rna_type = model.rna_type.detach().clone()
    with model.interaction.register_forward_hook(lambda m, args, out: calls.append((args, out))), \
            patch.object(s.v.RegionBatch, "next_view", capture), patch.object(torch, "randn_like", perturb):
        terms = s.update(model, opt, s.partial(cache.batch, epoch=1), torch.arange(16))
    assert terms["mean_grad_norm"] > 0 and len(views) == 2 and cache.draws == 16
    assert len(calls) == 3
    for name, p in model.interaction.named_parameters():
        assert p.grad is not None and 0 < p.grad.norm() < float("inf")
        assert not torch.equal(before[name], p)
    for p in (model.fusion.cls, model.synergy.cls, model.project[0].weight, model.path_type, model.rna_type):
        assert p.grad is not None and 0 < p.grad.norm() < float("inf")
    assert len(noise) == 34 and not torch.equal(noise[0], noise[17]) and not torch.equal(noise[16], noise[33])
    assert torch.equal(rna, original)
    for i, src in enumerate(sources):
        assert views[0][i] is views[1][i]
        assert torch.equal(views[0][i][0], src.x[s.indices(src.n_patches, i, 1)])
        fixed = src.x[s.indices(src.n_patches, i, None)].unsqueeze(0) + path_type
        assert torch.equal(calls[0][0][0][i], fixed)
        for view in range(2):
            expected = views[view][i] + .20 * noise[17*view+i] + path_type
            assert torch.equal(calls[view+1][0][0][i], expected)
    for j, ((path, packed), _) in enumerate(calls):
        clean = rna if not j else rna + .20 * noise[17*j-1]
        assert torch.equal(packed, torch.nn.functional.pad(clean, (0, 9)).view(16, 2, 16) + rna_type)
        assert not any(x.requires_grad for x in [*path, packed])
    torch.testing.assert_close(terms["geometry"], terms["original_geometry"] + .25*terms["offdiag"])
    assert cache.fixed(model) == cache.fixed(model)
    assert cache.draws == 16


def test_transfer_gradient_paths():
    device = torch.device("cpu")
    cache = s.SharedTraining([Source(10+i) for i in range(16)], torch.randn(16, 23), device)
    model, _ = s.initialize(dict(width=16, rna_dim=23, heads=8), device)
    records = []
    with model.interaction.register_forward_hook(lambda m, args, z: records.append(z)):
        total, terms = cache.batch(model, torch.arange(15, -1, -1), epoch=1)
    assert len(records) == 3
    for grad in torch.autograd.grad(total, records, retain_graph=True):
        assert 0 < grad.norm() < float("inf")
    # Independent kernel and U-centering calculation, including reversed patient order.
    c, a, b = [x.double() for x in records]

    def gram(x, y):
        return (-torch.cdist(x, y).square() / (2*x.shape[1])).exp()

    kc = gram(c, c)
    kz = gram(a, a) * gram(b, b)
    kt = s.n.o.u_center(kc + kz + kc*kz)
    refs = [bag.x[None] for bag in reversed(cache.primary)]
    kernels = s.transfer.source_kernels(refs, cache.rna.flip(0))
    hx, hy = [(kt*s.n.o.u_center(k)).sum()/(16*13) for k in kernels]
    error = (1.5 + .5*gram(a, b).diag() - gram(c, a).diag() - gram(c, b).diag()).mean()
    spread = 1 - (kc.sum() - kc.trace())/(16*15)
    extra = error - spread + 2*(hx + hy)
    for actual, expected in zip(("spread", "transfer_error", "hsic_wsi", "hsic_rna", "synergy_loss"),
                                (spread, error, hx, hy, extra), strict=True):
        torch.testing.assert_close(terms[actual], expected.detach(), rtol=1e-10, atol=1e-12)
    torch.testing.assert_close(total, terms["v1_loss"] + extra)
    params = dict(model.named_parameters())
    target = torch.autograd.grad(extra, tuple(params.values()), allow_unused=True, retain_graph=True)
    observed = torch.autograd.grad(total, tuple(params.values()))
    for name, isolated, actual in zip(params, target, observed, strict=True):
        if name.startswith("interaction."):
            assert isolated is not None and isolated.norm() > 0
            torch.testing.assert_close(actual, isolated)
        else:
            assert isolated is None


def test_joint_leakage_and_ragged_kernels():
    # Marginally each view is independent of x. The two augmented signs reveal x together.
    x, u, v = torch.cartesian_prod(*[torch.tensor([-1., 1.])]*3).repeat(16, 1).T
    c, a, b = [z[:, None].expand(-1, 16) for z in (v, u, u*x)]
    kx = (x[:, None] == x).double()
    _, stats = s.transfer.transfer_loss(c, a, b, (kx, kx))
    for z in (c, a, b):
        kernel = (-torch.cdist(z.double(), z.double()).square()/32).exp()
        assert abs(s.transfer.unbiased_hsic(kernel, kx)) < .01
    assert stats["hsic_wsi"] > .05

    # Cross a chunk boundary with two exhausted bags and preserve every row's position.
    bags = [torch.randn(1, n, 16) for n in (3, 15, 130, 257)]
    rna = torch.randn(4, 23)
    wsi, genes = s.transfer.source_kernels(bags, rna)
    n = torch.tensor([p.shape[1] for p in bags], dtype=torch.float64)
    rows = torch.nn.utils.rnn.pad_sequence([p[0] for p in bags], batch_first=True).flatten(1)

    def lifted(features, offset, lengths=None):
        z = torch.nn.functional.normalize(torch.cat((features.double(), offset[:, None]), dim=1))
        d = torch.cdist(z, z).square()
        if lengths is not None:
            d += (lengths.log()[:, None]-lengths.log()).square()
        return (-2*d).exp()

    means = torch.cat([p.mean(1) for p in bags])
    expected = (lifted(rows, (n*16).sqrt(), n) + lifted(means, torch.full_like(n, 4.)))/2
    torch.testing.assert_close(wsi, expected, rtol=1e-5, atol=1e-7)
    torch.testing.assert_close(genes, lifted(rna, torch.full_like(n, 23**.5)))


def synthetic_run(folder):
    torch.manual_seed(23)
    device = torch.device("cpu")
    tr = [Source(12 + i%3) for i in range(32)]
    x = torch.randn(32, 23)
    scaler = s.base.fit_rna_scaler(x, "clamp")
    rna = s.base.transform_rna(x, scaler)
    cache = s.SharedTraining(tr, rna, device)
    ssl = s.train(cache, folder, limit=100)
    assert ssl["steps"] == 200 and ssl["draws"] == 3200
    return cache, rna, scaler, ssl


def check_v1_trajectory(folder):
    # Use the local tag archive in its own isolated interpreter. No patient data,
    # no source import from the candidate and no training CLI entry point.
    assert s.base.digest(V1) == V1_SHA
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        subprocess.run([sys.executable, "-X", "utf8", "-I", "-B", str(Path(__file__).resolve()),
                        str(V1), "--fixture", temp], check=True, stdout=subprocess.DEVNULL)
        old = Path(temp)
        config = json.loads((old/"config.json").read_text())
        assert config.pop("name") == V1.stem
        assert config == {k: v for k, v in s.CONFIG.items() if k not in ("name", "synergy_transfer")}

        def history(path):
            return [json.loads(line) for line in (path/"history.jsonl").read_text().splitlines()]

        rows = history(folder)
        assert len(rows) == 100
        for ref, row in zip(history(old), rows, strict=True):
            for key in ("epoch", "steps", "lr", "fixed_train_loss", "ema", "stale", "miib",
                        "geometry", "original_geometry", "offdiag", "alignment", "synergy_alignment",
                        "diversity", "entropy", "synergy_entropy", "draws", "batch_sizes"):
                assert row[key] == ref[key], (row["epoch"], key)
            assert row["transfer_grad_wsi"] > 0 and row["transfer_grad_rna"] > 0
            assert row["loss"] == row["v1_loss"] + row["synergy_loss"]
        for i in range(5, 101, 5):
            name = f"snapshot_{i}.pt"
            baseline = torch.load(old/name, weights_only=True)["model_state"]
            new = torch.load(folder/name, weights_only=True)["model_state"]
            assert set(baseline) == {k for k in new if not k.startswith("interaction.")}
            assert all(torch.equal(new[k], v) for k, v in baseline.items()), i
        print(f"Matched v1 over 100 epochs and 20 snapshots ({len(baseline)} shared tensors each)")


def test_training_and_readout(tmp_path):
    device = torch.device("cpu")
    cache, rna, scaler, ssl = synthetic_run(tmp_path)
    if __name__ == "__main__":
        check_v1_trajectory(tmp_path)

    ref = {k: (np.arange(1, m+1, dtype=float), np.arange(m, dtype=float)%2)
           for k, m in (("train", 32), ("val", 12))}
    edges = s.base.dct_bin_edges(*ref["train"], 4)
    va = dict(rna=torch.randn(12, 23), ids=list(range(12)), bags=[Source(15) for _ in range(12)])
    row, last = s.score_snapshots(cache.primary, rna, va, scaler, ref, edges, tmp_path, device, 100)
    assert last["epoch"] == 100 and row["scores"]["c"] >= last["scores"]["c"]
    state = torch.load(tmp_path/"encoder_selected.pt", weights_only=True)
    assert state["epoch"] == row["epoch"]
    frozen = s.frozen_encoder(state, device)
    assert not frozen.training and not any(p.requires_grad for p in frozen.parameters())
    bags = [s.base.RealBag(src.x) for src in va["bags"]]
    valid = s.base.transform_rna(va["rna"], scaler)

    def encode():
        return s.v.miib.encode_probe_features(frozen, bags, valid, {"patch_chunk_size": 4096}, device)

    with patch.object(frozen.synergy, "forward", side_effect=AssertionError("Auxiliary S used in Four")):
        actual = encode()
    with torch.no_grad():
        clean = frozen.interaction([src.x[None] + frozen.path_type for src in va["bags"]],
                                   frozen.rna_input(valid))
    torch.testing.assert_close(actual[:, 48:], clean)
    with patch.object(frozen.interaction, "forward", return_value=torch.zeros(1, 16)):
        changed = encode()
    assert torch.equal(actual[:, :48], changed[:, :48]) and changed[:, 48:].count_nonzero() == 0
    with np.load(tmp_path/"four.npz", allow_pickle=False) as head:
        logits = s.n.r.logits(actual.double().numpy(), head)
        altered = s.n.r.logits(changed.double().numpy(), head)
    t, e = ref["val"]
    y = s.base.discretize_labels(t, edges)
    scores, risk = s.v.metrics(logits, t, e, y)
    assert scores == row["scores"] and not np.allclose(logits, altered)
    assert not np.allclose(risk, s.v.metrics(altered, t, e, y)[1])
    with (tmp_path/"validation.csv").open() as handle:
        np.testing.assert_allclose([float(r["risk"]) for r in csv.DictReader(handle)], risk)
    for bad, error in ((dict(state, experiment=V1.stem), ValueError),
                       (dict(state, model_state={k: v for k, v in state["model_state"].items()
                                                 if not k.startswith("interaction.")}), RuntimeError)):
        try:
            s.frozen_encoder(bad, device)
        except error:
            pass
        else:
            raise AssertionError("Wrong checkpoint accepted")
    assert len((tmp_path/"curve.csv").read_text().splitlines()) == 21
    points = [dict(epoch=i, scores=dict(c=.8 if i in (5, 35) else .7)) for i in range(5,101,5)]
    assert s.peak_row(points)["epoch"] == 5
    ssl["selected_epoch"] = row["epoch"]
    torch.save(scaler, tmp_path/"rna_scaler.pt")
    report = dict(key=dict(fold=0), files={k: s.base.digest(tmp_path/k) for k in s.FILES},
                  result=dict(fold=0, train=32, ssl=ssl, scores=row["scores"], final=last))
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


def cuda_fixture():
    """One generated mixed-length batch, production width and BF16, no file-backed data."""
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(23)
    sources = [Source(n, 1024) for n in [4120] + [64]*15]
    cache = s.SharedTraining(sources, torch.randn(16, 17025), device)
    model, opt = s.initialize(dict(width=1024, rna_dim=17025, heads=8), device)
    candidate = s.NAME != V1.stem
    update = s.update if candidate else s.n.update
    terms = update(model, opt, s.partial(cache.batch, epoch=1), torch.arange(16))
    assert cache.draws == 16 and all(torch.isfinite(v) for v in terms.values())
    shared = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        if not name.startswith("interaction."):
            shared.update(tensor.cpu().numpy().tobytes())
    model.eval().requires_grad_(False)
    features = s.v.miib.encode_probe_features(model, cache.primary, cache.rna,
                                             dict(patch_chunk_size=4096), device)
    assert features.shape == (16, 4096) and torch.isfinite(features).all()
    result = dict(state=shared.hexdigest(), first_three=hashlib.sha256(features[:, :3072].numpy().tobytes()).hexdigest(),
                  fourth=hashlib.sha256(features[:, 3072:].numpy().tobytes()).hexdigest(),
                  peak_mib=s.n.peak(device), gpu=torch.cuda.get_device_name(0))
    if candidate:
        assert sum(p.numel() for p in model.interaction.parameters()) == 2113536
        for name in ("transfer_grad_wsi", "transfer_grad_rna"):
            assert terms[name] > 0
            result[name] = terms[name].item()
    return result


def check_cuda():
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    results = []
    for archive in (V1, ROOT / (s.NAME + ".pyz")):
        output = subprocess.check_output([sys.executable, "-X", "utf8", "-I", "-B", str(Path(__file__).resolve()),
                                          str(archive), "--cuda-fixture"], text=True)
        results.append(json.loads(output))
    ref, new = results
    assert ref["state"] == new["state"] and ref["first_three"] == new["first_three"]
    assert ref["fourth"] != new["fourth"]
    print(json.dumps(dict(synthetic_cuda=True, v1=ref, candidate=new)))


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.manual_seed(13)
    assert ".pyz" in s.__file__
    if sys.argv[2:] == ["--cuda-fixture"]:
        print(json.dumps(cuda_fixture()))
        sys.exit(0)
    if sys.argv[2:3] == ["--fixture"]:
        assert s.NAME == V1.stem and Path(sys.argv[1]).resolve() == V1
        folder = Path(sys.argv[3])
        (folder/"config.json").write_text(json.dumps(s.CONFIG))
        synthetic_run(folder)
        sys.exit(0)
    test_bundle()
    if sys.argv[2:] == ["--cuda"]:
        check_cuda()
        sys.exit(0)
    test_tail_batches()
    test_sampling()
    test_pair_and_gradient()
    test_transfer_gradient_paths()
    test_joint_leakage_and_ragged_kernels()
    with tempfile.TemporaryDirectory() as td:
        test_training_and_readout(Path(td))
        test_fivefold_preflight(Path(td))
    print("Packaged transfer, v1 parity, frozen Four replay, CV, peak selection and summary OK")
