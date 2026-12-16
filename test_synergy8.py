"""CPU-generated ablation tests, runnable against the isolated .pyz. No real inputs."""
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
APP = ROOT/"BLCA_Fold13_SynergyAblation8_B16_E50_ValEvery1.pyz"
if __name__ == "__main__":
    sys.path.insert(0, str(APP))

from scripts import synergy8 as runner, synergy8_model as m, synergy8_reports as reports  # noqa: E402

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


def test_package():
    assert runner.NAME == APP.stem and runner.ROOT != s.ROOT
    assert runner.JOB_ORDER == tuple((f"E{i}", fold) for i in (4, 2, 1, 3, 5, 6, 7, 8) for fold in (1, 3))
    assert runner.CONFIG["test_evaluated"] is False and runner.CONFIG["max_epochs"] == 50
    assert runner.CONFIG["score_interval"] == 1 and runner.CONFIG["folds"] == [1, 3]
    if __name__ == "__main__":
        assert all(Path(mod.__file__).is_relative_to(APP) for mod in (s, runner, m, reports, s.n.r))
    old = ROOT/"BLCA_5Fold_Shared4096_B16_E100_ValPeak5_synergy-transfer.pyz"
    with ZipFile(old) as parent, ZipFile(APP) as new:
        assert new.testzip() is None and len(new.namelist()) == 68
        assert all(parent.read(k) == new.read(k) for k in parent.namelist() if k != "__main__.py")
        for k in ("scripts/synergy8.py", "scripts/synergy8_model.py", "scripts/synergy8_reports.py"):
            assert new.read(k) == (ROOT/k).read_text(encoding="utf8").encode()


def test_exact_initialization():
    for width in (16, 64, 1024):
        kw = dict(width=width, rna_dim=width*2+11, heads=8)
        a, _ = m.initialize("E1", kw, CPU)
        rng = torch.random.get_rng_state()
        pool = s.v.miib.FullQueryPool
        with patch.object(s.v.miib, "FullQueryPool", wraps=pool) as constructor:
            b, _ = m.initialize("E2", kw, CPU)
            assert constructor.call_count == 1  # Fusion only
        assert not hasattr(b, "synergy") and torch.equal(rng, torch.random.get_rng_state())
        assert set(b.state_dict()) == {k for k in a.state_dict() if not k.startswith("synergy.")}
        assert all(torch.equal(t, a.state_dict()[k]) for k, t in b.state_dict().items())
        del a, b


def test_terms_and_updates():
    torch.manual_seed(23)
    sources, rna = [Source(4120)] + [Source(8+i) for i in range(15)], torch.randn(16, 23)
    all_states, all_noise = {}, {}
    ix = torch.arange(16)
    for arm in (*m.ARMS, "parent"):
        if arm == "parent":
            cache = s.SharedTraining(sources, rna, CPU)
            model, opt = s.initialize(KW, CPU)
        else:
            cache = m.Training(sources, rna, CPU, arm)
            model, opt = m.initialize(arm, KW, CPU)
        calls = []
        initial = {k: v.clone() for k, v in model.interaction.state_dict().items()}
        with model.interaction.register_forward_hook(lambda mod, inputs, out: calls.append((inputs, out))):
            terms = s.update(model, opt, s.partial(cache.batch, epoch=1), ix)
        assert cache.draws == 16 and len(calls) == 3
        all_noise[arm] = torch.random.get_rng_state()
        for (bags, genes), _ in calls:
            assert not any(z.requires_grad for z in [*bags, genes])
        assert not torch.equal(calls[1][0][0][0], calls[2][0][0][0])
        assert not torch.equal(calls[1][0][1], calls[2][0][1])
        assert (terms["original_geometry"] != 0) == (arm not in ("E1", "E2"))
        assert (terms["offdiag"] != 0) == (arm not in ("E1", "E2", "E3"))
        assert all((k in terms) == (arm != "E2") for k in m.OLD_TERMS)
        expected = -terms["alignment"] - .01*terms["entropy"]
        if arm != "E2":
            expected = expected + terms["diversity"] - terms["synergy_alignment"] - .01*terms["synergy_entropy"]
            assert model.synergy.cls.grad.norm() > 0
        torch.testing.assert_close(terms["miib"], expected)
        torch.testing.assert_close(terms["geometry"], terms["original_geometry"] + .25*terms["offdiag"])
        assert model.fusion.cls.grad.norm() > 0 and model.project[0].weight.grad.norm() > 0
        assert model.project[1].num_batches_tracked == (6 if arm == "E2" else 8)
        for k, p in model.interaction.named_parameters():
            assert 0 < p.grad.norm() < torch.inf and not torch.equal(initial[k], p)
        assert cache.fixed(model) == cache.fixed(model) and cache.draws == 16
        all_states[arm] = model.state_dict()
        if arm == "E5":
            assert terms["hsic_wsi"] == terms["hsic_rna"] == 0
    assert all(torch.equal(r, all_noise["parent"]) for r in all_noise.values())
    for k, p in all_states["parent"].items():
        assert torch.equal(p, all_states["E4"][k])
        if not k.startswith("interaction."):
            assert all(torch.equal(p, all_states[a][k]) for a in ("E5", "E6", "E7", "E8"))


def test_objectives():
    torch.manual_seed(13)
    out = tuple(torch.randn(16, 16, requires_grad=True) for _ in range(3))
    grams = m.tr.source_kernels([torch.randn(1, 12, 16) for _ in range(16)], torch.randn(16, 23))
    c, a, b = out
    kc, ka, kb = [(-torch.cdist(z.double(), z.double()).square()/32).exp() for z in out]
    expected = {"E5": None, "E6": kc+ka+kb, "E7": kc+ka*kb, "E8": 1.5*(kc+ka*kb)}
    original, terms = m.tr.transfer_loss(*out, grams)
    for arm in m.ARMS:
        actual, diag = m.transfer_loss(out, grams, m.SPECS[arm]["kernel"])
        ref = original
        if arm in expected:
            ref = original - 2*sum(m.tr.unbiased_hsic(kc+ka*kb+kc*(ka*kb), g) for g in grams)
            if expected[arm] is not None:
                ref = ref + 2*sum((s.n.o.u_center(expected[arm])*s.n.o.u_center(g)).sum()/(16*13)
                                  for g in grams)
        torch.testing.assert_close(actual, ref, atol=1e-12, rtol=1e-10)
        for side in ("wsi", "rna"):
            torch.testing.assert_close(diag["full_hsic_"+side], terms["hsic_"+side])
        for actual_g, ref_g in zip(torch.autograd.grad(actual, out, retain_graph=True),
                                   torch.autograd.grad(ref, out, retain_graph=True), strict=True):
            torch.testing.assert_close(actual_g, ref_g)
            assert actual_g.norm() > 0


def train_readout(folder, arm):
    """Run all 50 epochs and all real Four solves on generated bags and labels."""
    torch.manual_seed(23)
    folder.mkdir()
    sources = [Source(12+i%3) for i in range(32)]
    rna = torch.randn(32, 23)
    scaler = s.base.fit_rna_scaler(rna, "clamp")
    rna = s.base.transform_rna(rna, scaler)
    cache = m.Training(sources, rna, CPU, arm)
    ssl = runner.train(cache, folder)
    assert ssl["steps"] == 100 and ssl["draws"] == 1600 and len(list(folder.glob("snapshot*"))) == 50
    ref = {k: (np.arange(1, n+1, dtype=float), np.arange(n, dtype=float)%2) for k, n in (("train",32), ("val",12))}
    edges = s.base.dct_bin_edges(*ref["train"], 4)
    va = dict(rna=torch.randn(12, 23), ids=list(range(12)), bags=[Source(15) for _ in range(12)])
    with patch.object(s.n.o, "fit_new", wraps=s.n.o.fit_new) as fit:
        result, hashes = runner.score_snapshots(arm, cache.primary, rna, va, scaler, ref, edges, folder, CPU)
        assert fit.call_count == (100 if arm == "E4" else 50)
    assert len(hashes) == 50
    for label, stats in result.items():
        dest = folder if label == arm else folder/"Baseline"
        assert len((dest/"curve.csv").read_text().splitlines()) == 51
        state = torch.load(dest/"encoder_selected.pt", weights_only=True)
        assert state["epoch"] == stats["best"]["epoch"]
        assert stats["last"]["epoch"] == 50 and stats["peak5"]["epoch"] % 5 == 0
        frozen = runner.frozen_encoder(state, CPU)
        assert not frozen.training and not any(p.requires_grad for p in frozen.parameters())
        assert hasattr(frozen, "synergy") == (arm != "E2")
        bags = [s.base.RealBag(x.x) for x in va["bags"]]
        valid = s.base.transform_rna(va["rna"], scaler)
        inputs = [src.x[None]+frozen.path_type for src in va["bags"]]
        genes = frozen.rna_input(valid)
        encoded = s.v.miib.encode_probe_features(frozen, bags, valid, dict(patch_chunk_size=4096), CPU)
        if label == "Baseline":
            expected = frozen.path_readout(frozen.synergy, inputs, genes)
        else:
            expected = frozen.interaction(inputs, genes)
        torch.testing.assert_close(encoded[:, 48:], expected)
        with np.load(dest/"four.npz", allow_pickle=False) as head:
            logits = s.n.r.logits(encoded.double().numpy(), head)
        t, e = ref["val"]
        scores, risk = s.v.metrics(logits, t, e, s.base.discretize_labels(t, edges))
        assert scores["c"] == stats["best"]["c_index"] and scores["nll"] == stats["best"]["nll"]
        with (dest/"validation.csv").open() as fp:
            np.testing.assert_allclose([float(r["risk"]) for r in csv.DictReader(fp)], risk)
    print("50 epochs, fresh fits and frozen risk replay OK", arm, flush=True)
    return hashes


def test_summaries():
    points = [dict(epoch=i, c_index=.75 if i in (3, 6) else .65, nll=i/100, factor=1., alpha=2.)
              for i in range(1, 51)]
    x = reports.summarize(points)
    assert x["best"]["epoch"] == 3 and x["best"]["nll"] == .03 and x["peak5"]["epoch"] == 5
    assert x["last"]["epoch"] == 50 and abs(x["last10"]["nll"]-.455) < 1e-12
    for bad in (points[1:], points[:-1]+points[-2:-1], [dict(points[0], nll=float("nan"))]+points[1:]):
        try:
            reports.summarize(bad)
        except ValueError:
            continue
        raise AssertionError("Bad curve accepted")


def cuda_audit():
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(23)
    sources = [Source(n, 1024) for n in [4120] + [64]*16]
    rna = torch.randn(17, 17025)
    kw = dict(width=1024, rna_dim=17025, heads=8)
    hashes, states = {}, {}
    for arm in (*m.ARMS, "parent"):
        torch.cuda.reset_peak_memory_stats(device)
        if arm == "parent":
            cache = s.SharedTraining(sources, rna, device)
            model, opt = s.initialize(kw, device)
        else:
            cache = m.Training(sources, rna, device, arm)
            model, opt = m.initialize(arm, kw, device)
        terms = s.update(model, opt, s.partial(cache.batch, epoch=1), torch.arange(17))
        assert all(torch.isfinite(x) for x in terms.values())
        assert min(terms["transfer_grad_wsi"], terms["transfer_grad_rna"]) > 0
        assert all((x in terms) == (arm != "E2") for x in m.OLD_TERMS)
        model.eval().requires_grad_(False)
        features = s.v.miib.encode_probe_features(model, cache.primary, cache.rna, dict(patch_chunk_size=4096), device)
        assert features.shape == (17, 4096) and torch.isfinite(features).all()
        hashes[arm] = runner.backbone_digest(model.state_dict())
        states[arm] = sha256(features.numpy().tobytes()).hexdigest()
        print(json.dumps(dict(arm=arm, backbone=hashes[arm], readout=states[arm],
                              transfer_grad_wsi=terms["transfer_grad_wsi"].item(),
                              transfer_grad_rna=terms["transfer_grad_rna"].item(), peak_mib=s.n.peak(device))))
        del cache, model, opt, features
    assert states["E4"] == states["parent"]
    assert all(hashes[a] == hashes["parent"] for a in ("E4", "E5", "E6", "E7", "E8"))
    print("Synthetic BF16, 17 patients, all arms passed", torch.cuda.get_device_name(0))


if __name__ == "__main__":
    torch.set_num_threads(1)
    test_package()
    if sys.argv[1:] in (["--integration"], ["--all-arms"]):
        with tempfile.TemporaryDirectory() as td:
            trajectories = {}
            for arm in (m.ARMS if sys.argv[1] == "--all-arms" else ("E2", "E4")):
                trajectories[arm] = train_readout(Path(td)/arm, arm)
                if arm in ("E5", "E6", "E7", "E8"):
                    assert trajectories[arm] == trajectories["E4"]
            if len(trajectories) == 8:
                print("All 50 E4-E8 backbone hashes matched. 450 synthetic frozen Four fits passed.")
    elif sys.argv[1:] == ["--cuda"]:
        cuda_audit()
    else:
        test_exact_initialization()
        test_terms_and_updates()
        test_objectives()
        test_summaries()
        print("E1-E8 package, model, kernel, gradient, random stream and selection checks OK")
