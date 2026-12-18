"""Local, one-fold DSS screen. Only read aggregate metrics or the pinned development cache."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import time

from scripts import compact_train as train
from scripts import single_c as net
from scripts.local_dss_cache import indices

import numpy as np
import torch
from threadpoolctl import threadpool_limits

NAME = "BLCA_DSS_F1_SingleC_2x2_E20"
HERE = Path(sys.argv[0]).resolve().parent
CACHE = HERE.parents[1] / "explorations/dss_crossfold_20261206/sampled_cohort.pt"
CACHE_SHA = "c59a594db920565064f79979eb88cafd6081a7c6112a0e0c13c30ecff4e83ba6"
SPLITS = Path("E:/SlotSPE/dataset_csv/splits/5fold/blca")
GRID = ((32, 128), (16, 128), (32, 256), (16, 256))
EPOCHS = (5, 10, 15, 20)
base = train.s.base


def inputs():
    if base.digest(CACHE) != CACHE_SHA:
        raise ValueError("Wrong input cache")
    data = torch.load(CACHE, weights_only=True, map_location="cpu")
    tr, va = indices(data, SPLITS)[1]
    if (len(tr), len(va), int(data["event"][va].sum())) != (304, 75, 26):
        raise ValueError("Unexpected split")
    split_sha = hashlib.sha256(torch.cat((tr, va)).numpy().tobytes()).hexdigest()
    order = torch.cat((tr, va))
    scaler = base.fit_rna_scaler(data["rna"][tr], "clamp")
    rna = base.transform_rna(data["rna"][order], scaler)
    refs = [tuple(data[k][ix].numpy() for k in ("time", "event")) for ix in (tr, va)]
    return data["patches"][order], rna, scaler, refs, split_sha


def optimizers(trunk, branches):
    models = {"trunk": trunk, **branches}
    return {k: torch.optim.AdamW(v.parameters(), lr=3e-4, weight_decay=.01)
            for k, v in models.items() if k != "direct"}


def fit_encoder(folder, batch, patches, rna, device):
    count = len(rna)
    trunk, branches = net.initialize(patches.size(-1), rna.size(-1), 8, device)
    opts = optimizers(trunk, branches)
    generator = torch.Generator().manual_seed(3)
    history = []
    for epoch in range(1, EPOCHS[-1] + 1):
        trunk.train()
        total = 0.
        order = torch.randperm(count, generator=generator, device="cpu")
        batches = list(order.split(batch))
        if len(batches[-1]) == 1:
            batches[-2:] = [torch.cat(batches[-2:])]
        for ix in batches:
            idx = ix.to(device)
            path = patches[idx] if torch.is_tensor(patches) else patches.sample(ix, epoch)
            losses = net.train_batch(trunk, branches, opts, path, rna[idx])
            total += float(losses["trunk"]) * len(ix)
        history.append(total / count)
        if epoch in EPOCHS:
            state = {k: v for k, v in trunk.state_dict().items() if not k.startswith("project.")}
            torch.save({"encoder": state, "branches": {k: v.state_dict() for k, v in branches.items()}},
                       folder / f"e{epoch}.pt")
            print("SSL", batch, patches.shape[1], epoch, round(history[-1], 5), flush=True)
    return history


def restore(folder, epoch, width, rna_dim, device):
    state = torch.load(folder / f"e{epoch}.pt", map_location="cpu", weights_only=True)
    trunk, branches = net.initialize(width, rna_dim, 8, device)
    del trunk.project
    trunk.load_state_dict(state["encoder"])
    trunk.eval().requires_grad_(False)
    for kind, branch in branches.items():
        branch.load_state_dict(state["branches"][kind])
        branch.eval().requires_grad_(False)
    return trunk, branches


def score(folder, batch, patches, rna, refs, replay=False):
    tr, va = refs
    edges = base.dct_bin_edges(*tr, 4)
    n = len(tr[0])
    rows = []
    for epoch in EPOCHS:
        trunk, branches = restore(folder, epoch, patches.size(-1), rna.size(-1), patches.device)
        features = net.encode(trunk, branches, patches, rna, net.READOUTS)
        for model, blocks in net.READOUTS.items():
            x = np.concatenate([features[k] for k in blocks], axis=1)
            path = folder / f"e{epoch}_{model}.npz"
            if replay:
                with np.load(path, allow_pickle=False) as saved:
                    if tuple(saved["blocks"]) != blocks or not np.array_equal(edges, saved["edges"]):
                        raise ValueError("Head metadata mismatch")
                    head = dict(saved)
            else:
                head, _ = train.fit(x[:n], tr, edges, blocks=len(blocks))
                np.savez(path, **head, blocks=blocks, edges=edges)
            metrics, _ = train.evaluate(x[n:], head, va, edges)
            rows.append(dict(batch=batch, patches=patches.shape[1], epoch=epoch, model=model,
                             c_index=float(metrics["c"]), nll=float(metrics["nll"]),
                             params=net.parameter_count(trunk, branches, model)))
        if not replay:
            print("Scores", batch, patches.shape[1], epoch,
                  {r["model"]: round(r["c_index"], 4) for r in rows if r["epoch"] == epoch}, flush=True)
    return rows


def verify(folder, key):
    report = json.loads((folder / "report.json").read_text(encoding="utf8"))
    if report["key"] != key:
        raise ValueError("Different input or code, refusing to overwrite")
    for name, digest in report["files"].items():
        if base.digest(folder / name) != digest:
            raise ValueError("File checksum mismatch: " + name)
    with (folder / "metrics.csv").open(encoding="utf8") as stream:
        rows = list(csv.DictReader(stream))
    expected = [(e, m) for e in EPOCHS for m in net.READOUTS]
    if [(int(r["epoch"]), r["model"]) for r in rows] != expected:
        raise ValueError("Incomplete grid")
    return rows


def run_setting(root, key, data, device, verify_only):
    batch, budget = key["batch"], key["patches"]
    dest = root / f"b{batch}_p{budget}"
    bags, rna, scaler, refs, _ = data
    # Nested, equally spaced subset of the same cached bag at training and evaluation.
    if torch.is_tensor(bags):
        chosen = torch.arange(budget) * bags.size(1) // budget
        patches = bags.index_select(1, chosen).float().to(device)
    else:
        patches = bags
    rna = rna.to(device)
    if verify_only:
        saved = verify(dest, key)
        replayed = score(dest, batch, patches, rna, refs, replay=True)
        for actual, row in zip(replayed, saved, strict=True):
            if any(str(v) != row[k] for k, v in actual.items()):
                raise ValueError("Head replay disagrees with archived metrics")
        print("Replayed", dest.name, len(saved), flush=True)
        return
    if dest.exists():
        verify(dest, key)
        print("Verified existing", dest.name, flush=True)
        return
    with tempfile.TemporaryDirectory(dir=root, prefix=".single-") as tmp:
        folder = Path(tmp) / "run"
        folder.mkdir()
        print("Starting", dest.name, flush=True)
        torch.cuda.reset_peak_memory_stats(device)
        started = time.monotonic()
        torch.save(scaler, folder / "scaler.pt")
        n = len(refs[0][0])
        training = patches[:n] if torch.is_tensor(patches) else patches
        losses = fit_encoder(folder, batch, training, rna[:n], device)
        ssl_time = time.monotonic() - started
        rows = score(folder, batch, patches, rna, refs)
        with (folder / "metrics.csv").open("x", newline="", encoding="utf8") as fp:
            writer = csv.DictWriter(fp, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        files = {p.name: base.digest(p) for p in folder.iterdir()}
        report = dict(key=key, files=files, ssl_seconds=ssl_time, seconds=time.monotonic()-started,
                      peak_mib=train.s.n.peak(device), trunk_losses=losses)
        base.publish(folder / "report.json", report)
        verify(folder, key)
        folder.rename(dest)
        print("Finished", dest.name, round(report["seconds"], 1), "s", report["peak_mib"], "MiB", flush=True)


def smoke_test(device):
    # Compare shared versus standalone optimization, including the clean projection path.
    path = torch.randn(8, 12, 32, device=device)
    rna = torch.randn(8, 66, device=device)
    trunk, candidates = net.initialize(32, 66, 4, device)
    assert not hasattr(trunk, "synergy")
    net.train_batch(trunk, candidates, optimizers(trunk, candidates), path, rna)
    for kind in candidates:
        if kind == "direct":
            continue
        alone, branches = net.initialize(32, 66, 4, device)
        selected = {kind: branches[kind]}
        net.train_batch(alone, selected, optimizers(alone, selected), path, rna)
        for a, b in ((alone, trunk), (branches[kind], candidates[kind])):
            assert all(torch.equal(v, b.state_dict()[k]) for k, v in a.state_dict().items())
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in a.parameters())
    trunk.eval()
    all_features = net.encode(trunk, candidates, path, rna, net.READOUTS)
    for model, blocks in net.READOUTS.items():
        single = net.encode(trunk, candidates, path, rna, [model])
        assert all(np.array_equal(single[k], all_features[k]) for k in blocks)
    print("Passed single-candidate parity", device, flush=True)
    bags = [p[:, :8 + i % 3] for i, p in enumerate(path.split(1))]
    trunk.train()
    net.train_batch(trunk, candidates, optimizers(trunk, candidates), bags, rna)
    print("Passed unequal bags", device, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for action in ("run", "verify", "smoke"):
        mode.add_argument("--" + action, action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda:0")
    if args.smoke:
        smoke_test(torch.device("cpu"))
        smoke_test(device)
        return
    package = Path(sys.argv[0]).resolve()
    if package.name != NAME + ".pyz":
        parser.error("Run the dedicated single-C zipapp")
    sha = base.digest(package)
    free, total = torch.cuda.mem_get_info()
    cap = min((26000 if GRID[0][1] == 4096 else 3400) * 2**20, free - 1024 * 2**20)
    if cap < 2200 * 2**20:
        raise RuntimeError("Insufficient free GPU memory")
    torch.cuda.set_per_process_memory_fraction(cap / total, device)
    data = inputs()
    root = HERE / "runs" / NAME / sha[:12]
    if args.run:
        root.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1, user_api="blas"):
        for batch, patches in GRID:
            torch.cuda.empty_cache()
            key = dict(name=NAME, fold=1, seed=13, order_seed=3, split=data[-1], package=sha,
                       cache=CACHE_SHA, batch=batch, patches=patches, test_evaluated=False,
                       device=torch.cuda.get_device_name(), torch=str(torch.__version__))
            run_setting(root, key, data, device, args.verify)
