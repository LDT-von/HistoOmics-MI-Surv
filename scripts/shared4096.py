"""One prespecified BLCA DSS five-fold experiment. No historical model dependencies."""
import argparse
import csv
import gc
import json
import os
import sys
import tempfile
import time
from functools import partial
from pathlib import Path

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from torch.utils.checkpoint import checkpoint

from scripts import noon234 as n
from scripts import synergy_transfer as transfer

v, base = n.v, n.m.base
SEED, PATCHES, BATCH, GROUP, LIMIT = 13, 4096, 16, 4, 100
INTERVAL = 5
NAME = "BLCA_5Fold_Shared4096_B16_E100_ValPeak5_synergy-transfer"
ROOT = base.DEFAULT / NAME
GIB = 1024**3
CONFIG = dict(name=NAME, seed=SEED, order_seed=3, folds=list(range(5)), endpoint="DSS",
              cancer="BLCA", encoder="uni", patches=PATCHES, batch=BATCH, group=GROUP, tail_policy="last_batch_15_16_17",
              max_epochs=LIMIT, shared_patch_indices=True, refresh="epoch",
              sampling="uniform_without_replacement", augmentation="independent_gaussian",
              noise=.20, lr=3e-4, weight_decay=.01, offdiag=.25, head="rank234_four",
              selection="exploratory_val_peak_earliest_tie", score_interval=INTERVAL, test_evaluated=False,
              synergy_transfer=dict(readout=list(transfer.TRANSFER_FEATURES), stop_gradient=True,
                                    reference="fixed_eval_rows", leakage_weight=transfer.LEAKAGE_WEIGHT,
                                    monitor="v1_loss"))


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def batch_sizes(count):
    """Preserve each shuffled patient exactly once, keeping 19 updates at 303..305."""
    groups = (count + BATCH//2) // BATCH
    last = count - (groups - 1)*BATCH
    require(groups >= 1 and BATCH-1 <= last <= BATCH+1, "Unexpected training fold size")
    return (BATCH,) * (groups-1) + (last,)


def indices(total, patient, epoch):
    """None denotes the fixed first bag, identical to the protocol's eval rows."""
    require(total > 0 and (epoch is None or epoch >= 1), "Invalid bag or epoch")
    if total <= PATCHES:
        return np.arange(total, dtype=np.int64)
    if epoch is None:
        return np.arange(PATCHES, dtype=np.int64) * total // PATCHES
    rng = np.random.default_rng((SEED, epoch, patient))
    return np.sort(rng.choice(total, PATCHES, replace=False))


def read_rows(src, rows, device):
    # Global sorted indices span all slides. Check source stamps once per slide
    # before and after the read, avoiding 4096 individual filesystem stats.
    src.assert_unchanged()
    chunks, offset = [], 0
    for path in src.paths:
        slide = src._mapped[path]
        lo, hi = np.searchsorted(rows, (offset, offset + len(slide)))
        if hi > lo:
            chunks.append(slide.index_select(0, torch.from_numpy(rows[lo:hi] - offset)))
        offset += len(slide)
    src.assert_unchanged()
    x = torch.cat(chunks).float()
    require(x.shape == (len(rows), src.feature_dim) and torch.isfinite(x).all(), "Invalid UNI rows")
    return x.to(device)


class SharedMIIB(n.GroupedMIIB):
    """Checkpoint only pooling. Projection, BatchNorm and losses see the entire patient batch."""
    def __init__(self, width, rna_dim, heads):
        super().__init__(width, rna_dim, heads)
        # Initialize on CPU after v1, preserving its RNG stream for the two views.
        with torch.random.fork_rng(devices=[]):
            self.interaction = transfer.SynergyTransfer(width, heads)

    def clean_synergy(self, path, rna):
        """Use the very same fourth block at training reference and frozen inference."""
        return self.interaction([p.detach() for p in path], rna.detach())

    def transfer_objective(self, reference, rna, augmented):
        # No projection/BN or new augmentation on the fixed, unperturbed reference.
        with torch.autocast(rna.device.type, dtype=torch.bfloat16, enabled=rna.is_cuda):
            with torch.no_grad():
                tokens = [p + self.path_type for p in reference], self.rna_input(rna)
            clean = self.clean_synergy(*tokens)
            first, second = (self.clean_synergy(*pair) for pair in augmented)
        return transfer.transfer_loss(clean, first, second, transfer.source_kernels(reference, rna))

    @staticmethod
    def path_readout(pool, path, rna=None):
        def group(tokens, genes):
            return n.GroupedMIIB.path_readout(pool, tokens, genes)

        outputs = []
        for start in range(0, len(path), GROUP):
            part = path[start:start+GROUP]
            gene = None if rna is None else rna[start:start+GROUP]
            if torch.is_grad_enabled():
                outputs.append(checkpoint(group, part, gene, use_reentrant=False))
            else:
                outputs.append(group(part, gene))
        return torch.cat(outputs)


class SharedTraining(n.Resident):
    """Reuse the original fixed-loss monitor, including BN and RNG restoration."""
    def __init__(self, sources, rna, device):
        self.device = device
        self.sources = sources
        self.rna = rna.to(device)
        count = len(sources)
        require(count == len(rna), "Mismatched training RNA")
        self.sizes = batch_sizes(count)
        order = torch.randperm(count, generator=torch.Generator().manual_seed(3))
        self.fixed_order = order.split(self.sizes)
        self.primary = [base.RealBag(read_rows(src, indices(src.n_patches, i, None), device))
                        for i, src in enumerate(sources)]
        self.cache = {}
        if device.type == "cuda":
            free = torch.cuda.mem_get_info(device)[0]
            budget = min(10*GIB, max(0, free - 14*GIB))
            for i in sorted(range(count), key=lambda j: sources[j].n_patches):
                src = sources[i]
                size = src.n_patches * src.feature_dim * 4
                if src.n_patches <= PATCHES:
                    continue
                if size > budget:
                    break
                self.cache[i] = read_rows(src, np.arange(src.n_patches), device)
                budget -= size
        self.draws = 0

    def sample(self, i, epoch):
        src = self.sources[i]
        if epoch is None or src.n_patches <= PATCHES:
            x = self.primary[i].x
        else:
            rows = indices(src.n_patches, i, epoch)
            if i in self.cache:
                x = self.cache[i].index_select(0, torch.from_numpy(rows).to(self.device))
            else:
                x = read_rows(src, rows, self.device)
        if epoch is not None:
            self.draws += 1
        return x.unsqueeze(0)

    def batch(self, model, ix, *, epoch=None):
        require(len(ix) in self.sizes, "Invalid patient batch")
        clean = [self.sample(i, epoch) for i in ix.tolist()]
        path = v.RegionBatch(clean, clean)
        rna = self.rna.index_select(0, ix.to(self.device))
        stats = [torch.std_mean(x[0], dim=0, unbiased=False) for x in clean]
        std, mean = [torch.stack(xs) for xs in zip(*stats)]
        cfg = v.miib.MIIB_SETTINGS
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            # ssl_view adds independent out-of-place noise to UNI and RNA each time.
            views, cls, tokens = zip(*(model.ssl_view(path, rna, cfg["view_noise"], return_cls=True,
                                                      return_tokens=True) for _ in range(2)))
        require(path.calls == 2 and all(a is b for a, b in zip(path, path.alternate)),
                "Invalid shared patch views")
        loss, terms = n.paired_loss(views, cfg)
        original, off = n.geometry(cls, std, mean, rna)
        geom = original + CONFIG["offdiag"] * off
        baseline = loss + geom
        stats = dict(miib=loss.detach(), geometry=geom.detach(), original_geometry=original.detach(),
                     offdiag=off.detach(), v1_loss=baseline.detach(), **terms)
        # Resident.fixed is a no-grad pass with epoch=None. Its EMA controls the
        # v1 learning rate, so it must continue to measure only the v1 objective.
        if epoch is None and not torch.is_grad_enabled():
            return baseline, stats
        reference = [self.primary[i].x.unsqueeze(0) for i in ix.tolist()]
        extra, diagnostics = model.transfer_objective(reference, rna, tokens)
        return baseline + extra, {**stats, **diagnostics}


def initialize(kwargs, device):
    torch.manual_seed(SEED)
    model = SharedMIIB(**kwargs).to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=CONFIG["lr"], weight_decay=CONFIG["weight_decay"])
    return model, opt


def update(model, opt, batch, ix):
    terms = n.update(model, opt, batch, ix)
    # n.update leaves gradients in place until the next step. Inspect without
    # clipping or doing an additional backward pass.
    for name in ("wsi", "rna"):
        params = getattr(model.interaction, name).parameters()
        grads = [p.grad for p in params]
        require(all(g is not None for g in grads), "Disconnected interaction " + name)
        terms[f"transfer_grad_{name}"] = torch.stack([g.norm() for g in grads]).norm()
    return terms


def probe(cache, kwargs):
    """One full optimizer update on the longest bags at the maximum batch size, then discard all state."""
    device = cache.device
    ix = torch.tensor(sorted(range(len(cache.sources)),
                             key=lambda i: -cache.sources[i].n_patches)[:max(cache.sizes)])
    torch.cuda.reset_peak_memory_stats(device)
    model, opt = initialize(kwargs, device)
    update(model, opt, partial(cache.batch, epoch=1), ix)
    torch.cuda.synchronize(device)
    peak = torch.cuda.max_memory_allocated(device) / GIB
    del model, opt
    cache.draws = 0
    gc.collect()
    torch.cuda.empty_cache()
    return peak


def train(cache, folder, limit=LIMIT):
    require(limit >= 20 and limit % INTERVAL == 0, "Invalid snapshot schedule")
    device, rna = cache.device, cache.rna
    count = len(rna)
    kwargs = dict(width=cache.sources[0].feature_dim, rna_dim=rna.shape[1], heads=8)
    monitor = v.convergence.Monitor(cache.primary, rna, PATCHES)
    if device.type == "cuda":
        peak = probe(cache, kwargs)
        v.record(folder, stage="disposable_step", peak_GiB=peak, cached_patients=len(cache.cache))
        torch.cuda.reset_peak_memory_stats(device)
    model, opt = initialize(kwargs, device)
    gen = torch.Generator().manual_seed(3)
    steps = 0
    for epoch in range(1, limit+1):
        start = time.monotonic()
        lr = opt.param_groups[0]["lr"]
        total = {}
        batch = partial(cache.batch, epoch=epoch)
        for ix in torch.randperm(count, generator=gen).split(cache.sizes):
            for k, value in update(model, opt, batch, ix).items():
                total[k] = total.get(k, 0.) + len(ix)*value.double()
            steps += 1
        means = {k: val.item()/count for k, val in total.items()}
        require(cache.draws == epoch*count and means["mean_grad_norm"] > 0
                and np.isfinite(list(means.values())).all(), "Invalid epoch")
        require(means["transfer_grad_wsi"] > 0 and means["transfer_grad_rna"] > 0,
                "Inactive synergy transfer branch")
        fixed = cache.fixed(model)
        check = monitor.update(fixed, monitor.representations(model, device))
        state = dict(model_kwargs=kwargs, model_state=model.state_dict(), epoch=epoch,
                     experiment=NAME, transfer=CONFIG["synergy_transfer"])
        if epoch % INTERVAL == 0:
            torch.save(state, folder / f"snapshot_{epoch}.pt")
        v.record(folder, stage="ssl", epoch=epoch, steps=steps, lr=lr, batch=BATCH,
                 patients=count, batch_sizes=cache.sizes, draws=cache.draws, fixed_train_loss=fixed,
                 loss=means["v1_loss"]+means["synergy_loss"], seconds=time.monotonic()-start, **means, **check)
        if check["stale"] in (4, 8) or epoch in (60, 75, 90):
            opt.param_groups[0]["lr"] = max(1e-6, lr/2)
    require(steps == limit*len(cache.sizes), "Missing training steps")
    return dict(epochs=epoch, steps=steps, batch_sizes=list(cache.sizes), best_ema=monitor.best,
                stop="fixed_epochs", peak_mib=n.peak(device), draws=cache.draws)


def fit_and_score(model, primary, rna, va, ref, edges, folder, device, validation):
    settings = dict(patch_chunk_size=PATCHES)
    encode = v.miib.encode_probe_features
    require(not model.training and not any(p.requires_grad for p in model.parameters()),
            "Encoder must be frozen")
    features = encode(model, primary, rna, settings, device).numpy()
    require(features.shape == (len(primary), 4*model.width) and transfer.TRANSFER_FEATURES ==
            (*v.miib.PROBE_FEATURES[:3], "clean_synergy"), "Unexpected Four order")
    best, head = n.o.fit_new(features, ref["train"], edges, folder)
    np.save(folder/"bin_edges.npy", edges, allow_pickle=False)
    # Validation scores only rank snapshots after all SSL updates have finished.
    bags, va_rna = validation
    x = encode(model, bags, va_rna, settings, device).numpy()
    t, e = ref["val"]
    scores, risk = v.metrics(n.r.logits(x.astype(float), head), t, e, base.discretize_labels(t, edges))
    require(0 <= scores["c"] <= 1 and 0 <= scores["nll"] < float("inf"), "Invalid validation")
    with (folder/"validation.csv").open("x", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(["patient_id", "risk"])
        writer.writerows(zip(va["ids"], risk, strict=True))
    return dict(scores=scores, factor=best["factor"], alpha=best["alpha"])


def peak_row(curve, limit=LIMIT):
    require([point["epoch"] for point in curve] == list(range(INTERVAL, limit+1, INTERVAL)),
            "Missing or duplicate validation snapshots")
    return max(curve, key=lambda point: (point["scores"]["c"], -point["epoch"]))


def frozen_encoder(state, device):
    require(state.get("experiment") == NAME and state.get("transfer") == CONFIG["synergy_transfer"],
            "Unexpected synergy transfer snapshot")
    model = SharedMIIB(**state["model_kwargs"])
    model.load_state_dict(state["model_state"], strict=True)
    return model.to(device).eval().requires_grad_(False)


def score_snapshots(primary, rna, va, scaler, ref, edges, folder, device, limit=LIMIT):
    validation = ([base.RealBag(read_rows(src, indices(src.n_patches, i, None), device))
                   for i, src in enumerate(va["bags"])], base.transform_rna(va["rna"], scaler))
    curve = []
    best_c = -1.
    with (folder/"curve.csv").open("x", newline="", encoding="utf8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["epoch", "c_index", "nll", "factor", "alpha"])
        for epoch in range(INTERVAL, limit+1, INTERVAL):
            path = folder/f"snapshot_{epoch}.pt"
            state = torch.load(path, weights_only=True, map_location="cpu")
            require(state["epoch"] == epoch, "Wrong encoder epoch")
            model = frozen_encoder(state, device)
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                work = Path(tmp)
                values = fit_and_score(model, primary, rna, va, ref, edges, work, device, validation)
                point = dict(epoch=epoch, **values)
                curve.append(point)
                c = values["scores"]["c"]
                writer.writerow([epoch, c, values["scores"]["nll"], values["factor"], values["alpha"]])
                handle.flush()
                v.record(folder, stage="exploratory_val", **point)
                if c > best_c:
                    best_c = c
                    for name in ("four.npz", "four_cv.json", "bin_edges.npy", "validation.csv"):
                        (work/name).replace(folder/name)
                    torch.save(state, folder/"encoder_selected.pt")
            del model, state
    peak = peak_row(curve, limit)
    for point in curve:
        (folder/f"snapshot_{point['epoch']}.pt").unlink()
    return peak, curve[-1]


def run_fold(task, folder, device):
    _, fold, manifest, reference, report = task
    start = time.monotonic()
    hashes = base.identity(manifest, reference, report)
    cohort = base.load_stream_manifest(manifest, "single_view", include_test=False)
    try:
        require(base.stream_cohort_fingerprint(cohort, "single_view") == hashes["cohort_input"],
                "Changed UNI/RNA cohort")
        ref = base.read_reference(reference, cohort)
        edges = base.checked_edges(*ref["train"], report)
        tr, va = cohort["train"], cohort["val"]
        sources = tr["bags"] + va["bags"]
        require(len(tr["ids"]) == report["train_patients"] and len(va["ids"]) == report["validation_patients"]
                and ref["val"][1].sum() == report["validation_events"]
                and all(s.feature_dim == 1024 for s in sources), "Unexpected split or feature width")
        scaler = base.fit_rna_scaler(tr["rna"], "clamp")
        torch.save(scaler, folder/"rna_scaler.pt")
        rna = base.transform_rna(tr["rna"], scaler)
        cache = SharedTraining(tr["bags"], rna, device)
        ssl = train(cache, folder)
        primary = cache.primary
        del cache
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        peak, final = score_snapshots(primary, rna, va, scaler, ref, edges, folder, device)
        ssl["selected_epoch"] = peak["epoch"]
        values = dict(scores=peak["scores"], factor=peak["factor"], alpha=peak["alpha"], final=final)
        for src in sources:
            src.assert_unchanged()
        base.identity(manifest, reference, report)
        return dict(fold=fold, train=len(tr["ids"]), val=len(va["ids"]),
                    events=int(ref["val"][1].sum()), ssl=ssl, seconds=time.monotonic()-start, **values)
    finally:
        base.close(cohort)


FILES = ("curve.csv", "encoder_selected.pt", "rna_scaler.pt", "four.npz",
         "four_cv.json", "bin_edges.npy", "history.jsonl", "validation.csv")


def check_report(dest, key):
    obj = json.loads((dest/"report.json").read_text(encoding="utf8"))
    require(obj["key"] == key and obj["files"] == {f: base.digest(dest/f) for f in FILES},
            "Completed fold differs from this experiment. Preserve it and inspect before continuing.")
    row = obj["result"]
    ssl = row["ssl"]
    require(row["fold"] == key["fold"] and ssl["epochs"] == LIMIT
            and ssl["selected_epoch"] in range(INTERVAL, LIMIT+1, INTERVAL)
            and ssl["batch_sizes"] == list(batch_sizes(row["train"]))
            and ssl["steps"] == ssl["epochs"]*len(ssl["batch_sizes"])
            and ssl["draws"] == ssl["epochs"]*row["train"],
            "Bad fold accounting")
    with (dest/"curve.csv").open(encoding="utf8", newline="") as f:
        curve = [dict(epoch=int(r["epoch"]), scores=dict(c=float(r["c_index"]), nll=float(r["nll"])))
                 for r in csv.DictReader(f)]
    best = peak_row(curve)
    require(best["epoch"] == ssl["selected_epoch"] and
            all(best["scores"][k] == row["scores"][k] and
                curve[-1]["scores"][k] == row["final"]["scores"][k] for k in ("c", "nll")),
            "Validation curve and reported scores disagree")
    return row


def summary(rows):
    require([row["fold"] for row in rows] == list(range(5)), "Incomplete five-fold results")
    stats = {}
    for metric in ("c", "nll"):
        values = [row["scores"][metric] for row in rows]
        stats[metric] = dict(mean=float(np.mean(values)), sd=float(np.std(values, ddof=1)))
    final = {}
    for metric in ("c", "nll"):
        values = [row["final"]["scores"][metric] for row in rows]
        final[metric] = dict(mean=float(np.mean(values)), sd=float(np.std(values, ddof=1)))
    return dict(config=CONFIG, folds=rows, exploratory_val_peak_macro=stats, fixed_epoch100_macro=final,
                warning="Validation-selected peaks are optimistic. No external test evaluated.",
                total_fold_seconds=sum(row["seconds"] for row in rows))


def queue(tasks, bundle, device):
    rows = []
    for task in tasks:
        _, fold, manifest, reference, report = task
        dest = ROOT / f"fold{fold}"
        key = dict(config=CONFIG, fold=fold, bundle=bundle, torch=str(torch.__version__),
                   data=base.fingerprint(base.identity(manifest, reference, report)))
        if not dest.exists():
            require(not (ROOT/"summary.json").exists(), "Missing completed fold")
            if device is None:
                continue
            gc.collect()
            torch.cuda.empty_cache()
            require(torch.cuda.mem_get_info(device)[0] >= 25*GIB, "Need 25 GiB free on GPU 0")
            folder = Path(tempfile.mkdtemp(prefix=f".fold{fold}-", dir=ROOT))
            print("Starting fresh fold", fold, folder, flush=True)
            result = run_fold(task, folder, device)
            files = {f: base.digest(folder/f) for f in FILES}
            base.publish(folder/"report.json", dict(key=key, files=files, result=result))
            check_report(folder, key)
            folder.rename(dest)
        row = check_report(dest, key)
        print("Verified fold", fold, row["scores"], flush=True)
        rows.append(row)
    if len(rows) == 5:
        result = summary(rows)
        path = ROOT/"summary.json"
        if path.exists():
            require(json.loads(path.read_text()) == result, "Existing summary differs")
        elif device is not None:
            base.publish(path, result)
        print(json.dumps(result, allow_nan=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true", help="Check manifests and completed folds only")
    mode.add_argument("--run", action="store_true", help="Run all pending folds in order")
    args = parser.parse_args()
    os.umask(0o077)
    bundle = Path(sys.argv[0]).resolve()
    require(bundle.suffix == ".pyz", "Use the packaged experiment")
    sha = base.digest(bundle)
    require(n.BATCH == BATCH and n.o.WEIGHT == CONFIG["offdiag"] and v.SEED == SEED and
            v.miib.MIIB_SETTINGS["view_noise"] == CONFIG["noise"], "Changed training constants")
    print(json.dumps(dict(config=CONFIG, sha256=sha, output=str(ROOT))), flush=True)
    settings = argparse.Namespace(runs=base.QUEUE, inputs=None, encoder="uni",
                                  cancers=["blca"], folds=list(range(5)))
    tasks = list(base.discover(settings))
    require([(c, f) for c, f, *_ in tasks] == [("blca", i) for i in range(5)], "Missing BLCA folds")
    for _, fold, manifest, _, report in tasks:
        with manifest.open(encoding="utf-8-sig", newline="") as f:
            patients = list(csv.DictReader(f))
        splits = {p["patient_id"].strip(): p["split"].strip().lower() for p in patients}
        counts = [list(splits.values()).count(split) for split in ("train", "val")]
        require(len(splits) == len(patients) and "" not in splits
                and counts == [report["train_patients"], report["validation_patients"]]
                and counts[0] in (303, 304, 305) and report["pathology_width"] == 1024,
                "Unexpected patient counts, incomplete batch or non-UNI width")
        sizes = batch_sizes(counts[0])
        print(f"Fold {fold}: {counts[0]} train, {counts[1]} val, {len(sizes)} updates/epoch, sizes={sizes}")
    if args.preflight:
        queue(tasks, sha, None)
        print("Preflight OK. No GPU updates.", flush=True)
        return
    import fcntl
    with (base.DEFAULT/".blca234.lock").open("a") as lock, threadpool_limits(1, user_api="blas"):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(torch.cuda.is_available() and "5090" in torch.cuda.get_device_name(0)
                and torch.cuda.get_device_properties(0).total_memory > 30*GIB
                and torch.cuda.is_bf16_supported(), "Requires a 32 GB RTX 5090 with BF16")
        device = torch.device("cuda:0")
        torch.cuda.set_device(device)
        torch.set_num_threads(2)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        ROOT.mkdir(exist_ok=True)
        queue(tasks, sha, device)
