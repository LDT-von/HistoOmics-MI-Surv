"""Sixth experiment. Same features, paired MIIB and Four head, 16 patients per update."""
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from scripts import offdiag234 as o
import numpy as np
import torch

m, v, r = o.m, o.v, o.r
BATCH = 16
LIMIT = 100
EXPECTED = {2: .6317053642914331, 3: .6710382513661202, 4: .6663701067615658}
DEFAULT = "/data1/HistoOmics-offdiag234.3LUIVM1X/offdiag234"


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def peak(device):
    return torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else 0.


@contextmanager
def phase(folder, name, device):
    sync(device)
    start = time.time()
    before = time.monotonic()
    try:
        yield
    finally:
        sync(device)
        data = dict(phase=name, start=start, end=time.time(), seconds=time.monotonic()-before)
        with (folder / "timing.jsonl").open("a", encoding="utf8") as f:
            print(json.dumps(data), file=f)
        print(json.dumps(data), flush=True)


class GroupedMIIB(m.base.FlexibleMIIB):
    """Keep full attention on each real bag; group equal lengths instead of padding."""
    @staticmethod
    def path_readout(pool, path, rna=None):
        groups = {}
        for i, x in enumerate(path):
            groups.setdefault(x.shape[1], []).append(i)
        if len(groups) == 1:
            return m.base.FlexibleMIIB.path_readout(pool, path, rna)
        result = [None] * len(path)
        for ids in groups.values():
            rows = [path[i] for i in ids]
            gene = None if rna is None else torch.cat([rna[i:i+1] for i in ids])
            out = m.base.FlexibleMIIB.path_readout(pool, rows, gene)
            for idx, tensor in zip(ids, out.split(1)):
                result[idx] = tensor
        return torch.cat(result)


@torch.no_grad()
def fast_encode(model, bags, rna, settings, device):
    """Batched monitor with one output transfer. Final scoring uses the canonical encoder call."""
    if model.training or len(bags) != len(rna):
        raise ValueError("Expected aligned eval inputs")
    outputs = []
    for i in range(0, len(bags), BATCH):
        ix = torch.arange(i, min(i+BATCH, len(bags)))
        patches = v.miib.load_patches(bags, ix, settings["patch_chunk_size"], device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            outputs.append(model.four_cls(patches, rna[i:i+len(ix)].to(device)).float())
    return torch.cat(outputs).cpu()


def geometry(cls, std, mean, clean):
    """Identical two geometry targets to r100. Reuse precomputed clean patch statistics."""
    with torch.no_grad():
        gram = v.miib.centered_unit_gram
        wsi = o.unit(gram(std) + gram(mean))
        omics = gram(clean.clamp(-5., 5.))
        joint = o.unit(wsi + omics)
        product = wsi * omics
        product = product - product.mean(0, keepdim=True)
        product = product - product.mean(1, keepdim=True)
        target = (joint, wsi, omics, o.unit(product))
        path_u = o.unit(o.relation(std) + o.relation(mean))
        rna_u = o.relation(clean.clamp(-5., 5.))
        target_u = torch.stack((o.unit(path_u + rna_u), path_u, rna_u))
    blocks = [view.chunk(4, dim=1) for view in cls]
    base = torch.stack([1.-(gram(z)*k).sum() for group in blocks for z,k in zip(group,target)]).mean()
    subset = torch.stack([torch.stack(group[:3]) for group in blocks])
    extra = 1 - (o.relation(subset) * target_u).sum(dim=(-2,-1)).mean()
    return base, extra


def paired_loss(views, cfg):
    """Compute the same eight per-view entropy terms with one batched FP64 solve."""
    blocks = [z for view in views for z in view]
    features = torch.stack(blocks)
    with torch.no_grad():
        z = features.double()
        cosine = z @ z.transpose(-1,-2)
        distances = (1-cosine).flatten(start_dim=1)
        tau = distances.topk(distances.shape[1]//2, dim=1).values[:, -1].clamp_min(.1)[:, None, None]
        gram = (cosine/tau).exp()
        rhs = gram.sum(-1, keepdim=True)*z/tau
        gram.diagonal(dim1=-2, dim2=-1).add_(.01)
        score = torch.linalg.solve(gram, rhs)
    entropy = (score.to(features)*features).sum(-1).mean(-1)
    # Reuse the original alignment, synergy, diversity and weights without reordering views.
    by_id = {id(block): value for block, value in zip(blocks, entropy.unbind())}
    with patch.object(v.miib, "entropy_gradient", lambda block: by_id[id(block)]):
        return v.miib.miib_loss(views, cfg, return_terms=True)


class Resident:
    """Only training patients enter this cache. No extra RNA predictor or patient filtering."""
    def __init__(self, primary, alternate, rna, device):
        n = len(primary)
        if not n or n != len(alternate) or n != len(rna) or n % BATCH:
            raise ValueError("Expected complete training batches of 16 patients")
        self.device = device
        ix = torch.arange(n)
        self.bags = [v.miib.load_patches(bags, ix, m.base.LENGTH, device) for bags in (primary,alternate)]
        self.rna = rna.to(device)
        stats = [torch.std_mean(p[0].float(), dim=0, unbiased=False) for p in self.bags[0]]
        self.std, self.mean = [torch.stack(z) for z in zip(*stats)]
        order = torch.randperm(n, generator=torch.Generator().manual_seed(3))
        self.fixed_order = m.base.patient_batches(order, BATCH, BATCH)
        self.cache_mib = sum(z.numel()*z.element_size() for z in
                             [*self.bags[0], *self.bags[1], self.rna, self.std, self.mean]) / 2**20

    def batch(self, model, ix):
        ids = ix.tolist()
        path = v.RegionBatch(*([bags[i] for i in ids] for bags in self.bags))
        index = ix.to(self.device, non_blocking=True)
        clean = self.rna.index_select(0, index)
        cfg = v.miib.MIIB_SETTINGS
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.device.type == "cuda"):
            views, cls = zip(*(model.ssl_view(path, clean, cfg["view_noise"], return_cls=True) for _ in range(2)))
        if path.calls != 2:
            raise RuntimeError("Expected two SSL views")
        original, terms = paired_loss(views, cfg)
        base, off = geometry(cls, self.std.index_select(0,index), self.mean.index_select(0,index), clean)
        geo = base + o.WEIGHT*off
        return original+geo, dict(miib=original.detach(), geometry=geo.detach(),
                                  original_geometry=base.detach(), offdiag=off.detach(), **terms)

    @torch.no_grad()
    def fixed(self, model):
        buffers = [(buf, buf.clone()) for buf in model.buffers()]
        devices = [self.device] if self.device.type == "cuda" else []
        try:
            with torch.random.fork_rng(devices=devices):
                torch.random.default_generator.manual_seed(v.SEED)
                if devices:
                    with torch.cuda.device(self.device):
                        torch.cuda.manual_seed(v.SEED)
                total = 0.
                for ix in self.fixed_order:
                    loss, _ = self.batch(model, ix)
                    total = total + len(ix)*loss.double()
                value = total.item() / len(self.rna)
                if not np.isfinite(value):
                    raise FloatingPointError("Invalid fixed loss")
                return value
        finally:
            for buf, saved in buffers:
                buf.copy_(saved)


def initialize(kwargs, device, grouped=True):
    torch.manual_seed(v.SEED)
    cfg = v.miib.MIIB_SETTINGS
    model = (GroupedMIIB if grouped else m.base.FlexibleMIIB)(**kwargs).to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["ssl_lr"], weight_decay=cfg["ssl_weight_decay"])
    return model, opt


def update(model, opt, batch, ix):
    opt.zero_grad(set_to_none=True)
    loss, terms = batch(model, ix)
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite SSL loss")
    loss.backward()
    grad = torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True)
    opt.step()
    return dict(mean_grad_norm=grad, **terms)


def benchmark(cache, kwargs, primary, alternate, rna, device):
    """One unscored training-only pass per variant. Disposable states, same 304 shuffled patients."""
    def original(model, ix):
        return o.ssl_batch(model, primary, alternate, rna, device, ix)
    order = torch.randperm(len(primary), generator=torch.Generator().manual_seed(3))
    results = {}
    for label, size, fn in (("original8", 8, original), ("cached8", 8, cache.batch),
                            ("cached16", 16, cache.batch)):
        model, opt = initialize(kwargs, device, grouped=label!="original8")
        batches = m.base.patient_batches(order, size, size)
        # Warm up with the first 32 rows; benchmark is timed separately from the real run.
        for ix in batches[:32//size]:
            update(model, opt, fn, ix)
        sync(device)
        start = time.monotonic()
        for ix in batches:
            update(model, opt, fn, ix)
        sync(device)
        seconds = time.monotonic()-start
        results[label] = dict(seconds=seconds, patients=len(order), steps=len(batches),
                              patients_per_second=len(order)/seconds)
        del model, opt
    return results


def train(primary, alternate, rna, device, folder, limit=LIMIT, *, rotation=None):
    if limit < v.convergence.MIN_EPOCH or limit > LIMIT:
        raise ValueError("Invalid epoch budget")
    n = len(primary)
    cfg = v.miib.MIIB_SETTINGS
    kwargs = dict(width=primary[0].feature_dim, rna_dim=rna.shape[1], heads=cfg["heads"])
    with phase(folder, "stage_training_inputs", device):
        cache = Resident(primary, alternate, rna, device)
        if rotation is not None:
            rotation.prepare(cache, primary, alternate)
        monitor = v.convergence.Monitor(primary, rna, m.base.LENGTH)
        # Reuse the resident bags for the exact fixed monitor subset.
        watch = np.linspace(0, n-1, min(16, n), dtype=int)
        monitor.bags = [m.base.RealBag(cache.bags[0][i][0]) for i in watch]
        monitor.rna = monitor.rna.to(device)
    if device.type == "cuda" and folder.name == "fold2":
        with phase(folder, "benchmark", device), torch.random.fork_rng(devices=[device]):
            perf = benchmark(cache, kwargs, primary, alternate, rna, device)
        m.base.publish(folder / "benchmark.json", perf)
        print("Train only, disposable steps", perf, flush=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model, opt = initialize(kwargs, device)
    generator = torch.Generator().manual_seed(3)
    steps = 0
    for epoch in range(1, limit+1):
        if rotation is not None:
            cache.bags[1] = rotation.views(epoch)
        sync(device)
        started = time.time()
        start = time.monotonic()
        lr = opt.param_groups[0]["lr"]
        total = {}
        count = 0
        for ix in m.base.patient_batches(torch.randperm(n, generator=generator), BATCH, BATCH):
            for key, term in update(model, opt, cache.batch, ix).items():
                total[key] = total.get(key, 0.) + len(ix)*term.double()
            count += len(ix)
            steps += 1
        means = dict(zip(total, (torch.stack(list(total.values()))/n).tolist()))
        if count != n or means["mean_grad_norm"] <= 0 or not np.isfinite(list(means.values())).all():
            raise RuntimeError("Invalid training epoch")
        sync(device)
        updated = time.time()
        train_seconds = time.monotonic()-start
        if rotation is not None:
            cache.bags[1] = rotation.views(1)  # fixed loss always uses the original two views
        fixed = cache.fixed(model)
        with patch.object(v.miib, "encode_probe_features", fast_encode):
            check = monitor.update(fixed, monitor.representations(model, device))
        sync(device)
        monitor_seconds = time.monotonic()-start-train_seconds
        state = dict(model_kwargs=kwargs, model_state=model.state_dict(), epoch=epoch)
        if monitor.best_epoch == epoch:
            torch.save(state, folder / "encoder_best.pt")
        v.record(folder, stage="ssl", epoch=epoch, steps=steps, lr=lr, patients=count,
                 batch=BATCH, start=started, updates_end=updated, end=time.time(),
                 loss=means["miib"]+means["geometry"], fixed_train_loss=fixed,
                 train_seconds=train_seconds, monitor_seconds=monitor_seconds,
                 seconds=time.monotonic()-start, **means, **check)
        if check["stale"] in (4, 8) or epoch in (60, 75, 90):
            opt.param_groups[0]["lr"] = max(1e-6, lr/2)
        if check["stable"]:
            break
    torch.save(state, folder / "encoder_last.pt")
    selected = epoch if check["stable"] else monitor.best_epoch
    if selected != epoch:
        model.load_state_dict(torch.load(folder / "encoder_best.pt", map_location="cpu",
                                         weights_only=True)["model_state"])
    info = dict(epochs=epoch, steps=steps, selected_epoch=selected, best_epoch=monitor.best_epoch,
                best_ema=monitor.best, batch=BATCH, cache_mib=cache.cache_mib, peak_allocated_mib=peak(device),
                stop="stable" if check["stable"] else "max_epochs", final=check)
    if rotation is not None:
        info["coverage"] = rotation.coverage(selected)
    return model.eval().requires_grad_(False), info


def reference(fold):
    root = Path(os.environ.get("NOON_BASE_DIR", DEFAULT))
    folder = root / f"fold{fold}"
    row, head = o.c.reference(root, fold)
    if (row["ssl"]["selected_epoch"] != 100 or row["ssl"]["epochs"] != 100
            or row["offdiag_weight"] != o.WEIGHT or row["train"] != 304 or row["val"] != 76
            or abs(row["scores"]["four"]["c"] - EXPECTED[fold]) > 1e-8):
        raise ValueError(f"Expected original r100 result for fold {fold}")
    tag = "last" if row["ssl"]["stop"] == "stable" else "best"
    checkpoint = folder / f"encoder_{tag}.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    return row, head, checkpoint


def replay(task, folder, device, old, *, rotation=None):
    _, fold, manifest, ref, report = task
    prior, previous_head, checkpoint = reference(fold)
    if old["scores"]["four"] != prior["references"]["v2"]:
        raise ValueError("Reference mismatch")
    n = report["train_patients"]
    canonical = v.miib.encode_probe_features
    heldout = {}
    loading = time.monotonic()
    entered = time.time()

    def run(primary, alternate, rna, device, folder, limit):
        sync(device)
        with (folder / "timing.jsonl").open("a", encoding="utf8") as f:
            print(json.dumps(dict(phase="input_and_checks", start=entered, end=time.time(),
                                  seconds=time.monotonic()-loading)), file=f)
        with phase(folder, "ssl_total", device):
            return train(primary, alternate, rna, device, folder, limit, rotation=rotation)

    def capture(model, bags, rna, settings, device):
        if (len(bags) != n+report["validation_patients"] or heldout or model.training
                or any(p.requires_grad for p in model.parameters())):
            raise RuntimeError("Unexpected final encoding")
        heldout.update(bags=bags[n:], rna=rna[n:], settings=settings)
        with phase(folder, "canonical_four", device):
            return canonical(model, bags, rna, settings, device)

    def compare(features, ref, edges, folder, fold):
        with phase(folder, "cv_and_fit", device):
            best, head = o.fit_new(features, ref["train"], edges, folder)
            new_z = r.logits(features[n:].astype(float), head)
        with phase(folder, "reference_and_bootstrap", device):
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if state["epoch"] != prior["ssl"]["selected_epoch"]:
                raise ValueError("Wrong r100 checkpoint")
            model = m.base.FlexibleMIIB(**state["model_kwargs"])
            model.load_state_dict(state["model_state"])
            model.to(device).eval().requires_grad_(False)
            old_x = canonical(model, heldout["bags"], heldout["rna"], heldout["settings"], device)
            old_z = r.logits(old_x.numpy().astype(float), previous_head)
            t, e = ref["val"]
            labels = m.base.discretize_labels(t, edges)
            base, risk0 = v.metrics(old_z, t, e, labels)
            if any(abs(base[k]-prior["scores"]["four"][k]) > 1e-6 for k in ("c","nll")):
                raise ValueError("Cannot reproduce r100 baseline")
            score, risk = v.metrics(new_z, t, e, labels)
            point, draws = v._fold_delta(dict(time=t, event=e, baseline=risk0, candidate=risk),
                                         2000, np.random.default_rng(v.SEED+fold))
            if not np.isclose(point, score["c"]-base["c"]):
                raise ValueError("Inconsistent paired change")
            np.save(folder / "paired_delta.npy", draws, allow_pickle=False)
            refs = dict(**prior["references"], r100=base)
            extra = {}
            if rotation is not None and rotation.fixed is not None:
                control, ci = rotation.compare_fixed(heldout, canonical, device, t, e, labels, score, risk, fold)
                refs["fixed16"] = control
                extra["paired_vs_fixed16_ci95"] = ci
            changes = {name: {k: score[k]-b[k] for k in ("c","nll")} for name,b in refs.items()}
        return dict(selected=best, scores=dict(four=score), gap=.68-score["c"], offdiag_weight=o.WEIGHT,
                    references=refs, changes=changes, paired_vs_r100_ci95=np.nanquantile(draws,[.025,.975]).tolist(),
                    **extra)

    with patch.object(v, "train_encoder", run), patch.object(v, "compare", compare), \
            patch.object(v.miib, "encode_probe_features", capture):
        return v.run_fold(manifest, ref, report, fold, device, folder, LIMIT)


if __name__ == "__main__":
    for current in m.FOLDS:
        reference(current)
    m.main(replay, "noon234")
