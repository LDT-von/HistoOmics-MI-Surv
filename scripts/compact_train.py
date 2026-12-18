"""Shared training and scoring functions for the matched E12 reduction study."""
from functools import partial
from pathlib import Path
import time

import numpy as np
import torch

from scripts import compact_model as model
from scripts import shared4096 as s


class Training(s.SharedTraining):
    def __init__(self, sources, rna, device, arm):
        super().__init__(sources, rna, device)
        self.spec = model.ARMS[arm]

    def batch(self, net, ix, *, epoch=None):
        ids = ix.tolist()
        clean = [self.sample(i, epoch) for i in ids]
        rna = self.rna.index_select(0, ix.to(self.device))
        reference = None
        if epoch is not None:
            reference = [self.primary[i].x.unsqueeze(0) for i in ids]
        return model.objective(net, self.spec, clean, rna, reference)


def snapshot(net, kwargs, arm, epoch):
    return dict(format="FWR-C/1", arm=arm, epoch=epoch, model_kwargs=kwargs,
                model_state=model.inference_state(net.state_dict()))


def train(cache, arm, seed, folder, *, epochs=60, first=31):
    """Only training inputs enter the entire loop, including the LR scheduler."""
    if not 1 <= first <= epochs or cache.spec != model.ARMS[arm]:
        raise ValueError("Invalid run configuration")
    device = cache.device
    count = len(cache.rna)
    kwargs = dict(width=cache.sources[0].feature_dim, rna_dim=cache.rna.shape[1], heads=8)
    monitor = s.v.convergence.Monitor(cache.primary, cache.rna, s.PATCHES)
    net, opt = model.initialize(kwargs, arm, device, seed)
    generator = torch.Generator().manual_seed(3)
    started = time.monotonic()
    for epoch in range(1, epochs+1):
        totals = {}
        for ix in torch.randperm(count, generator=generator).split(cache.sizes):
            terms = s.n.update(net, opt, partial(cache.batch, epoch=epoch), ix)
            for key, value in terms.items():
                totals[key] = totals.get(key, 0.) + len(ix)*value.double()
        means = {k: v.item()/count for k, v in totals.items()}
        if not np.isfinite(list(means.values())).all() or cache.draws != epoch*count:
            raise RuntimeError("Non-finite training values or missing patient draws")
        fixed = cache.fixed(net)
        diagnostics = monitor.representations(net, device)
        track = monitor.update(fixed, diagnostics)
        if epoch >= first:
            torch.save(snapshot(net, kwargs, arm, epoch), folder / f"epoch_{epoch}.pt")
        lr = opt.param_groups[0]["lr"]
        variances = list(diagnostics["cls_variance"].values())
        s.v.record(folder, stage="ssl", arm=arm, epoch=epoch, lr=lr, fixed_loss=fixed,
                   variance_FWRC=variances, seconds=round(time.monotonic()-started, 2), **means)
        if track["stale"] in (4, 8) or epoch in (60, 75, 90):
            opt.param_groups[0]["lr"] = max(1e-6, lr/2)
    return dict(steps=epochs*len(cache.sizes), draws=cache.draws,
                parameters=sum(x.numel() for x in net.parameters()),
                frozen_parameters=sum(x.numel() for x in model.inference_state(net.state_dict()).values()),
                seconds=time.monotonic()-started)


@torch.no_grad()
def encode(net, bags, rna, device, group=4):
    if net.training or any(p.requires_grad for p in net.parameters()):
        raise ValueError("Encoder must be frozen")
    features = []
    for start in range(0, len(bags), group):
        path = [b.x.unsqueeze(0).to(device) for b in bags[start:start+group]]
        genes = rna[start:start+group].to(device)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type=="cuda"):
            features.append(net.four_cls(path, genes).float().cpu())
    return torch.cat(features).numpy().astype(float)


def fit(features, train, edges, *, blocks=4):
    t, e = train
    y = s.base.discretize_labels(t, edges)
    rank = s.n.r
    grid = rank.choose(features, t, e, y, blocks=blocks, guard=True)
    best = grid[0]
    head = rank.solve(rank.design(features, blocks=blocks, guard=True),
                      t, e, y, best["factor"], best["alpha"], blocks=blocks)
    return head, grid


def evaluate(features, head, val, edges):
    t, e = val
    scores, risk = s.v.metrics(s.n.r.logits(features, head), t, e, s.base.discretize_labels(t, edges))
    if not 0 <= scores["c"] <= 1 or not np.isfinite(scores["nll"]):
        raise ValueError("Invalid validation score")
    return scores, risk


def restore(path, device, arm, epoch):
    state = torch.load(Path(path), map_location="cpu", weights_only=True)
    if (state["format"], state["arm"], state["epoch"]) != ("FWR-C/1", arm, epoch):
        raise ValueError("Wrong frozen encoder")
    return model.frozen(state["model_kwargs"], state["model_state"], device)
