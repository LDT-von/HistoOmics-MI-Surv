"""A shared encoder and mutually exclusive single-interaction alternatives."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from scripts import compact_model as compact


def bag_pool(pool, bags, genes=None):
    if isinstance(bags, list):
        return compact.base.SharedMIIB.path_readout(pool, bags, genes)
    return pool(bags if genes is None else torch.cat((bags, genes), dim=1))


READOUTS = {
    "WR": ("W", "R"),
    "FWR": ("F", "W", "R"),
    "FWRC_add": ("F", "W", "R", "add"),
    "WRC_add": ("W", "R", "add"),
    "FWRC_mul": ("F", "W", "R", "mul"),
    "WRC_mul": ("W", "R", "mul"),
    "WRC_direct": ("W", "R", "direct"),
    "WRC_proj": ("W", "R", "proj"),
}


class Trunk(nn.Module):
    """F, W, R share a single pool. There is no auxiliary S encoder."""

    def __init__(self, width, rna_dim, heads):
        super().__init__()
        self.width = width
        self.rna_tokens = math.ceil(rna_dim / width)
        self.path_type = nn.Parameter(torch.zeros(1, 1, width))
        self.rna_type = nn.Parameter(torch.empty(1, self.rna_tokens, width))
        nn.init.normal_(self.rna_type, std=.02)
        self.fusion = compact.base.v.miib.FullQueryPool(width, heads)
        self.project = nn.Sequential(
            nn.Linear(width, 2 * width), nn.BatchNorm1d(2 * width), nn.ReLU(),
            nn.Linear(2 * width, 2 * width), nn.BatchNorm1d(2 * width), nn.ReLU(),
            nn.Linear(2 * width, width),
        )

    rna_input = compact.Encoder.rna_input

    def forward(self, patches, rna, *, joint=True):
        path = ([p + self.path_type for p in patches] if isinstance(patches, list)
                else patches + self.path_type)
        genes = self.rna_input(rna)
        features = {"W": bag_pool(self.fusion, path), "R": self.fusion(genes)}
        if joint:
            features["F"] = bag_pool(self.fusion, path, genes)
        return features, (path, genes)


def normalize(x):
    return math.sqrt(x.shape[-1]) * F.normalize(x.float(), dim=-1, eps=1e-6)


class Interaction(nn.Module):
    """One C per model, computed either from tokens or from pooled W and R."""

    def __init__(self, kind, width, heads, bottleneck=128):
        super().__init__()
        self.kind = kind
        if kind in ("add", "mul"):
            self.wsi = compact.FactorPool(width, heads)
            self.rna = compact.FactorPool(width, heads)
        elif kind == "proj":
            def projection():
                return nn.Sequential(nn.Linear(width, bottleneck, bias=False), nn.GELU(),
                                     nn.Linear(bottleneck, width, bias=False), nn.Tanh())
            self.wsi = projection()
            self.rna = projection()
        elif kind != "direct":
            raise ValueError(kind)

    def forward(self, features, tokens):
        if self.kind in ("add", "mul"):
            x, y = tokens
        else:
            x, y = features["W"], features["R"]
        a = [p.detach() for p in x] if isinstance(x, list) else x.detach()
        b = y.detach()
        if self.kind != "direct":
            a, b = bag_pool(self.wsi, a).float(), self.rna(b).float()
        return normalize(a + b if self.kind == "add" else a * b)


def initialize(width, rna_dim, heads, device, seed=13):
    torch.manual_seed(seed)
    trunk = Trunk(width, rna_dim, heads).to(device)
    # Each experiment has independent weights. Match initial factors for + and ×.
    candidates = {}
    for kind in ("add", "mul", "proj", "direct"):
        if not any(kind in blocks for blocks in READOUTS.values()):
            continue
        with torch.random.fork_rng(devices=[]):
            candidates[kind] = Interaction(kind, width, heads).to(device)
    return trunk, candidates


def train_batch(trunk, candidates, optimizers, path, rna):
    """Reuse the *same* two noisy views. No candidate gradient enters the trunk."""
    for optimizer in optimizers.values():
        optimizer.zero_grad(set_to_none=True)
    views, projections, blocks = [], [], []
    def noisy(x):
        return x + .2 * torch.randn_like(x)

    with torch.autocast(rna.device.type, dtype=torch.bfloat16, enabled=rna.is_cuda):
        for _ in range(2):
            augmented = [noisy(p) for p in path] if isinstance(path, list) else noisy(path)
            features, tokens = trunk(augmented, noisy(rna))
            views.append((features, tokens))
            projections.append(tuple(F.normalize(trunk.project(features[k]).float(), dim=1)
                                     for k in ("W", "R", "F")))
            blocks.append(tuple(features[k] for k in ("F", "W", "R")))
    bags = path if isinstance(path, list) else path.split(1)
    loss, _ = compact.backbone_loss(compact.ARMS["compact"], projections, blocks, bags, rna)
    loss.backward()
    # Evaluate clean factors before stepping. A separate autocast context prevents
    # the no-grad forward from caching detached copies of trainable weights.
    with torch.no_grad(), torch.autocast(rna.device.type, dtype=torch.bfloat16, enabled=rna.is_cuda):
        clean = trunk(path, rna, joint=False)
    losses = {"trunk": loss.detach()}
    for kind, branch in candidates.items():
        if kind == "direct":
            continue
        with torch.autocast(rna.device.type, dtype=torch.bfloat16, enabled=rna.is_cuda):
            outputs = [branch(*view) for view in (clean, *views)]
        error, spread = compact.stability(*outputs)
        extra = error - spread
        extra.backward()
        losses[kind] = extra.detach()
    if not torch.isfinite(torch.stack(list(losses.values()))).all():
        raise FloatingPointError("Invalid training objective")
    for key, optimizer in optimizers.items():
        model = trunk if key == "trunk" else candidates[key]
        torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True)
        optimizer.step()
    return losses


def parameter_count(trunk, candidates, model):
    count = sum(p.numel() for k, p in trunk.named_parameters() if not k.startswith("project."))
    for block in READOUTS[model]:
        if block in candidates:
            count += sum(p.numel() for p in candidates[block].parameters())
    return count


@torch.no_grad()
def encode(trunk, candidates, patches, rna, models):
    required = {block for model in models for block in READOUTS[model]}
    outputs = []
    for path, genes in zip(patches.split(16), rna.split(16), strict=True):
        with torch.autocast(rna.device.type, dtype=torch.bfloat16, enabled=rna.is_cuda):
            features, tokens = trunk(path, genes, joint="F" in required)
            for kind in required.intersection(candidates):
                features[kind] = candidates[kind](features, tokens)
        outputs.append({k: v.float().cpu() for k, v in features.items()})
    return {k: torch.cat([row[k] for row in outputs]).numpy().astype(float) for k in required}
