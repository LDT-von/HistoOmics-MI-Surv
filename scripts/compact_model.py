"""E12 and its nested ablations. Survival features always have order F, W, R, C."""
from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from scripts import shared4096 as base


@dataclass(frozen=True)
class Objective:
    synergy: bool = False
    offdiag: bool = False
    geometry: bool = True
    alignment: bool = True
    entropy: bool = True
    consistency: bool = True
    spread: bool = True


ARMS = {
    "E12": Objective(synergy=True, offdiag=True),
    "E15": Objective(synergy=True),
    "no_s": Objective(offdiag=True),
    "compact": Objective(),
    "no_geometry": Objective(geometry=False),
    "no_entropy": Objective(entropy=False),
    "geometry_only": Objective(alignment=False, entropy=False),
    "D_only": Objective(spread=False),
    "V_only": Objective(consistency=False),
}


class FactorPool(nn.Module):
    """E12's independent token weights and head-specific value channels."""

    def __init__(self, width, heads):
        super().__init__()
        self.score = nn.Linear(width, heads, bias=False)
        self.value = nn.Linear(width, width, bias=False)

    def forward(self, tokens):
        weights = self.score(tokens).float().softmax(dim=1)
        values = self.value(tokens).unflatten(-1, (weights.size(-1), -1))
        return (weights.unsqueeze(-1) * values.float()).sum(dim=1).flatten(1).tanh()


class AdditivePool(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.wsi = FactorPool(width, heads)
        self.rna = FactorPool(width, heads)
        self.scale = math.sqrt(width)

    def forward(self, path, genes):
        # Stop gradients at the token boundary, including the learned type embeddings.
        if torch.is_grad_enabled():
            rows = [checkpoint(self.wsi, p.detach(), use_reentrant=False) for p in path]
        else:
            rows = [self.wsi(p) for p in path]
        summed = torch.cat(rows, dim=0) + self.rna(genes.detach())
        return self.scale * F.normalize(summed, dim=-1, eps=1e-6)


class Encoder(nn.Module):
    """The complete inference graph, without a projector or an auxiliary S."""

    def __init__(self, width, rna_dim, heads):
        super().__init__()
        self.width = width
        self.rna_tokens = math.ceil(rna_dim / width)
        self.path_type = nn.Parameter(torch.zeros(1, 1, width))
        self.rna_type = nn.Parameter(torch.zeros(1, self.rna_tokens, width))
        self.fusion = base.v.miib.FullQueryPool(width, heads)
        self.additive = AdditivePool(width, heads)

    rna_input = base.v.miib.FullQueryMIIB.rna_input
    path_readout = staticmethod(base.SharedMIIB.path_readout)

    def four_cls(self, path, rna):
        path = [p + self.path_type for p in path]
        genes = self.rna_input(rna)
        return torch.cat((
            self.path_readout(self.fusion, path, genes),
            self.path_readout(self.fusion, path),
            self.fusion(genes),
            self.additive(path, genes),
        ), dim=1)


def initialize(kwargs, arm, device, seed=13):
    """Match v1's CPU initialization stream, then discard unused modules before training."""
    spec = ARMS[arm]
    torch.manual_seed(seed)
    model = TrainingEncoder(**kwargs)
    if not spec.synergy:
        del model.synergy
    if not spec.alignment:
        del model.project
    with torch.random.fork_rng(devices=[]):
        model.additive = AdditivePool(kwargs["width"], kwargs["heads"])
    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=base.CONFIG["lr"],
                            weight_decay=base.CONFIG["weight_decay"])
    return model, opt


class TrainingEncoder(base.SharedMIIB):
    """Training and monitoring use the same prediction path as the exported model."""

    four_cls = Encoder.four_cls


def inference_state(state):
    """Accept Phase4 E12 (interaction) and Pair8/STAD E12 (additive) checkpoints."""
    use_additive = any(k.startswith("additive.") for k in state)
    result = {}
    for key, tensor in state.items():
        if key in ("path_type", "rna_type") or key.startswith(("fusion.", "additive.")):
            result[key] = tensor
        elif key.startswith("interaction.") and not use_additive:
            result["additive." + key.removeprefix("interaction.")] = tensor
    return result


def frozen(kwargs, state, device):
    with torch.random.fork_rng(devices=[]):
        encoder = Encoder(**kwargs)
    encoder.load_state_dict(inference_state(state), strict=True)
    return encoder.to(device).eval().requires_grad_(False)


def stability(reference, first, second):
    """Kernel centroid error and unbiased sample variance of the reference embeddings."""
    n, d = reference.shape
    if n < 2 or first.shape != reference.shape or second.shape != reference.shape:
        raise ValueError("Expected three matched batches with at least two patients")
    z = torch.cat((reference, first, second)).double()
    gram = z @ z.T
    norms = gram.diagonal()
    squared = (norms[:, None] + norms[None, :] - 2 * gram).clamp_min(0)
    k = (-squared / (2 * d)).exp()
    cc, ca, cb = k[:n].split(n, dim=1)
    ab = k[n:2*n, 2*n:]
    error = (1.5 + .5*ab.diagonal() - ca.diagonal() - cb.diagonal()).mean()
    spread = 1 - (cc - cc.diagonal().diag()).sum() / (n * (n - 1))
    return error, spread


def geometry_three(blocks, std, mean, rna, offdiag):
    """Retain the original 1/8 weight per G summand when dropping the two S terms."""
    geom = base.n.o
    gram = base.v.miib.centered_unit_gram
    with torch.no_grad():
        w = geom.unit(gram(std) + gram(mean))
        r = gram(rna.clamp(-5., 5.))
        targets = (geom.unit(w+r), w, r)
    terms = [1 - (gram(x)*t).sum() for view in blocks for x, t in zip(view, targets, strict=True)]
    match = torch.stack(terms).sum() / 8
    if not offdiag:
        return match, match.new_zeros(())
    with torch.no_grad():
        w = geom.unit(geom.relation(std) + geom.relation(mean))
        r = geom.relation(rna.clamp(-5., 5.))
        targets = torch.stack([geom.unit(w+r), w, r])
    rows = torch.stack([torch.stack(view) for view in blocks])
    extra = 1 - (geom.relation(rows) * targets).sum(dim=(-2, -1)).mean()
    return match, extra


def view(model, path, rna, sigma):
    tokens = [p + sigma*torch.randn_like(p) + model.path_type for p in path]
    genes = model.rna_input(rna + sigma*torch.randn_like(rna))
    w = model.path_readout(model.fusion, tokens)
    r = model.fusion(genes)
    f = model.path_readout(model.fusion, tokens, genes)
    features = (w, r, f)
    if hasattr(model, "synergy"):
        features += (model.path_readout(model.synergy, tokens, genes),)
    projected = ()
    if hasattr(model, "project"):
        projected = tuple(F.normalize(model.project(x).float(), dim=1) for x in features)
    return projected, (f, w, r, *features[3:]), (tokens, genes)


def backbone_loss(spec, projected, blocks, path, rna):
    cfg = base.v.miib.MIIB_SETTINGS
    zero = rna.new_zeros(())
    alignment = geometry = off = zero
    if spec.synergy:
        alignment, _ = base.n.paired_loss(projected, cfg)
    elif spec.alignment:
        left, right = projected
        alignment = -sum((z*target[2]).sum(1).mean() for source, target in
                         ((left, right), (right, left)) for z in source) / 6
        if spec.entropy:
            entropy = sum(base.v.miib.entropy_gradient(z) for group in projected for z in group) / 6
            alignment = alignment - cfg["entropy_weight"] * entropy
    if spec.geometry:
        stats = [torch.std_mean(x[0], dim=0, unbiased=False) for x in path]
        std, mean = [torch.stack(xs) for xs in zip(*stats)]
        if spec.synergy:
            cls = [torch.cat(row, 1) for row in blocks]
            if spec.offdiag:
                geometry, off = base.n.geometry(cls, std, mean, rna)
            else:
                geometry = base.v.miib.cls_geometry_loss(cls, path, rna)
        else:
            geometry, off = geometry_three(blocks, std, mean, rna, spec.offdiag)
    loss = alignment + (geometry + .25*off)
    return loss, dict(view_loss=alignment.detach(), geometry=geometry.detach(), offdiag=off.detach())


def objective(model, spec, clean, rna, reference):
    """None for reference is the fixed training-only LR monitor, with no additive loss."""
    cfg = base.v.miib.MIIB_SETTINGS
    with torch.autocast(rna.device.type, dtype=torch.bfloat16, enabled=rna.is_cuda):
        projected, blocks, tokens = zip(*(view(model, clean, rna, cfg["view_noise"]) for _ in range(2)))
    loss, terms = backbone_loss(spec, projected, blocks, clean, rna)
    terms["backbone"] = loss.detach()
    if reference is None:
        return loss, terms
    with torch.autocast(rna.device.type, dtype=torch.bfloat16, enabled=rna.is_cuda):
        with torch.no_grad():
            fixed = [p + model.path_type for p in reference], model.rna_input(rna)
        outputs = [model.additive(*pair) for pair in (fixed, *tokens)]
    error, spread = stability(*outputs)
    extra = spec.consistency*error - spec.spread*spread
    return loss + extra, dict(terms, D=error.detach(), V=spread.detach(), additive=extra.detach())
