"""Prespecified E5 and E9-E14 ablations of the protected fourth block."""
import math

from scripts import shared4096 as s
import torch
from torch import nn
from torch.nn import functional as F

tr = s.transfer
# Order is part of the protocol. No user-supplied weights or fold overrides.
ARMS = {
    "E5": ("Product", True, True, .25),
    "E9": ("No offdiag", True, True, 0.),
    "E10": ("Replace S", False, False, 0.),
    "E11": ("MIIB", True, False, 0.),
    "E12": ("Sum", True, True, .25),
    "E13": ("Random frozen", True, True, .25),
    "E14": ("Joint gradients", True, True, .25),
}
SPECS = {k: dict(label=label, old_synergy=old, geometry=geo, offdiag=off, kernel="none",
                 fusion="sum" if k == "E12" else "product",
                 stop_gradient=k != "E14", train_interaction=k != "E13")
         for k, (label, old, geo, off) in ARMS.items()}
OLD_TERMS = ("diversity", "synergy_alignment", "synergy_entropy")


def reserve_initialization_draws(width):
    """Advance the CPU generator past v1's unused pool, without creating any old layer.

    Same draws as FullQueryPool: CLS, Linear resets + QKV Xavier (uniform),
    then four normally initialized weights. Checked against v1 for all shared
    tensors and post-init RNG; draws are discarded immediately.
    """
    d = width
    torch.empty(d).normal_()
    torch.empty(12*d*d + 6*d).uniform_()
    for size in (3, 1, 4, 4):
        torch.empty(size*d*d).normal_()


class Replacement(s.SharedMIIB):
    """E10 contains only Fusion, the original projector, and the new interaction."""
    def __init__(self, width, rna_dim, heads):
        nn.Module.__init__(self)
        self.width = width
        self.rna_tokens = math.ceil(rna_dim / width)
        self.path_type = nn.Parameter(torch.zeros(1, 1, width))
        self.rna_type = nn.Parameter(torch.empty(1, self.rna_tokens, width))
        nn.init.normal_(self.rna_type, std=.02)
        self.fusion = s.v.miib.FullQueryPool(width, heads)
        reserve_initialization_draws(width)
        self.project = nn.Sequential(nn.Linear(width, 2*width), nn.BatchNorm1d(2*width), nn.ReLU(),
                                     nn.Linear(2*width, 2*width), nn.BatchNorm1d(2*width), nn.ReLU(),
                                     nn.Linear(2*width, width))
        with torch.random.fork_rng(devices=[]):
            self.interaction = tr.SynergyTransfer(width, heads)

    def ssl_view(self, path, rna, sigma, *, return_cls, return_tokens):
        s.require(return_cls and return_tokens and isinstance(path, s.v.RegionBatch), "E10 paired views required")
        path = [p + sigma*torch.randn_like(p) + self.path_type for p in path.next_view()]
        rna = self.rna_input(rna + sigma*torch.randn_like(rna))
        w, r, f = self.path_readout(self.fusion, path), self.fusion(rna), self.path_readout(self.fusion, path, rna)
        projected = tuple(F.normalize(self.project(z).float(), dim=1) for z in (w, r, f))
        return projected, torch.cat((f, w, r), dim=1), (path, rna)


class SumMIIB(s.SharedMIIB):
    def clean_synergy(self, path, rna):
        branch = self.interaction
        factors = [tr.checkpoint(branch.wsi, p.detach(), use_reentrant=False)
                   if torch.is_grad_enabled() else branch.wsi(p.detach()) for p in path]
        z = torch.cat(factors, 0) + branch.rna(rna.detach())
        return branch.scale * F.normalize(z, dim=-1, eps=1e-6)


class JointMIIB(s.SharedMIIB):
    def clean_synergy(self, path, rna):
        return self.interaction(path, rna)


def encoder(arm):
    return {"E10": Replacement, "E12": SumMIIB, "E14": JointMIIB}.get(arm, s.SharedMIIB)


def initialize(arm, kwargs, device):
    torch.manual_seed(s.SEED)
    model = encoder(arm)(**kwargs).to(device).train()
    if arm == "E13":
        model.interaction.requires_grad_(False)
    return model, torch.optim.AdamW(model.parameters(), lr=s.CONFIG["lr"], weight_decay=s.CONFIG["weight_decay"])


def update(model, opt, batch, ix):
    if next(model.interaction.parameters()).requires_grad:
        return s.update(model, opt, batch, ix)
    terms = s.n.update(model, opt, batch, ix)
    s.require(all(p.grad is None for p in model.interaction.parameters()), "Frozen gradient")
    z = terms["miib"].new_zeros(())
    return dict(terms, transfer_grad_wsi=z, transfer_grad_rna=z)


def three_loss(views, cfg):
    """Six W/R/F terms with v1 denominators. No S forward, alignment, entropy or diversity."""
    a, b = views
    s.require(len(a) == len(b) == 3, "Unexpected old synergy block in E10")
    alignment = sum((z*target[2]).sum(1).mean() for view, target in ((a, b), (b, a)) for z in view)/6
    entropy = sum(s.v.miib.entropy_gradient(z) for view in views for z in view)/6
    return -alignment - cfg["entropy_weight"]*entropy, dict(alignment=alignment.detach(), entropy=entropy.detach())


def transfer_loss(outputs, sources, mode):
    """v1 transfer loss with the prespecified kernel ablations. FP64 outside autocast."""
    c, a, b = outputs
    n, d = c.shape
    s.require(n >= 4 and a.shape == b.shape == c.shape, "Invalid transfer batch")
    z = torch.cat(outputs).double()
    gram = (-tr._squared_distances(z @ z.T)/(2*d)).exp()
    row_c, row_a, row_b = gram.split(n)
    kc, kca, kcb = row_c.split(n, dim=1)
    _, ka, kab = row_a.split(n, dim=1)
    kb = row_b[:, 2*n:]
    spread = 1 - tr._off_diagonal(kc).sum()/(n*(n-1))
    error = (1.5 + .5*kab.diagonal() - kca.diagonal() - kcb.diagonal()).mean()
    paired = ka*kb
    full = kc + paired + kc*paired
    kernel = {"none": None, "individual": kc+ka+kb, "joint": kc+paired,
              "scaled": 1.5*(kc+paired), "full": full}[mode]
    # Report a common diagnostic for all arms, including E5. No E5 HSIC gradient.
    with torch.no_grad():
        dx, dy = (tr.unbiased_hsic(full, k) for k in sources)
    if kernel is None:
        hx = hy = c.new_zeros((), dtype=torch.float64)
        extra = error - spread
    else:
        hx, hy = (tr.unbiased_hsic(kernel, k) for k in sources)
        extra = error - spread + tr.LEAKAGE_WEIGHT*(hx+hy)
    return extra, dict(transfer_error=error.detach(), spread=spread.detach(),
                       hsic_wsi=hx.detach(), hsic_rna=hy.detach(), full_hsic_wsi=dx, full_hsic_rna=dy,
                       synergy_loss=extra.detach())


class Training(s.SharedTraining):
    def __init__(self, sources, rna, device, arm):
        super().__init__(sources, rna, device)
        self.arm = arm
        self.spec = SPECS[arm]

    def batch(self, model, ix, *, epoch=None):
        spec = self.spec
        s.require(hasattr(model, "synergy") == spec["old_synergy"], "Wrong old synergy branch")
        s.require(len(ix) in self.sizes, "Invalid patient batch")
        ids = ix.tolist()
        clean = [self.sample(i, epoch) for i in ids]
        path = s.v.RegionBatch(clean, clean)
        rna = self.rna.index_select(0, ix.to(self.device))
        cfg = s.v.miib.MIIB_SETTINGS
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=rna.is_cuda):
            views, cls, tokens = zip(*(model.ssl_view(path, rna, cfg["view_noise"], return_cls=True,
                                                      return_tokens=True) for _ in range(2)))
        s.require(path.calls == 2 and all(a is b for a, b in zip(path, path.alternate)), "Invalid views")
        loss, terms = (s.n.paired_loss if spec["old_synergy"] else three_loss)(views, cfg)
        original = off = loss.new_zeros(())
        if spec["offdiag"]:
            stats = [torch.std_mean(x[0], dim=0, unbiased=False) for x in clean]
            std, mean = [torch.stack(xs) for xs in zip(*stats)]
            original, off = s.n.geometry(cls, std, mean, rna)
        elif spec["geometry"]:
            original = s.v.miib.cls_geometry_loss(cls, path, rna)
        geom = original + spec["offdiag"]*off
        backbone = loss + geom
        diag = dict(miib=loss.detach(), geometry=geom.detach(), original_geometry=original.detach(),
                    offdiag=off.detach(), backbone_loss=backbone.detach(), **terms)
        if epoch is None and not torch.is_grad_enabled():
            # Monitor only the active backbone loss, never the transfer loss or validation.
            return backbone, diag
        reference = [self.primary[i].x.unsqueeze(0) for i in ids]
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=rna.is_cuda):
            with torch.set_grad_enabled(self.arm == "E14" and torch.is_grad_enabled()):
                fixed = [p + model.path_type for p in reference], model.rna_input(rna)
            outputs = tuple(model.clean_synergy(*pair) for pair in (fixed, *tokens))
        extra, aux = transfer_loss(outputs, tr.source_kernels(reference, rna), spec["kernel"])
        if self.arm == "E13":
            aux["synergy_loss"] = extra.new_zeros(())
            return backbone, {**diag, **aux}
        return backbone + extra, {**diag, **aux}
