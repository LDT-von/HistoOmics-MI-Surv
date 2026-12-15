"""Training-only S loss for the locked two-view MIIB. No outcomes or validation inputs."""
import math
from dataclasses import dataclass

import numpy as np
import torch

from scripts import noon234 as n

SIGMA = .2
RIDGE_FLOOR = .05
BLOCK = 2*n.BATCH
# Match a width-16 vector in the synthetic construction under repeated coordinates.
REFERENCE_WIDTH = 16


def _distances(x):
    d = x.square().sum(1, keepdim=True)
    return (d + d.T - 2*(x @ x.T)).clamp_min(0.)


def _s_kernel(s):
    return torch.exp(-_distances(s)/(8*SIGMA**2))


def _anchor(x):
    x = x.detach().to(device="cpu", dtype=torch.float64)
    d = _distances(x)
    med = d[torch.triu(torch.ones_like(d, dtype=torch.bool), 1)].median()
    if not torch.isfinite(d).all() or med <= 1e-12:
        raise ValueError("Invalid training anchor or degenerate median distance")
    k = torch.exp(-.5*d/med)
    k.fill_diagonal_(1.)
    return k, float(med.sqrt())


@dataclass(frozen=True)
class Window:
    h: torch.Tensor
    residual: torch.Tensor
    ux: torch.Tensor
    uy: torch.Tensor
    ridge: float
    dimension: float
    spectral_spread: float


class TrainingKernels:
    """Fixed bandwidths on training inputs only. Store two n by n CPU Gram matrices."""
    def __init__(self, mean, clean):
        if mean.ndim != 2 or clean.ndim != 2 or len(mean) != len(clean) or len(mean) < 4:
            raise ValueError("Aligned pathology and RNA anchors required")
        self.kx, self.path_scale = _anchor(mean)
        self.ky, self.rna_scale = _anchor(clean.detach().clamp(-5., 5.))

    def window(self, ix, device):
        idx = torch.as_tensor(ix, device="cpu")
        count = len(idx)
        if (idx.ndim != 1 or idx.dtype != torch.long or count < 4 or idx.unique().numel() != count
                or int(idx.min()) < 0 or int(idx.max()) >= len(self.kx)):
            raise ValueError("Expect distinct, in-range training rows")
        kx, ky = (k[idx][:, idx] for k in (self.kx, self.ky))
        unit = torch.eye(count, dtype=torch.float64)
        h = unit - 1./count
        k = h @ (kx+ky) @ h
        k = .5*(k+k.T)
        # Remove the constant eigenmode. A fixed tiny ridge suppresses nearly
        # every direction when high-dimensional source kernels approach identity.
        values = torch.linalg.eigvalsh(k)[1:]
        ridge = max(RIDGE_FLOOR, float(values.median()))
        residual = ridge * torch.linalg.solve(k+ridge*unit, h)
        spread = float((values[-1]-values[0]) / (values.mean()+1.e-12))
        if not torch.isfinite(residual).all() or values[0] < -1.e-7:
            raise FloatingPointError("Invalid additive kernel")
        return Window(*(a.to(device) for a in (h, residual, n.o.u_center(kx), n.o.u_center(ky))),
                      ridge, float(residual.trace()), spread)


def smooth_loss(s1, s2, w):
    """Both arguments are complete, same-order, PRE-projection S matrices."""
    if (s1.ndim != 2 or s1.shape != s2.shape or s1.shape[1] < 1
            or w.h.shape != (len(s1),len(s1)) or len(s1)<4):
        raise ValueError("Paired S matrices do not match window")
    with torch.autocast(device_type=s1.device.type, enabled=False):
        scale = math.sqrt(REFERENCE_WIDTH/s1.shape[1])
        a, b = s1.double()*scale, s2.double()*scale
        shared = w.residual @ ((a+b)/2)
        energy = shared.square().sum(1).mean()
        # Two nonnegative pieces equal the mean squared residual to 'shared'
        # over both views. This includes disagreement exactly once.
        additive = (w.h @ ((a+b)/2)-shared).square().sum(1).mean()
        mismatch = (w.h @ ((a-b)/2)).square().sum(1).mean()
        nuisance = torch.log1p((additive+mismatch)/SIGMA**2)
        floor = torch.relu(math.log(10.)-torch.log1p(energy/SIGMA**2))
        k = (_s_kernel(a)+_s_kernel(b))/2
        us = n.o.u_center(k)
        hx, hy = [(us*u).sum()/(len(a)*(len(a)-3)) for u in (w.ux,w.uy)]
        loss = nuisance+floor+hx+hy
        device = energy.device
        info = dict(s_loss=loss, s_energy=energy, s_additive=additive, s_disagreement=mismatch,
                    s_nuisance=nuisance, s_floor=floor, hsic_wsi=hx, hsic_rna=hy,
                    s_kernel_off_mean=(k.sum()-k.trace())/(len(a)*(len(a)-1)),
                    s_ridge=torch.tensor(w.ridge,device=device,dtype=torch.float64),
                    residual_df=torch.tensor(w.dimension,device=device,dtype=torch.float64),
                    kernel_spread=torch.tensor(w.spectral_spread,device=device,dtype=torch.float64))
    return loss, {key:value.detach() for key,value in info.items()}


def shared_terms(views):
    """The unchanged W/R/F cross-view alignment and vMF entropy. No S projection gradient."""
    left, right = views
    a = sum((x * y[2]).sum(1).mean()
            for view,y in ((left,right),(right,left)) for x in view[:3])/6
    features = torch.stack([x for view in views for x in view[:3]])
    with torch.no_grad():
        z = features.double()
        gram = z @ z.transpose(-1,-2)
        distance = (1.-gram).flatten(1)
        tau = distance.topk(distance.shape[1]//2,dim=1).values[:,-1].clamp_min(.1)[:,None,None]
        kernel = (gram/tau).exp()
        rhs = kernel.sum(-1, keepdim=True)*z/tau
        kernel.diagonal(dim1=-2, dim2=-1).add_(.01)
        score = torch.linalg.solve(kernel,rhs)
    entropy = (score.to(features)*features).sum(-1).mean()
    with torch.no_grad():
        sf = ((left[3]*right[2]).sum(1).mean()+(right[3]*left[2]).sum(1).mean())/2
        sr = torch.stack([(view[3]*z).sum(1) for view in views for z in view[:2]])
        excess = sr-n.v.miib.MIIB_SETTINGS["diversity_margin"]
        stats = dict(alignment=a.detach(),entropy=entropy.detach(),projected_sf=sf,
                     projected_hinge_rate=(excess>0).double().mean(),projected_diversity=2*excess.relu().mean())
    return -a-n.v.miib.MIIB_SETTINGS["entropy_weight"]*entropy, stats


def context_views(model, path, clean):
    """Replay just the S computation of ssl_view, including its two independent noise streams.

    No call to the projection BatchNorm. This does not alter any running state.
    """
    sigma = n.v.miib.MIIB_SETTINGS["view_noise"]
    out = []
    for _ in range(2):
        current = [x+sigma*torch.randn_like(x)+model.path_type for x in path.next_view()]
        rna = model.rna_input(clean+sigma*torch.randn_like(clean))
        out.append(model.path_readout(model.synergy,current,rna))
    if path.calls != 2:
        raise RuntimeError("Both paired context views required")
    return out


def _rng(device):
    return (torch.cuda.get_rng_state(device) if device.type=="cuda" else torch.random.get_rng_state())


def _restore(state,device):
    if device.type=="cuda":
        torch.cuda.set_rng_state(state,device)
    else:
        torch.random.set_rng_state(state)


def gradient_probe(model, s_loss, geometry, shared):
    """One actual training update, no gradients accumulated or optimizer decisions."""
    params = list(model.named_parameters())
    groups = {name:[i for i,(key,p) in enumerate(params) if key.split(".")[0]==name]
              for name in ("synergy","fusion","project","path_type","rna_type")}
    groups["all"] = list(range(len(params)))
    vecs = []
    for term in (s_loss,geometry,shared):
        grad = torch.autograd.grad(term,[p for _,p in params],retain_graph=True,allow_unused=True)
        vecs.append([None if x is None else x.detach().float() for x in grad])
    report = {}
    for key,ids in groups.items():
        def dot(i,j):
            return float(sum((vecs[i][k]*vecs[j][k]).sum() for k in ids
                             if vecs[i][k] is not None and vecs[j][k] is not None))
        norms = [math.sqrt(dot(i,i)) for i in range(3)]
        def angle(i,j):
            den = norms[i]*norms[j]
            if den==0:
                return None
            return math.degrees(math.acos(max(-1.,min(1.,dot(i,j)/den))))
        report[key] = dict(residual=norms[0],geometry=norms[1],shared=norms[2],
                           residual_geometry_degrees=angle(0,1),residual_shared_degrees=angle(0,2))
    if (report["synergy"]["residual"]<=0 or report["fusion"]["residual"]!=0
            or report["project"]["residual"]!=0):
        raise RuntimeError("Wrong gradient routing for S")
    return report


class ResidualResident(n.Resident):
    """Cyclic adjacent pairs of batches. Both use current weights and both participate in autograd."""
    def __init__(self,primary,alternate,rna,device):
        super().__init__(primary,alternate,rna,device)
        self.kernels = TrainingKernels(self.mean,self.rna)
        self.order_rng = torch.Generator(device="cpu").manual_seed(3)
        self.orders = None
        self.monitoring = False
        self.position = 0
        self.epoch = 0
        self.fixed_windows = {}
        self.probes = []
        self.monitor_rows = []
        if len(self.rna)<BLOCK:
            raise ValueError("Two full batches required")

    def _select(self,ix):
        orders = self.orders
        if self.position==0:
            if self.monitoring:
                orders = self.fixed_order
            else:
                staged = torch.Generator(device="cpu").set_state(self.order_rng.get_state())
                order = torch.randperm(len(self.rna),generator=staged)
                orders = n.m.base.patient_batches(order,n.BATCH,n.BATCH)
        if not torch.equal(orders[self.position],ix) or len(ix)!=n.BATCH:
            raise RuntimeError("Anchor order differs from locked rotation")
        k = (self.position+1) % len(orders)
        other = orders[k]
        both = torch.cat((ix,other))
        if both.unique().numel()!=BLOCK:
            raise RuntimeError("Training row repeated across two adjacent batches")
        if self.monitoring and self.position in self.fixed_windows:
            w = self.fixed_windows[self.position]
        else:
            w = self.kernels.window(both,self.device)
            if self.monitoring:
                self.fixed_windows[self.position] = w
        if self.position==0:
            self.orders = orders
            self.start_rng = _rng(self.device)
            if not self.monitoring:
                self.epoch += 1
                self.order_rng.set_state(staged.get_state())
        return k,other,w

    def _inputs(self,ix):
        ids = ix.tolist()
        path = n.v.RegionBatch(*([bags[i] for i in ids] for bags in self.bags))
        return path,self.rna.index_select(0,ix.to(self.device))

    def batch(self,model,ix):
        k,other,w = self._select(ix)
        path,clean = self._inputs(ix)
        config = n.v.miib.MIIB_SETTINGS
        gpu = self.device.type=="cuda"
        with torch.autocast(self.device.type,dtype=torch.bfloat16,enabled=gpu):
            views,cls = zip(*(model.ssl_view(path,clean,config["view_noise"],return_cls=True)
                              for _ in range(2)))
            if path.calls!=2:
                raise RuntimeError("Incomplete anchor views")
            # The next anchor would start here. Last window wraps to the first
            # batch of THIS epoch and its saved initial state. No stale tensors.
            with torch.random.fork_rng(devices=[self.device] if gpu else []):
                if k==0:
                    _restore(self.start_rng,self.device)
                context = context_views(model,*self._inputs(other))
        both = [torch.cat((z.chunk(4,1)[3],q),0) for z,q in zip(cls,context)]
        residual,terms = smooth_loss(*both,w)
        shared,legacy = shared_terms(views)
        index = ix.to(self.device)
        base,off = n.geometry(cls,self.std.index_select(0,index),self.mean.index_select(0,index),clean)
        geom = base+n.o.WEIGHT*off
        miib = shared+residual
        if self.monitoring:
            self.fixed_stats.append(torch.stack(list(terms.values())))
            self.keys = tuple(terms)
        elif self.position==0 and self.epoch in (1,20,50,100):
            self.probes.append(dict(epoch=self.epoch,groups=gradient_probe(model,residual,geom,shared)))
        self.position = k
        return miib+geom, dict(miib=miib.detach(),geometry=geom.detach(),original_geometry=base.detach(),
                              offdiag=off.detach(),**legacy,**terms)

    @torch.no_grad()
    def fixed(self,model):
        if self.position or self.monitoring:
            raise RuntimeError("Partial or nested monitoring")
        self.monitoring = True
        self.fixed_stats = []
        try:
            value = super().fixed(model)
            if self.position or len(self.fixed_stats)!=len(self.fixed_order):
                raise RuntimeError("Incomplete monitor windows")
            stats = torch.stack(self.fixed_stats).mean(0).cpu().numpy()
            if not np.isfinite(stats).all():
                raise FloatingPointError("Nonfinite S monitor")
            self.monitor_rows.append(dict(epoch=self.epoch,**dict(zip(self.keys,stats.tolist()))))
            return value
        finally:
            self.monitoring = False
