"""Training-only audits for the frozen r100 encoder. No optimization, ablation model or new risk path."""
from collections import defaultdict
from copy import deepcopy
from itertools import combinations

from scripts import noon234 as n
import numpy as np
import torch
from torch.nn import functional as F

m, r, v = n.m, n.r, n.v
TERMS = ("alignment", "synergy_alignment", "entropy", "synergy_entropy", "diversity",
         "geometry", "offdiag")
BLOCKS = ("F", "W", "R", "S")


def weighted(views, cls, path, clean):
    """Retain each signed scalar's computation graph, including the detached vMF scores."""
    cfg = v.miib.MIIB_SETTINGS
    left, right = views
    both = ((left, right), (right, left))
    align = sum((z * b[2]).sum(1).mean() for a, b in both for z in a[:3])/6
    syn = sum((a[3]*b[2]).sum(1).mean() for a, b in both)/2
    ent = sum(v.miib.entropy_gradient(z) for a in views for z in a[:3])/6
    sent = sum(v.miib.entropy_gradient(a[3]) for a in views)/2
    div = sum(((a[3]*z).sum(1)-cfg["diversity_margin"]).relu().mean() for a in views for z in a[:2])/2
    geometry = v.miib.cls_geometry_loss(cls, path, clean)
    off = n.o.extra_loss(cls, path, clean)
    terms = (-align, -syn, -cfg["entropy_weight"]*ent, -cfg["entropy_weight"]*sent,
             div, geometry, n.o.WEIGHT*off)
    with torch.no_grad():
        original = v.miib.miib_loss(views, cfg)
        fast = n.paired_loss(views, cfg)[0]
        std, mean = [torch.stack(items) for items in zip(*(torch.std_mean(
            p[0].float(), dim=0, unbiased=False) for p in path))]
        geo_fast, off_fast = n.geometry(cls, std, mean, clean)
        actual = torch.stack((sum(terms[:5]), fast, geo_fast, off_fast))
        expected = torch.stack((original, original, geometry, off))
        if not torch.isfinite(actual).all() or not torch.allclose(actual, expected, atol=2e-5, rtol=2e-5):
            raise RuntimeError("MIIB term decomposition or accelerated value mismatch")
    return terms, float((actual-expected).abs().max())


@torch.no_grad()
def similarities(views, cls):
    # Projected order W,R,F,S differs from raw CLS order F,W,R,S.
    results = defaultdict(list)
    raw = [tuple(F.normalize(b.float(), dim=1) for b in c.chunk(4, dim=1)) for c in cls]
    post = [(a[2], a[0], a[1], a[3]) for a in views]
    margin = v.miib.MIIB_SETTINGS["diversity_margin"]
    for stage, groups in (("raw", raw), ("projected", post)):
        for a, b in (groups, groups[::-1]):
            cross = [(z*b[0]).sum(1) for z in a]
            for k, val in zip(BLOCKS, cross):
                results[f"{stage}/{k}_opposite_F"].append(val)
            for i, j in combinations(range(4), 2):
                results[f"{stage}/{BLOCKS[i]}{BLOCKS[j]}"].append((a[i]*a[j]).sum(1))
            if stage == "projected":
                for k in (1, 2):
                    val = (a[k]*a[3]).sum(1)
                    high = (cross[k] >= .9) & (cross[3] >= .9)
                    if torch.any(high & (val < .62 - 1e-5)):
                        raise RuntimeError("Unexpected cosine bound violation")
                    results[f"hinge/{BLOCKS[k]}S"].append((val > margin).float())
                    results[f"both_ge_09/{BLOCKS[k]}S"].append(high.float())
    return {key: torch.cat(arr).cpu().numpy() for key, arr in results.items()}


def gradient_grams(model, terms):
    """Gram matrices of actual signed, weighted gradients. Unused parameters contribute zero."""
    params = list(model.named_parameters())
    grads = [torch.autograd.grad(term, [p for _, p in params], allow_unused=True,
                                 retain_graph=i < len(terms)-1) for i, term in enumerate(terms)]
    matrices = {}
    for (name, p), column in zip(params, zip(*grads)):
        group = name.split(".")[0]
        if group not in {"fusion", "synergy", "project", "path_type", "rna_type"}:
            raise RuntimeError(f"Missing parameter group for {name}")
        z = torch.zeros_like(p).flatten()
        flat = torch.stack([z if g is None else g.flatten() for g in column])
        matrices[group] = matrices.get(group, 0.) + flat @ flat.T
    matrices["all"] = sum(matrices.values())
    return {k: a.double().cpu().numpy() for k, a in matrices.items()}


def gradient_summary(grams):
    a = np.stack(grams)
    if not np.isfinite(a).all():
        raise FloatingPointError("Nonfinite gradient Gram")
    norms = np.sqrt(np.maximum(a.diagonal(axis1=1, axis2=2), 0.))
    pairs = {}
    for i, j in combinations(range(len(TERMS)), 2):
        den = norms[:, i]*norms[:, j]
        ok = den > 0
        if not ok.any():
            continue
        cos = np.clip(a[ok, i, j]/den[ok], -1., 1.)
        pairs[f"{TERMS[i]}|{TERMS[j]}"] = dict(
            batches=len(cos), mean_cos=float(cos.mean()), negative_fraction=float((cos < 0).mean()),
            mean_degrees=float(np.degrees(np.arccos(cos)).mean()))
    return dict(mean_norm=dict(zip(TERMS, norms.mean(axis=0).tolist())), angles=pairs)


def ssl_audit(frozen, primary, alternate, rna, device):
    """A disposable r100 copy observes every fixed 8-patient training batch once, without updates."""
    if frozen.training or any(p.requires_grad for p in frozen.parameters()):
        raise RuntimeError("Only a frozen encoder may enter this diagnostic")
    if len(primary) != len(alternate) or len(primary) != len(rna) or len(primary) % 8:
        raise ValueError("Expected paired, complete training batches")
    model = deepcopy(frozen).train().requires_grad_(True)
    cfg = v.miib.MIIB_SETTINGS
    order = torch.randperm(len(primary), generator=torch.Generator().manual_seed(3))
    values, errors = [], []
    grams, cosines = defaultdict(list), defaultdict(list)
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        torch.random.default_generator.manual_seed(v.SEED)
        if device.type == "cuda":
            with torch.cuda.device(device):
                torch.cuda.manual_seed(v.SEED)
        for ix in m.base.patient_batches(order, 8, 2):
            path = v.RegionBatch(*(v.miib.load_patches(b, ix, m.base.LENGTH, device)
                                   for b in (primary, alternate)))
            clean = rna[ix].to(device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                views, cls = zip(*(model.ssl_view(path, clean, cfg["view_noise"], return_cls=True)
                                   for _ in range(2)))
            if path.calls != 2:
                raise RuntimeError("Both matched views are required")
            terms, error = weighted(views, cls, path, clean)
            errors.append(error)
            values.append(torch.stack(terms).detach().cpu().numpy())
            for key, arr in similarities(views, cls).items():
                cosines[key].append(arr)
            for group, gram in gradient_grams(model, terms).items():
                grams[group].append(gram)
    summary = {}
    for key, parts in cosines.items():
        a = np.concatenate(parts).astype(float)
        summary[key] = dict(mean=float(a.mean()), q05_median_q95=np.quantile(a, [.05,.5,.95]).tolist())
    return dict(batches=len(values), batch_size=8, max_value_error=max(errors),
                signed_terms=dict(zip(TERMS, np.mean(values, axis=0).tolist())),
                cosine=summary, gradients={k: gradient_summary(arr) for k, arr in grams.items()})


def centered_kernel(x):
    a = x-x.mean(0)
    return a @ a.T


def remove_diagonal(k):
    return n.o.u_center(torch.as_tensor(k)).numpy()


def kernel_similarity(a, b):
    den = np.linalg.norm(a)*np.linalg.norm(b)
    return float((a*b).sum()/den) if den > 1e-12 else None


def explain_train(x, t, e, y, heads, risk_jac):
    """Re-use the four selected inner heads. Only derivatives at the actual Four logits are used.

    Residualize S on F,W,R in a separate label-free ridge calculation. Its output never enters
    prediction. Positive local gain means increasing the existing residual lowers that loss.
    """
    blocks = np.split(x, 4, axis=1)
    kernels = [centered_kernel(b) for b in blocks]
    off = [remove_diagonal(k) for k in kernels]
    similarity = {BLOCKS[i]+BLOCKS[j]: dict(cka=kernel_similarity(kernels[i], kernels[j]),
                  offdiag=kernel_similarity(off[i], off[j])) for i, j in combinations(range(4), 2)}
    parts = []
    splits = list(m.StratifiedKFold(4, shuffle=True, random_state=v.SEED).split(x, e))
    if len(heads) != len(splits):
        raise ValueError("Expected four selected CV heads")
    for (tr, va), head in zip(splits, heads):
        if not np.allclose(head["center"], x[tr].mean(0), atol=1e-12, rtol=0):
            raise RuntimeError("CV feature origin mismatch")
        normalized = (x-head["center"])*head["scale"]
        a, b, c, s = np.split(normalized, 4, axis=1)
        wf, ww, wr, ws = np.split(head["coef"], 4)
        logits = r.logits(x[va], head)
        deltas = np.stack([arr[va] @ coef for arr, coef in zip((a,b,c,s), (wf,ww,wr,ws))], axis=1)
        if not np.allclose(deltas.sum(axis=1)+head["bias"], logits, rtol=0, atol=1e-9):
            raise RuntimeError("Four logit contributions fail to sum")
        # Rotation-invariant out-of-fold S reconstruction. Ridge is 10% of mean Gram diagonal.
        u = np.concatenate((a, b, c), axis=1)
        k = u[tr] @ u[tr].T
        k.flat[::len(tr)+1] += .1*np.trace(k)/len(tr)
        residual = s[va] - (u[va] @ u[tr].T) @ np.linalg.solve(k, s[tr])
        direction = residual @ ws
        risk, jac = risk_jac(logits)
        sensitivity = (jac*direction).sum(1)
        i, j = r.pairs(t[va], e[va])
        slope = r.expit(risk[j]-risk[i])
        rank_gain = np.mean(slope*(sensitivity[i]-sensitivity[j]))
        target, weight = v.sr._weighted_targets(y[va], e[va])
        nll_gain = -np.mean(((weight*r.expit(logits)-target)*direction).sum(1))
        # Integrate the risk gradient along the path from train center to observed logits.
        nodes, weights = np.polynomial.legendre.leggauss(32)
        avg = sum(.5*w*risk_jac(head["bias"]+.5*(g+1)*(logits-head["bias"]))[1]
                  for g, w in zip(nodes, weights))
        attribution = (deltas*avg[:, None, :]).sum(2)
        err = np.max(abs(attribution.sum(1)+risk_jac(head["bias"][None, :])[0]-risk))
        if not err <= 1e-7:
            raise RuntimeError("Risk contributions fail to sum")
        parts.append(dict(s_reconstruction_r2=float(1.-np.square(residual).sum()/np.square(s[va]).sum()),
                          s_residual_risk_derivative_rms=float(np.sqrt(np.mean(sensitivity**2))),
                          rank_local_gain=float(rank_gain), nll_local_gain=float(nll_gain),
                          risk_sum_error=float(err), risk_abs=dict(zip(BLOCKS, np.abs(attribution).mean(0).tolist()))))
    return dict(block_similarity=similarity, inner=parts,
                mean={k: float(np.mean([p[k] for p in parts])) for k in parts[0] if k != "risk_abs"},
                mean_abs_risk={k: float(np.mean([p["risk_abs"][k] for p in parts])) for k in BLOCKS})
