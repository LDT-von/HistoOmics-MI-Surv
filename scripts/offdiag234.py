"""Off-diagonal geometry, matched MIIB and one frozen Four readout. BLCA folds 2/3/4."""
import os
from pathlib import Path
from unittest.mock import patch

from scripts import consistency234 as c
import numpy as np
import torch

r, m, v = c.r, c.m, c.v
WEIGHT = .25


def u_center(k):
    """U-center a symmetric kernel after removing the diagonal."""
    n = k.shape[-1]
    if k.shape[-2] != n or n < 4:
        raise ValueError("U-centering requires at least four patients and a square kernel")
    mask = 1 - torch.eye(n, dtype=k.dtype, device=k.device)
    off = k * mask
    row = off.sum(dim=-1, keepdim=True)
    total = row.sum(dim=-2, keepdim=True)
    return mask * (off - (row + row.transpose(-1, -2)) / (n-2) + total / ((n-1)*(n-2)))


def unit(k):
    return k / torch.linalg.vector_norm(k, dim=(-2, -1), keepdim=True).clamp_min(1e-8)


def relation(x):
    x = x.float() - x.float().mean(dim=-2, keepdim=True)
    return unit(u_center(x @ x.transpose(-1, -2)))


def extra_loss(cls_views, patches, rna):
    with torch.no_grad():
        stats = [torch.std_mean(p[0].float(), dim=0, unbiased=False) for p in patches]
        std, mean = [torch.stack(z) for z in zip(*stats)]
        wsi = unit(relation(std) + relation(mean))
        omics = relation(rna.clamp(-5., 5.))
        target = torch.stack([unit(wsi + omics), wsi, omics])
    # Two views, each in Fusion/WSI/RNA order. Keep Synergy's full original loss.
    cls = torch.stack([torch.stack(z.chunk(4, dim=1)[:3]) for z in cls_views])
    return 1 - (relation(cls) * target).sum(dim=(-2, -1)).mean()


def ssl_batch(model, primary, alternate, rna, device, ix):
    cfg = v.miib.MIIB_SETTINGS
    path = v.RegionBatch(*(v.miib.load_patches(b, ix, m.base.LENGTH, device) for b in (primary, alternate)))
    clean = rna[ix].to(device)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        views, cls = zip(*(model.ssl_view(path, clean, cfg["view_noise"], return_cls=True) for _ in range(2)))
    if path.calls != 2:
        raise RuntimeError("Expected two paired views")
    original, terms = v.miib.miib_loss(views, cfg, return_terms=True)
    geometry = v.miib.cls_geometry_loss(cls, path, clean)
    offdiag = extra_loss(cls, path, clean)
    total_geometry = geometry + WEIGHT * offdiag
    return original + total_geometry, dict(miib=original.detach(), geometry=total_geometry.detach(),
                                         original_geometry=geometry.detach(), offdiag=offdiag.detach(), **terms)


def fit_new(features, tr, edges, folder):
    t, e = tr
    x = features[:len(t)].astype(float)
    y = m.base.discretize_labels(t, edges)
    grid = r.choose(x, t, e, y)
    m.base.publish(folder / "four_cv.json", grid)
    best = grid[0]
    head = r.solve(r.design(x), t, e, y, best["factor"], best["alpha"])
    np.savez(folder / "four.npz", **head)
    return best, head


def score(new_z, old_z, val, edges, previous, fold, folder):
    t, e = val
    labels = m.base.discretize_labels(t, edges)
    baseline, risk0 = v.metrics(old_z, t, e, labels)
    if any(abs(baseline[k] - previous["scores"]["four"][k]) > 1e-6 for k in ("c", "nll")):
        raise ValueError("Third-round validation reproduction failed")
    candidate, risk = v.metrics(new_z, t, e, labels)
    delta, draws = v._fold_delta(dict(time=t, event=e, baseline=risk0, candidate=risk),
                                 2000, np.random.default_rng(v.SEED + fold))
    if not np.isclose(delta, candidate["c"] - baseline["c"]):
        raise ValueError("Inconsistent paired difference")
    np.save(folder / "paired_delta.npy", draws, allow_pickle=False)
    refs = dict(**previous["references"], round3=baseline)
    changes = {name: {k: candidate[k]-base[k] for k in ("c", "nll")} for name, base in refs.items()}
    return dict(scores=dict(four=candidate), references=refs, changes=changes, gap=.68-candidate["c"],
                paired_vs_round3_ci95=np.nanquantile(draws, [.025, .975]).tolist())


def replay(task, folder, device, old):
    _, fold, manifest, reference, report = task
    prior, previous_head = c.reference(Path(os.environ["RANK234_DIR"]), fold)
    if prior["references"]["v2"] != old["scores"]["four"] or prior["ssl"] != old["ssl"]:
        raise ValueError("V2 and third-round history differ")
    n = report["train_patients"]
    if n % 8:
        raise ValueError("Expected full eight-patient batches for BLCA")
    encode = v.miib.encode_probe_features
    heldout = {}

    def capture(model, bags, rna, settings, device):
        # Monitor calls only see training patients. Retain inputs from the final frozen pass.
        if len(bags) == n + report["validation_patients"]:
            if heldout or model.training or any(p.requires_grad for p in model.parameters()):
                raise RuntimeError("Unexpected final encoding")
            heldout.update(bags=bags[n:], rna=rna[n:], settings=settings)
        return encode(model, bags, rna, settings, device)

    def compare(features, ref, edges, folder, fold):
        best, head = fit_new(features, ref["train"], edges, folder)
        new_z = r.logits(features[n:].astype(float), head)
        tag = "last" if old["ssl"]["stop"] == "stable" else "best"
        state = torch.load(v.OUT / f"fold{fold}" / f"encoder_{tag}.pt", map_location="cpu", weights_only=True)
        if state["epoch"] != old["ssl"]["selected_epoch"]:
            raise ValueError("V2 epoch mismatch")
        baseline = m.base.FlexibleMIIB(**state["model_kwargs"])
        baseline.load_state_dict(state["model_state"])
        baseline.to(device).eval().requires_grad_(False)
        old_x = encode(baseline, heldout["bags"], heldout["rna"], heldout["settings"], device)
        old_z = r.logits(old_x.numpy().astype(float), previous_head)
        metrics = score(new_z, old_z, ref["val"], edges, prior, fold, folder)
        return dict(offdiag_weight=WEIGHT, selected=best, **metrics)

    with patch.object(v, "ssl_batch", ssl_batch), patch.object(v.miib, "encode_probe_features", capture), \
            patch.object(v, "compare", compare):
        return v.run_fold(manifest, reference, report, fold, device, folder)


if __name__ == "__main__":
    for f in m.FOLDS:
        c.reference(Path(os.environ["RANK234_DIR"]), f)
    m.main(replay, "offdiag234")
