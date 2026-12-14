"""Optional training-only view consistency for a single frozen Four head."""
import json
import os
from pathlib import Path
from unittest.mock import patch

from scripts import rank234 as r
import numpy as np
import torch

m, v = r.m, r.v


def loss_with_consistency(base_loss, dx):
    def loss(flat):
        value, gradient = base_loss(flat)
        delta = dx @ flat.reshape(-1, 4)[:-1]
        g = gradient.reshape(-1, 4).copy()
        g[:-1] += (2 / delta.size) * (dx.T @ delta)
        return value + np.mean(delta ** 2), g.ravel()
    return loss


def enable(rows):
    if len(rows) != 4:
        raise ValueError("Four held-out training subsets required")
    diff = np.array([[row["candidate"][k] - row["base"][k] for k in ("c", "nll", "relative_rms")]
                     for row in rows])
    if not np.isfinite(diff).all():
        raise ValueError("Invalid inner metrics")
    c, nll, drift = diff.mean(axis=0)
    return bool(c > 0 and (diff[:, 0] >= 0).sum() >= 3 and nll <= 0 and drift < 0)


def fit(x, alt, t, e, y, factor, alpha):
    center, scale, a, _ = r.design(x)
    dx = (x - alt) * scale
    # Both the original observations and their differences span the optimum.
    matrix = np.vstack((a, dx))
    d, u = np.linalg.eigh(matrix @ matrix.T)
    keep = d > d[-1] * len(matrix) * np.finfo(float).eps
    basis = matrix.T @ u[:, keep] / np.sqrt(d[keep])

    def objective(z, diff):
        return loss_with_consistency(r.objective(z, t, e, y, factor, alpha), diff)

    init = np.zeros((basis.shape[1] + 1, 4))
    init[-1] = v.sr._offsets(np.zeros(len(x)), *v.sr._weighted_targets(y, e))
    result = r.minimize(objective(a @ basis, dx @ basis), init.ravel(), jac=True, method="L-BFGS-B",
                        options=dict(maxiter=500, gtol=1e-8, ftol=1e-15))
    theta = result.x.reshape(-1, 4)
    coef = basis @ theta[:-1]
    value, grad = objective(a, dx)(np.vstack((coef, theta[-1])).ravel())
    if (not result.success or not np.isfinite(grad).all() or np.max(np.abs(grad)) > 1e-7
            or not np.isclose(value, result.fun, atol=1e-10, rtol=1e-10)):
        raise RuntimeError(f"Consistency fit failed: {result.message}, grad={np.max(np.abs(grad))}")
    return dict(keys=v.sr.CLS, center=center, scale=scale, coef=coef, bias=theta[-1])


def evidence(x, alt, t, e, y):
    if x.shape != alt.shape or x.shape[0] != len(t):
        raise ValueError("Require exactly one alternate per training patient")
    if not np.array_equal(np.split(x, 4, axis=1)[2], np.split(alt, 4, axis=1)[2]):
        raise ValueError("RNA CLS changed across paired views")
    rows = []
    for tr, va in m.StratifiedKFold(4, shuffle=True, random_state=v.SEED).split(x, e):
        args = (t[tr], e[tr], y[tr])
        chosen = r.choose(x[tr], *args)[0]
        params = dict(factor=chosen["factor"], alpha=chosen["alpha"])
        heads = dict(base=r.solve(r.design(x[tr]), *args, **params),
                     candidate=fit(x[tr], alt[tr], *args, **params))
        row = dict(**params)
        for name, head in heads.items():
            z = r.logits(x[va], head)
            other = r.logits(alt[va], head)
            variance = .5 * (z.var(axis=0).mean() + other.var(axis=0).mean())
            if variance <= 1e-14:
                raise ValueError("Collapsed held-out logits")
            score = v.metrics(z, t[va], e[va], y[va])[0]
            row[name] = dict(**score, relative_rms=float(np.sqrt(np.square(z-other).mean()/variance)))
        rows.append(row)
    return dict(enabled=enable(rows), rows=rows)


def reference(root, fold):
    folder = root / f"fold{fold}"
    prior = json.loads((folder / "report.json").read_text())
    summary = json.loads((root / "summary.json").read_text())
    if ([row["fold"] for row in summary["folds"]] != m.FOLDS or prior["fold"] != fold
            or prior != summary["folds"][m.FOLDS.index(fold)] or set(prior["scores"]) != {"four"}):
        raise ValueError("Invalid rank234 source summary")
    with np.load(folder / "four.npz", allow_pickle=False) as saved:
        head = {k: saved[k] for k in ("keys", "center", "scale", "coef", "bias")}
    if tuple(head["keys"]) != v.sr.CLS:
        raise ValueError("Incorrect block order")
    return prior, head


def evaluate(features, alt, ref, edges, folder, fold, old, previous):
    prior, original = previous
    if prior["references"]["v2"] != old["scores"]["four"] or prior["ssl"] != old["ssl"]:
        raise ValueError("Third round and V2 mismatch")
    t, e = ref["train"]
    y = m.base.discretize_labels(t, edges)
    n = len(t)
    x = features[:n].astype(float)
    info = evidence(x, alt, t, e, y)
    m.base.publish(folder / "evidence.json", info)
    chosen = r.choose(x, t, e, y)[0]
    for k in ("factor", "alpha"):
        if chosen[k] != prior["selected"][k]:
            raise ValueError("Could not reproduce rank234 settings")
    if info["enabled"]:
        head = fit(x, alt, t, e, y, chosen["factor"], chosen["alpha"])
    else:
        head = original
    np.savez(folder / "four.npz", **head)
    t, e = ref["val"]
    y = m.base.discretize_labels(t, edges)
    va = features[n:].astype(float)
    baseline, risk0 = v.metrics(r.logits(va, original), t, e, y)
    if any(abs(baseline[k]-prior["scores"]["four"][k]) > 1e-6 for k in ("c", "nll")):
        raise ValueError("Third-round score mismatch")
    score, risk = (v.metrics(r.logits(va, head), t, e, y) if info["enabled"] else (baseline, risk0))
    delta, draws = v._fold_delta(dict(time=t, event=e, baseline=risk0, candidate=risk),
                                 2000, np.random.default_rng(v.SEED+fold))
    if not np.isclose(delta, score["c"] - baseline["c"]):
        raise ValueError("Inconsistent paired C")
    refs = dict(**prior["references"], round3=baseline)
    changes = {name: {k: score[k]-base[k] for k in ("c", "nll")} for name, base in refs.items()}
    return dict(enabled=info["enabled"], selected=chosen, scores=dict(four=score), gap=.68-score["c"],
                references=refs, changes=changes, paired_vs_round3_ci95=np.nanquantile(draws, [.025, .975]).tolist())


def replay(task, folder, device, old):
    _, fold, manifest, ref, report = task
    prior = reference(Path(os.environ["RANK234_DIR"]), fold)
    encoded = {}

    def load(primary, alternate, rna, device, folder, limit):
        tag = "last" if old["ssl"]["stop"] == "stable" else "best"
        state = torch.load(v.OUT / f"fold{fold}" / f"encoder_{tag}.pt", map_location="cpu", weights_only=True)
        if state["epoch"] != old["ssl"]["selected_epoch"] or len(primary) != len(alternate):
            raise ValueError("Invalid V2 checkpoint or pairing")
        model = m.base.FlexibleMIIB(**state["model_kwargs"])
        model.load_state_dict(state["model_state"])
        model = model.to(device).eval().requires_grad_(False)
        encoded["alt"] = v.miib.encode_probe_features(
            model, alternate, rna, dict(patch_chunk_size=m.base.LENGTH), device
        ).numpy().astype(float)
        return model, old["ssl"]

    def compare(x, ref, edges, folder, fold):
        return evaluate(x, encoded["alt"], ref, edges, folder, fold, old, prior)

    with patch.object(v, "train_encoder", load), patch.object(v, "compare", compare):
        return v.run_fold(manifest, ref, report, fold, device, folder)


if __name__ == "__main__":
    for f in m.FOLDS:
        reference(Path(os.environ["RANK234_DIR"]), f)
    m.main(replay, "consistency234")
