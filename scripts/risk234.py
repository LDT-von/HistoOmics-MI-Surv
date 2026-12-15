"""Frozen r100 Four only. Rank on the same four survival probabilities as Harrell C."""
import json
import os
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

from scripts import noon234 as n
from scripts import risk234_audit as audit
import numpy as np
from scipy.special import expit
import torch
from cancer_parity import discrete_nll

m, r, v = n.m, n.r, n.v
ROOT = Path("risk234")
REPEATS = 2000


def risk_jac(z):
    """Negative restricted survival sum. Each hazard affects its entire survival tail."""
    h = expit(z)
    s = np.cumprod(1. - h, axis=1)
    return -s.sum(axis=1), h * np.cumsum(s[:, ::-1], axis=1)[:, ::-1]


def objective(x, t, e, y, factor, alpha):
    target, weight = v.sr._weighted_targets(y, e)
    ridge = v.INDEPENDENT_RIDGE * factor
    i, j = r.pairs(t, e)
    count = len(x)

    def loss(flat):
        theta = flat.reshape(x.shape[1]+1, 4)
        b = theta[:-1]
        z = x @ b + theta[-1]
        dev = b - b.mean(axis=1, keepdims=True)
        score, jac = risk_jac(z)
        diff = score[j] - score[i]
        value = (weight * np.logaddexp(0, z) - target * z).sum() / count
        value += alpha * np.logaddexp(0, diff).mean()
        value += .5 * ridge * (np.square(b).sum() + 3 * np.square(dev).sum())
        g = (weight * expit(z) - target) / count
        slope = alpha * expit(diff) / len(i)
        g += (np.bincount(j, slope, minlength=count) -
              np.bincount(i, slope, minlength=count))[:, None] * jac
        grad = np.vstack((x.T @ g + ridge * (b + 3 * dev), g.sum(axis=0)))
        return float(value), grad.ravel()

    return loss


def solve(data, t, e, y, factor, alpha, audit):
    """Two deterministic starts. Reject failed fits. No global optimality claim."""
    center, scale, a, basis = data
    x = a @ basis
    loss = objective(x, t, e, y, factor, alpha)
    full = objective(a, t, e, y, factor, alpha)
    init = np.zeros((x.shape[1]+1, 4))
    init[-1] = v.sr._offsets(np.zeros(len(x)), *v.sr._weighted_targets(y, e))
    # Convex mean-logit objective is used only to initialize the same Four head.
    opts = dict(maxiter=1000, maxls=50, gtol=1e-9, ftol=1e-15)
    warm = r.minimize(r.objective(x, t, e, y, factor, alpha), init.ravel(),
                      method="L-BFGS-B", jac=True, options=opts)
    if not warm.success or not np.isfinite(warm.x).all() or not np.max(abs(warm.jac)) <= 1e-7:
        raise RuntimeError(f"Invalid warm start: {warm.message}")
    starts = []
    heads = []
    for tag, start in (("offset", init.ravel()), ("mean_logit", warm.x)):
        initial = loss(start)[0]
        fit = r.minimize(loss, start, method="L-BFGS-B", jac=True, options=opts)
        theta = fit.x.reshape(-1, 4)
        coef = basis @ theta[:-1]
        value, grad = full(np.vstack((coef, theta[-1])).ravel())
        if (not fit.success or not np.isfinite([initial, value, fit.fun]).all()
                or not np.isfinite(fit.x).all() or value > initial + 1e-10
                or not np.max(abs(grad)) <= 1e-7 or not np.max(abs(fit.jac)) <= 1e-7
                or not np.isclose(value, fit.fun, rtol=1e-10, atol=1e-10)):
            raise RuntimeError(f"Risk fit failed {tag}: {fit.message}, grad={np.max(abs(grad))}")
        starts.append(dict(start=tag, initial=initial, value=value, steps=int(fit.nit),
                           grad_inf=float(np.max(abs(grad)))))
        heads.append(dict(keys=v.sr.CLS, center=center, scale=scale, coef=coef, bias=theta[-1]))
    chosen = min(range(len(starts)), key=lambda k: starts[k]["value"])
    audit.append(dict(train=len(t), factor=factor, alpha=alpha, starts=starts,
                      spread=abs(starts[0]["value"]-starts[1]["value"]), chosen=starts[chosen]["start"]))
    return heads[chosen]


def reversals(z, t, e):
    i, j = r.pairs(t, e)
    score, jac = risk_jac(z)
    proxy = z.mean(axis=1)
    a, b = score[i]-score[j], proxy[i]-proxy[j]
    tied = (abs(a) <= 1e-8) | (abs(b) <= 1e-8)
    flips = (~tied) & (a*b < 0)
    return dict(pairs=len(i), flips=int(flips.sum()), fraction=float(flips.mean()),
                ties_either=int(tied.sum()), risk_sd=float(score.std()), proxy_sd=float(proxy.std()),
                mean_jac=jac.mean(axis=0).tolist(),
                jac_norm_vs_mean=float(np.linalg.norm(jac, axis=1).mean()/.5))


def fit_train(x, tr, edges, folder, previous):
    t, e = tr
    y = m.base.discretize_labels(t, edges)
    if len(x) != len(t) or not np.isfinite(x).all():
        raise ValueError("Only aligned, finite training features allowed")
    trials = []
    inner = {}

    def keep(data, times, events, labels, factor, alpha):
        model = solve(data, times, events, labels, factor, alpha, trials)
        inner.setdefault((factor, alpha), []).append(model)
        return model

    with patch.object(r, "solve", keep):
        grid = r.choose(x, t, e, y)
    best = grid[0]
    head = solve(r.design(x), t, e, y, best["factor"], best["alpha"], trials)
    if len(trials) != 17:
        raise RuntimeError("Expected 4x4 training CV and a locked refit")
    m.base.publish(folder / "four_cv.json", grid)
    m.base.publish(folder / "optimization.json", trials)
    np.savez(folder / "four.npz", **head)
    stats = {k: reversals(r.logits(x, h), t, e) for k, h in (("r100", previous), ("aligned", head))}
    explanation = audit.explain_train(x, t, e, y, inner[best["factor"], best["alpha"]], risk_jac)
    m.base.publish(folder/"explanation.json", explanation)
    return head, dict(selected=best, training=stats, explanation=explanation, solver=dict(
        max_grad=max(s["grad_inf"] for row in trials for s in row["starts"]),
        max_spread=max(row["spread"] for row in trials), final=trials[-1]))


def intervals(values):
    return {k: dict(ci95=np.nanquantile(a, [.025, .975]).tolist(),
                    valid=int(np.isfinite(a).sum())) for k, a in values.items()}


def score_locked(x, val, edges, previous, head, expected, fold, folder):
    t, e = val
    y = m.base.discretize_labels(t, edges)
    old_z = r.logits(x, previous)
    base, risk0 = v.metrics(old_z, t, e, y)
    if not all(np.isclose(base[k], expected[k], atol=1e-6, rtol=0) for k in ("c", "nll")):
        raise ValueError("r100 Four replay mismatch")
    z = r.logits(x, head)
    score, risk = v.metrics(z, t, e, y)
    if not np.allclose(risk_jac(z)[0], risk, atol=1e-12, rtol=0):
        raise ValueError("Training and scoring risk disagree")
    change = {k: score[k]-base[k] for k in ("c", "nll")}
    seed = v.SEED+fold
    point, draws = v._fold_delta(dict(time=t, event=e, baseline=risk0, candidate=risk),
                                 REPEATS, np.random.default_rng(seed))

    def per_row(logits):
        return discrete_nll(torch.as_tensor(logits), torch.as_tensor(y), torch.as_tensor(1-e),
                            alpha=.5, reduction="none").numpy()

    dn = per_row(z)-per_row(old_z)
    if not np.allclose([point, dn.mean()], [change["c"], change["nll"]], atol=1e-12, rtol=0):
        raise ValueError("Paired delta mismatch")
    counts = np.random.default_rng(seed).multinomial(len(e), np.full(len(e), 1./len(e)), REPEATS)
    samples = dict(c=draws, nll=counts @ dn / len(e))
    np.savez(folder / "paired_delta.npz", **samples)
    return dict(scores=dict(four=score), r100=base, delta=change, paired=intervals(samples),
                gap=.68-score["c"], reached=bool(score["c"] >= .68))


def replay(task, folder, device, old):
    _, fold, manifest, ref, report = task
    prior, previous, checkpoint = n.reference(fold)
    if old["scores"]["four"] != prior["references"]["v2"]:
        raise ValueError("V2 reference mismatch")
    inputs = {}

    def load(primary, alternate, rna, device, folder, limit):
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["epoch"] != 100 or len(primary) != len(alternate) or len(primary) != 304:
            raise ValueError("Expected fixed r100 and both matched training views")
        model = m.base.FlexibleMIIB(**state["model_kwargs"])
        model.load_state_dict(state["model_state"])
        model.to(device).eval().requires_grad_(False)
        inputs.update(frozen=model, primary=primary, alternate=alternate, rna=rna, device=device)
        return model, prior["ssl"]

    def compare(features, ref, edges, folder, fold):
        size = len(ref["train"][0])
        if size != 304 or len(features) != size+76:
            raise ValueError("Unexpected r100 split")
        train = features[:size].astype(float)
        head, info = fit_train(train, ref["train"], edges, folder, previous)
        metrics = score_locked(features[size:].astype(float), ref["val"], edges, previous,
                               head, prior["scores"]["four"], fold, folder)
        m.base.publish(folder/"locked_score.json", dict(**info, **metrics))
        print(f"Fold {fold} locked Four", metrics, flush=True)
        diag = audit.ssl_audit(**inputs)
        m.base.publish(folder/"gradients.json", diag)
        compact = {k: diag[k] for k in ("batches", "max_value_error", "signed_terms", "cosine")}
        compact["norms"] = {k: g["mean_norm"] for k, g in diag["gradients"].items()}
        compact["diversity_angles"] = {
            k: {pair: stats for pair, stats in g["angles"].items()
                if "diversity" in pair and "alignment" in pair} for k, g in diag["gradients"].items()}
        return dict(**info, **metrics, audit=compact)

    with patch.object(v, "train_encoder", load), patch.object(v, "compare", compare):
        return v.run_fold(manifest, ref, report, fold, device, folder, 100)


def aggregate(root):
    report = json.loads((root/"summary.json").read_text())
    rows = report["folds"]
    if [z["fold"] for z in rows] != [2, 3, 4]:
        raise ValueError("Three complete folds required")
    draws = {"c": [], "nll": []}
    for row in rows:
        folder = root / f"fold{row['fold']}"
        if json.loads((folder/"report.json").read_text()) != row:
            raise ValueError("Fold report mismatch")
        with np.load(folder/"paired_delta.npz", allow_pickle=False) as bundle:
            for key in draws:
                draws[key].append(bundle[key])
    report.update(r100={k: float(np.mean([row["r100"][k] for row in rows])) for k in draws},
                  macro_delta={k: float(np.mean([row["delta"][k] for row in rows])) for k in draws},
                  macro_paired=intervals({k: np.mean(a, axis=0) for k, a in draws.items()}),
                  all_reached=all(row["reached"] for row in rows))
    m.base.publish(root/"comparison.json", report)
    if all("audit" in row for row in rows):
        concise = {k: val for k, val in report.items() if k != "folds"}
        concise["folds"] = []
        for row in rows:
            a = row["audit"]
            item = {k: row[k] for k in ("fold", "scores", "r100", "delta", "paired", "gap", "reached")}
            item.update(selected={k: row["selected"][k] for k in ("factor","alpha","mean_c","nll")},
                        baseline_train=row["training"]["r100"], max_grad=row["solver"]["max_grad"],
                        max_spread=row["solver"]["max_spread"], conditional=row["explanation"]["mean"],
                        attribution=row["explanation"]["mean_abs_risk"],
                        blocks=row["explanation"]["block_similarity"],
                        cosine={k: v["mean"] for k, v in a["cosine"].items()},
                        signed_terms=a["signed_terms"], norms=a["norms"], angles=a["diversity_angles"])
            concise["folds"].append(item)
        m.base.publish(root/"brief.json", concise)
    print(json.dumps({k: val for k, val in report.items() if k != "folds"}, allow_nan=False))


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["--report"]:
        aggregate(ROOT)
    else:
        if (datetime.now().timestamp() >= datetime.fromisoformat("2026-12-15T11:45:00+08:00").timestamp()
                or not os.path.samefile(9, "/data1/decur_runs/.blca234.lock")
                or not os.environ.get("CUDA_VISIBLE_DEVICES", "").startswith("GPU-")):
            raise RuntimeError("Only risk234.sh may launch under the server lock before 11:45 Beijing")
        for current in m.FOLDS:
            n.reference(current)
        m.main(replay, str(ROOT))
