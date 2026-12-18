"""A single frozen Four readout with a comparable-pair training term."""
import json
from unittest.mock import patch

from scripts import fold234 as m
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

v = m.v
# Descriptive deltas only, from bd2bd28, results/blca234_trajectory_20261214.
ROUND2 = {
    2: {"c": 0.5988791032826261, "nll": 0.8646916278593227},
    3: {"c": 0.6273224043715847, "nll": 0.7197578406905334},
    4: {"c": 0.5898576512455516, "nll": 0.8175060757136878},
}


def pairs(t, e):
    before = (t[:, None] < t) | ((t[:, None] == t) & (e == 0))
    i, j = np.nonzero((e[:, None] == 1) & before)
    if not len(i):
        raise ValueError("No comparable training pairs")
    return i, j


def objective(x, t, e, y, factor, alpha):
    target, weight = v.sr._weighted_targets(y, e)
    ridge = v.INDEPENDENT_RIDGE * factor
    i, j = pairs(t, e)
    n = len(x)

    def loss(flat):
        theta = flat.reshape(x.shape[1] + 1, 4)
        b = theta[:-1]
        z = x @ b + theta[-1]
        dev = b - b.mean(axis=1, keepdims=True)
        score = z.mean(axis=1)
        difference = score[j] - score[i]
        value = (weight * np.logaddexp(0, z) - target * z).sum() / n
        value += alpha * np.logaddexp(0, difference).mean()
        value += .5 * ridge * (np.square(b).sum() + 3 * np.square(dev).sum())
        g = (weight * expit(z) - target) / n
        slope = alpha * expit(difference) / len(i)
        rank_grad = np.bincount(j, slope, minlength=n) - np.bincount(i, slope, minlength=n)
        g += rank_grad[:, None] / 4
        grad = np.vstack((x.T @ g + ridge * (b + 3 * dev), g.sum(axis=0)))
        return float(value), grad.ravel()

    return loss


def design(x, *, blocks=4, guard=False):
    """Fit equal-energy scaling and the row-space basis on training patients alone."""
    center = x.mean(axis=0)
    chunks = np.split(x - center, blocks, axis=1)
    energy = np.array([np.square(b).sum() / len(x) for b in chunks])
    low = energy <= 1e-12
    if not np.isfinite(energy).all() or low.all() or (low.any() and not guard):
        raise ValueError("Invalid training block")
    # Preserve the original Four normalization. For the E19 ablation use 1/sqrt(3).
    weights = (1 / np.sqrt(blocks)) / np.sqrt(np.maximum(energy, 1e-12))
    if low.any():
        for i in np.flatnonzero(low):
            part = np.split(x, blocks, axis=1)[i]
            if np.all(part == part[0]):
                weights[i] = 0.
    scale = np.repeat(weights, chunks[0].shape[1])
    a = (x - center) * scale
    d, u = np.linalg.eigh(a @ a.T)
    keep = d > d[-1] * len(a) * np.finfo(float).eps
    basis = (a.T @ u[:, keep]) / np.sqrt(d[keep])
    return center, scale, a, basis


def solve(data, t, e, y, factor, alpha, *, blocks=4):
    center, scale, a, basis = data
    loss = objective(a @ basis, t, e, y, factor, alpha)
    init = np.zeros((basis.shape[1]+1, 4))
    init[-1] = v.sr._offsets(np.zeros(len(a)), *v.sr._weighted_targets(y, e))
    fit = minimize(loss, init.ravel(), method="L-BFGS-B", jac=True,
                   options={"maxiter": 500, "gtol": 1e-8, "ftol": 1e-15})
    theta = fit.x.reshape(-1, 4)
    coef = basis @ theta[:-1]
    # Validate the optimum in the original four-block coordinates.
    full = np.vstack((coef, theta[-1]))
    value, grad = objective(a, t, e, y, factor, alpha)(full.ravel())
    if (not fit.success or not np.isfinite(grad).all() or np.max(np.abs(grad)) > 1e-7
            or not np.isclose(value, fit.fun, atol=1e-10, rtol=1e-10)):
        raise RuntimeError(f"Four optimization failed: {fit.message}, grad={np.max(np.abs(grad))}")
    return dict(keys=v.sr.CLS[:blocks], center=center, scale=scale, coef=coef, bias=theta[-1])


def logits(x, head):
    if tuple(head["keys"]) not in (v.sr.CLS, v.sr.CLS[:3], v.sr.CLS[:2]):
        raise ValueError("Unexpected CLS order")
    return ((x - head["center"]) * head["scale"]) @ head["coef"] + head["bias"]


def select(rows):
    top = max(rows, key=lambda r: r["mean_c"])
    cutoff = top["mean_c"] - top["se_c"]
    return min((r for r in rows if r["mean_c"] >= cutoff),
               key=lambda r: (r["nll"], -r["mean_c"], -r["factor"], r["alpha"]))


def choose(x, t, e, y, *, blocks=4, guard=False):
    scores = {(f, a): [] for f in (.25, 1) for a in (.5, 2)}
    for tr, va in m.StratifiedKFold(4, shuffle=True, random_state=v.SEED).split(x, e):
        data = design(x[tr], blocks=blocks, guard=guard)
        for (factor, alpha), rows in scores.items():
            head = solve(data, t[tr], e[tr], y[tr], factor, alpha, blocks=blocks)
            rows.append(v.metrics(logits(x[va], head), t[va], e[va], y[va])[0])
    grid = []
    for (factor, alpha), rows in scores.items():
        cs = [s["c"] for s in rows]
        grid.append(dict(factor=factor, alpha=alpha, mean_c=float(np.mean(cs)),
                         se_c=float(np.std(cs, ddof=1)/np.sqrt(len(cs))),
                         nll=float(np.mean([s["nll"] for s in rows])), inner=rows))
    best = select(grid)
    return [best] + [row for row in grid if row is not best]


def prior(fold, old):
    source = m.ROUND1 / f"fold{fold}"
    row = json.loads((source / "report.json").read_text())
    if row["fold"] != fold or row["baseline"]["four"] != old["scores"]["four"]:
        raise ValueError("First-round archive does not match V2")
    with np.load(source / "four.npz", allow_pickle=False) as params:
        head = {k: params[k] for k in ("keys", "center", "scale", "coef", "bias")}
    return row["scores"]["four"], head


def evaluate(features, ref, edges, folder, fold, old):
    t, e = ref["train"]
    n = len(t)
    x = features.astype(float)
    y = m.base.discretize_labels(t, edges)
    grid = choose(x[:n], t, e, y)
    best = grid[0]
    m.base.publish(folder / "four_cv.json", grid)
    head = solve(design(x[:n]), t, e, y, best["factor"], best["alpha"])
    np.savez(folder / "four.npz", **head)
    t, e = ref["val"]
    labels = m.base.discretize_labels(t, edges)
    round1, previous = prior(fold, old)
    check, risk0 = v.metrics(logits(x[n:], previous), t, e, labels)
    if any(abs(check[k]-round1[k]) > 1e-6 for k in ("c", "nll")):
        raise ValueError(f"First-round replay mismatch: {check} vs {round1}")
    score, risk = v.metrics(logits(x[n:], head), t, e, labels)
    delta, samples = v._fold_delta(dict(time=t, event=e, baseline=risk0, candidate=risk),
                                   2000, np.random.default_rng(v.SEED+fold))
    if not np.isclose(delta, score["c"]-round1["c"], atol=1e-6):
        raise ValueError("Inconsistent paired difference")
    refs = dict(v2=old["scores"]["four"], round1=round1, round2=ROUND2[fold])
    changes = {name: {k: score[k]-base[k] for k in ("c", "nll")} for name, base in refs.items()}
    np.save(folder / "paired_delta.npy", samples, allow_pickle=False)
    return dict(scores={"four": score}, selected=best, gap=.68-score["c"], references=refs,
                changes=changes, paired_vs_round1_ci95=np.nanquantile(samples, [.025, .975]).tolist())


def main():
    # Check the legacy Four artifacts at preflight. Never retrain or score Single.
    for fold in m.FOLDS:
        source = m.ROUND1 / f"fold{fold}"
        for filename in ("report.json", "four.npz"):
            if not (source / filename).is_file():
                raise FileNotFoundError(source / filename)
    with patch.object(m, "evaluate", evaluate):
        m.main(m.replay, "rank234")


if __name__ == "__main__":
    main()
