"""BLCA site stress test and two-branch Cox stacking, using development patients only."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy.optimize import brentq
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
import torch

from cancer_parity import dct_bin_edges, discretize_labels
from cancer_rna import fit_rna_scaler, transform_rna
from scripts.compare_survival_readouts import metrics
from scripts.local_dss_cache import indices
from survival_readout import (
    DIRECT,
    MODALITIES,
    RIDGE,
    _cox_risk_sets,
    _weighted_targets,
    _offsets,
    fit_readout,
)


CACHE_HASH = "c59a594db920565064f79979eb88cafd6081a7c6112a0e0c13c30ecff4e83ba6"
BASES = MODALITIES
ARMS = (*BASES, "direct", "stratified", "late_equal", "late_oof")


def site_folds(sites):
    """Balance patient counts, without passing outcomes to the splitter."""
    return list(GroupKFold(n_splits=5).split(sites, groups=sites))


def fit_blocks(raw, train_ix):
    """Fit the RNA transform from scratch for every inner and outer split."""
    rna = raw["rna"][train_ix]
    scaler = fit_rna_scaler(rna, "clamp")
    return scaler


def features(raw, ix, scaler):
    return dict(
        rna=transform_rna(raw["rna"][ix], scaler).clamp(-5.0, 5.0).numpy(),
        mean=raw["mean"][ix],
        std=raw["std"][ix],
    )


def train_branches(raw, t, e, train_ix, pred_ix, sites=None):
    """Only training outcomes enter the function. Return centred log risks without bin biases."""
    if not (len(train_ix) == len(t) == len(e)):
        raise ValueError("Expected training outcomes only")
    scaler = fit_blocks(raw, train_ix)
    train = features(raw, train_ix, scaler)
    pred = features(raw, pred_ix, scaler)
    y = discretize_labels(t, dct_bin_edges(t, e, 4))
    arms = dict(BASES)
    if sites is not None:
        arms.update(direct=DIRECT, stratified=DIRECT)
    scores = {}
    for key, w in arms.items():
        model = fit_readout(train, t, e, y, w, strata=sites if key == "stratified" else None)
        scores[key] = model.predict(pred)[:, 0] - model.intercept[0]
    return scores


def choose_weight(out_of_fold, t, e):
    """One convex fit on inner held-out log risks. Penalize departure from equal weights."""
    path, rna = out_of_fold.T
    loss = _cox_risk_sets(t, e)

    def derivative(a):
        return loss(path + a * (rna - path))[1] @ (rna - path) + 2.0 * RIDGE * (a - 0.5)

    if derivative(0.0) >= 0.0:
        return 0.0
    if derivative(1.0) <= 0.0:
        return 1.0
    return float(brentq(derivative, 0.0, 1.0))


def fit_predict(raw, train_ix, val_ix, t, e, sites):
    """Nested fit. t, e and sites must contain exactly the outer training rows."""
    n = len(train_ix)
    if n != len(t) or n != len(e) or n != len(sites) or np.intersect1d(train_ix, val_ix).size:
        raise ValueError("Invalid outer fold")
    oof = np.full((n, 2), np.nan)
    for tr, va in site_folds(sites):
        if np.intersect1d(sites[tr], sites[va]).size or np.isfinite(oof[va]).any():
            raise ValueError("Invalid inner split")
        scores = train_branches(raw, t[tr], e[tr], train_ix[tr], train_ix[va])
        oof[va] = np.column_stack([scores[k] for k in BASES])
    if not np.isfinite(oof).all():
        raise ValueError("Incomplete cross-fit")
    weight = choose_weight(oof, t, e)
    full = train_branches(raw, t, e, train_ix, np.r_[train_ix, val_ix], sites=sites)
    for arm, a in [("late_equal", 0.5), ("late_oof", weight)]:
        full[arm] = (1 - a) * full["wsi"] + a * full["rna"]
    edges = dct_bin_edges(t, e, 4)
    y, weights = _weighted_targets(discretize_labels(t, edges), e)
    return {k: z[n:, None] + _offsets(z[:n], y, weights) for k, z in full.items()}, weight, edges


def pair_matrices(t, e, sites, risks):
    """Contribution to Harrell C by ordered pairs of tissue source sites."""
    n_sites = int(sites.max()) + 1
    pairs = (e[:, None] == 1) & (
        (t[:, None] < t[None, :]) | ((t[:, None] == t[None, :]) & (e[None, :] == 0))
    )
    i, j = np.nonzero(pairs)

    def reduce(x):
        a = np.zeros((n_sites, n_sites))
        np.add.at(a, (sites[i], sites[j]), x)
        return a

    out = {"count": reduce(1.0)}
    for key, z in risks.items():
        delta = z[i] - z[j]
        out[key] = reduce(np.where(np.abs(delta) <= 1e-8, 0.5, delta > 0))
    return out


def clustered_summary(folds, n_sites, repeats=2000, *, baseline="direct"):
    """Paired site bootstrap with common draws across arms AND folds."""
    rng = np.random.default_rng(3)
    mult = rng.multinomial(n_sites, np.full(n_sites, 1.0 / n_sites), size=repeats).astype(float)
    arms = [key for key in folds[0] if key != "count"]
    nums = {k: [] for k in arms}
    rows = []
    for matrices in folds:
        n = len(matrices["count"])
        counts = mult[:, :n]

        def draws(mat):
            return ((counts @ mat) * counts).sum(1)

        den = draws(matrices["count"])
        row = {}
        for key in arms:
            row[key] = matrices[key].sum() / matrices["count"].sum()
            nums[key].append(
                np.divide(draws(matrices[key]), den, out=np.full(repeats, np.nan), where=den > 0)
            )
        rows.append(row)
    boot = {k: np.mean(v, axis=0) for k, v in nums.items()}
    out = {}
    for key in arms:
        delta = boot[key] - boot[baseline]
        valid = delta[np.isfinite(delta)]
        out[key] = dict(
            delta=float(np.mean([f[key] - f[baseline] for f in rows])),
            interval=np.quantile(valid, [0.025, 0.975]).tolist() if len(valid) else None,
            valid_repeats=int(len(valid)),
            wins=int(sum(f[key] > f[baseline] for f in rows)),
        )
    return out


def evaluate(raw, t, e, sites, orders, *, grouped):
    rows, matrices, seen = [], [], set()
    for i, (train, val) in enumerate(orders):
        if sorted(np.r_[train, val].tolist()) != list(range(len(t))) or seen.intersection(val):
            raise ValueError("Not a partition")
        seen.update(val)
        overlap = int(np.isin(sites[val], sites[train]).sum())
        if grouped and overlap:
            raise ValueError("Site overlap in grouped splits")
        logits, a, edges = fit_predict(raw, train, val, t[train], e[train], sites[train])
        scores, risks = {}, {}
        for k, z in logits.items():
            scores[k], risks[k] = metrics(z, t[val], e[val], discretize_labels(t[val], edges))
        pairs = pair_matrices(t[val], e[val], sites[val], risks)
        matrices.append(pairs)
        same = float(np.trace(pairs["count"]))
        diff = float(pairs["count"].sum() - same)
        for k, row in scores.items():
            np.testing.assert_allclose(pairs[k].sum() / pairs["count"].sum(), row["c"], atol=1e-12)
            row["within_site_c"] = float(np.trace(pairs[k]) / same) if same else None
            row["across_site_c"] = float((pairs[k].sum() - np.trace(pairs[k])) / diff) if diff else None
        rows.append(
            dict(
                fold=i,
                val_size=len(val),
                val_events=int(e[val].sum()),
                val_sites=len(set(sites[val])),
                seen_site_patients=overlap,
                learned_rna_fraction=a,
                within_site_pairs=int(same),
                across_site_pairs=int(diff),
                scores=scores,
            )
        )
        print(
            "grouped" if grouped else "original",
            i,
            round(a, 3),
            {k: round(v["c"], 4) for k, v in scores.items()},
            flush=True,
        )
    if len(seen) != len(t):
        raise ValueError("Validation sets incomplete")
    macro = {
        k: {field: float(np.mean([r["scores"][k][field] for r in rows])) for field in ("c", "nll")}
        for k in ARMS
    }
    pooled = {}
    for key in ARMS:
        total = sum(m["count"].sum() for m in matrices)
        within = sum(np.trace(m["count"]) for m in matrices)
        win = sum(np.trace(m[key]) for m in matrices)
        pooled[key] = dict(
            within_site_c=float(win / within) if within else None,
            across_site_c=float((sum(m[key].sum() for m in matrices) - win) / (total - within))
            if total > within
            else None,
        )
    return dict(
        folds=rows,
        macro=macro,
        pooled_pairs=pooled,
        site_bootstrap_vs_direct=clustered_summary(matrices, len(set(sites))),
    )


def load_development(archive, splits):
    path = archive / "sampled_cohort.pt"
    with path.open("rb") as f:
        digest = hashlib.sha256()
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != CACHE_HASH:
        raise ValueError("Expected the fixed local DSS cache")
    cache = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    ids = [p for p, i in sorted(cache["patients"].items(), key=lambda x: x[1])]
    if not all(p.startswith("TCGA-") and len(p.split("-")[1]) == 2 for p in ids):
        raise ValueError("Unexpected tissue source site format")
    _, sites = np.unique([p.split("-")[1] for p in ids], return_inverse=True)
    t, e = cache["time"].numpy(), cache["event"].numpy()
    raw = dict(
        rna=cache["rna"],
        mean=cache["patches"].mean(1).numpy(),
        std=cache["patches"].std(1, unbiased=False).numpy(),
    )
    original = [(x.numpy(), y.numpy()) for x, y in indices(cache, splits)]
    return raw, t, e, sites, original


def run(archive, splits):
    raw, t, e, sites, original = load_development(archive, splits)
    grouped = site_folds(sites)
    return dict(
        cache_hash=CACHE_HASH,
        n_patients=len(t),
        n_sites=len(set(sites)),
        n_events=int(e.sum()),
        ridge=RIDGE,
        inner_splits=5,
        original=evaluate(raw, t, e, sites, original, grouped=False),
        disjoint=evaluate(raw, t, e, sites, grouped, grouped=True),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("../dss_crossfold_20261206"))
    parser.add_argument("--splits", type=Path, default=Path("E:/SlotSPE/dataset_csv/splits/5fold/blca"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        result = run(args.archive, args.splits)
    with args.out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
