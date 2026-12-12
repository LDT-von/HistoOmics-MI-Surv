"""Training-only ablation of tissue source site directions in UNI features."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from threadpoolctl import threadpool_limits
import torch

from cancer_parity import dct_bin_edges, dct_risk, discrete_survival, discretize_labels
from scripts.compare_survival_readouts import metrics
from scripts.site_survival import (
    CACHE_HASH,
    clustered_summary,
    features,
    fit_blocks,
    load_development,
    pair_matrices,
    site_folds,
)
from survival_readout import (
    DIRECT,
    MODALITIES,
    RIDGE,
    _offsets,
    _weighted_targets,
    fit_readout,
)


SHUFFLES = 20
ARMS = ("wsi", "direct", "late_equal")


def remove_means(x, sites):
    """Fit a projection matrix on the first len(sites) rows. Never use validation sites."""
    n = len(sites)
    if not 0 < n <= len(x) or x.ndim != 2 or np.ndim(sites) != 1:
        raise ValueError("Expected training sites and a train-first matrix")
    tr = x[:n].astype(float)
    center = tr.mean(0)
    z = x - center
    means = np.stack([z[:n][sites == s].mean(0) for s in np.unique(sites)])
    _, singular, vt = np.linalg.svd(means, full_matrices=False)
    q = vt[singular > max(singular[0] * 1e-10, 1e-12)]
    projected = z - (z @ q.T) @ q
    return projected, dict(
        rank=len(q),
        removed_fraction=float(1 - np.square(projected[:n]).sum() / max(np.square(z[:n]).sum(), 1e-14))
        if np.any(z[:n])
        else 0.0,
    )


def nearest(blocks, n):
    """Training identifiers are not features. Cosine distance on two equally weighted blocks."""
    values = []
    for key in MODALITIES["wsi"]:
        z = np.asarray(blocks[key], dtype=float)
        z = z - z[:n].mean(0)
        values.append(z / max(1e-12, np.linalg.norm(z[:n])))
    x = np.concatenate(values, axis=1)
    x /= np.maximum(1e-12, np.linalg.norm(x, axis=1, keepdims=True))
    return (x[n:] @ x[:n].T).argmax(axis=1)


def predict(blocks, t, e, settings):
    """Produce model predictions before seeing validation times, events or site codes."""
    n = len(t)
    if len(e) != n or any(g is not None and len(g) != n for _, g in settings):
        raise ValueError("Expected training outcomes and sites")
    edges = dct_bin_edges(t, e, 4)
    y = discretize_labels(t, edges)
    target = _weighted_targets(y, e)

    def train(x):
        return {k: a[:n] for k, a in x.items()}

    rna = fit_readout(train(blocks), t, e, y, MODALITIES["rna"])
    rna_z = rna.predict(blocks)
    expr = rna_z[:, 0] - rna.intercept[0]
    diagnostics = {}
    for setting, group in settings:
        current = dict(blocks)
        if group is not None:
            for k in MODALITIES["wsi"]:
                current[k], stat = remove_means(blocks[k], group)
                if setting == "projected":
                    diagnostics[k] = stat
        wsi = fit_readout(train(current), t, e, y, MODALITIES["wsi"])
        direct = fit_readout(train(current), t, e, y, DIRECT)
        z = wsi.predict(current)
        avg = 0.5 * (z[:, 0] - wsi.intercept[0] + expr)
        late = avg[n:, None] + _offsets(avg[:n], *target)
        logits = dict(wsi=z[n:], direct=direct.predict(current)[n:], late_equal=late)
        yield setting, logits, nearest(current, n), edges, diagnostics, rna_z[n:]


def fold_scores(raw, t, e, sites, train, val, index, grouped):
    s = sites[train]
    if np.intersect1d(train, val).size or (grouped and np.intersect1d(s, sites[val]).size):
        raise ValueError("Overlap across train and validation")
    x = features(raw, np.r_[train, val], fit_blocks(raw, train))
    rng = np.random.default_rng(13 + index)
    settings = [("raw", None), ("projected", s)]
    settings.extend((f"shuffle{i}", rng.permutation(s)) for i in range(SHUFFLES))
    scores, risks, hit = {}, {}, {}
    for setting, logits, nn, edges, diag, _ in predict(x, t[train], e[train], settings):
        for key, z in logits.items():
            name = f"{key}_{setting}"
            scores[name], risks[name] = metrics(z, t[val], e[val], discretize_labels(t[val], edges))
        if not grouped:
            hit[setting] = float((s[nn] == sites[val]).mean())
    matrices = pair_matrices(t[val], e[val], sites[val], risks)
    for k in ARMS:
        keys = [f"{k}_shuffle{i}" for i in range(SHUFFLES)]
        matrices[k + "_placebo"] = np.mean([matrices.pop(key) for key in keys], axis=0)
        scores[k + "_placebo"] = {
            metric: float(np.mean([scores[key][metric] for key in keys])) for metric in ("c", "nll")
        }
    if not grouped:
        hit["chance"] = float((sites[val, None] == s).mean())
        hit["placebo"] = float(np.mean([hit.pop(f"shuffle{i}") for i in range(SHUFFLES)]))
    return dict(
        fold=index,
        val_size=len(val),
        val_events=int(e[val].sum()),
        diagnostics=diag,
        nearest=hit,
        scores={key: v for key, v in scores.items() if "_shuffle" not in key},
        shuffled_c={k: [scores[f"{k}_shuffle{i}"]["c"] for i in range(SHUFFLES)] for k in ARMS},
    ), matrices


def evaluate(raw, t, e, sites, orders, grouped):
    rows, matrices = [], []
    for i, (tr, va) in enumerate(orders):
        row, pairs = fold_scores(raw, t, e, sites, tr, va, i, grouped)
        rows.append(row)
        matrices.append(pairs)
        print("disjoint" if grouped else "original", i, flush=True)
    macro = {
        key: {s: float(np.mean([row["scores"][key][s] for row in rows])) for s in ("c", "nll")}
        for key in rows[0]["scores"]
    }
    paired = {}
    for arm in ARMS:
        for reference in ("raw", "placebo"):
            a, b = arm + "_" + reference, arm + "_projected"
            subset = [{k: m[k] for k in ("count", a, b)} for m in matrices]
            delta = clustered_summary(subset, len(np.unique(sites)), baseline=a)[b]
            np.testing.assert_allclose(delta["delta"], macro[b]["c"] - macro[a]["c"], atol=1e-12)
            paired[b + "_minus_" + reference] = delta
    nearest_by_site = {
        k: float(np.average([r["nearest"][k] for r in rows], weights=[r["val_size"] for r in rows]))
        for k in rows[0]["nearest"]
    }
    return dict(macro=macro, paired=paired, nearest=nearest_by_site, folds=rows)


def within_site_summary(sites, patients, events):
    """Resample entire site statistics. No between-site pairs enter the estimand."""
    count = np.array([m["count"].item() for m in sites])
    ok = count > 0
    if not ok.any():
        raise ValueError("No comparable within-site pairs")
    s = len(sites)
    draws = np.random.default_rng(3).multinomial(s, np.full(s, 1 / s), size=2000)
    valid = (draws @ count) > 0
    draws = draws[valid]
    scores, numerators, paired = {}, {}, {}
    for key in sorted(sites[0].keys() - {"count"}):
        num = numerators[key] = np.array([m[key].item() for m in sites])
        scores[key] = dict(
            pooled=float(num.sum() / count.sum()),
            equal_site=float(np.mean(num[ok] / count[ok])),
        )
    for arm in ARMS:
        diff = numerators[arm + "_projected"] - numerators[arm + "_raw"]
        delta = (draws @ diff) / (draws @ count)
        paired[arm] = dict(
            delta=float(diff.sum() / count.sum()),
            interval=np.quantile(delta, [0.025, 0.975]).tolist(),
            wins=int((diff > 0).sum()),
            ties=int((ok & (diff == 0)).sum()),
        )
    return dict(
        n_sites=s,
        sites_with_pairs=int(ok.sum()),
        patients=patients,
        events=events,
        pairs=int(count.sum()),
        valid_repeats=int(valid.sum()),
        scores=scores,
        paired=paired,
    )


def leave_one_site_out(raw, t, e, sites):
    measures = []
    for site in np.unique(sites):
        tr, va = np.flatnonzero(sites != site), np.flatnonzero(sites == site)
        x = features(raw, np.r_[tr, va], fit_blocks(raw, tr))
        settings = [("raw", None), ("projected", sites[tr])]
        risk = {}
        for label, logits, _, _, _, rna in predict(x, t[tr], e[tr], settings):
            for key, z in logits.items():
                risk[key + "_" + label] = dct_risk(discrete_survival(torch.from_numpy(z)).numpy())
        risk["rna"] = dct_risk(discrete_survival(torch.from_numpy(rna)).numpy())
        measures.append(pair_matrices(t[va], e[va], np.zeros(len(va), dtype=int), risk))
    return within_site_summary(measures, len(t), int(e.sum()))


def run(archive, splits):
    raw, t, e, sites, orders = load_development(archive, splits)
    return dict(
        cache_hash=CACHE_HASH,
        n_patients=len(t),
        n_events=int(e.sum()),
        ridge=RIDGE,
        shuffles=SHUFFLES,
        bootstrap_repeats=2000,
        seed_base=13,
        original=evaluate(raw, t, e, sites, orders, False),
        disjoint=evaluate(raw, t, e, sites, site_folds(sites), True),
        leave_one_out=leave_one_site_out(raw, t, e, sites),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, default=Path("../dss_crossfold_20261206"))
    p.add_argument("--splits", type=Path, default=Path("E:/SlotSPE/dataset_csv/splits/5fold/blca"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        report = run(args.archive, args.splits)
    with args.out.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
