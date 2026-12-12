"""Fixed BLCA diagnostic. Fit paired mappings exclusively on training patients."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from threadpoolctl import threadpool_limits
import torch

from cancer_parity import dct_bin_edges, discretize_labels
from scripts.compare_survival_readouts import metrics
from scripts.site_survival import (
    BASES,
    CACHE_HASH,
    clustered_summary,
    features,
    fit_blocks,
    load_development,
    pair_matrices,
    site_folds,
)
from survival_readout import DIRECT, RIDGE, _offsets, _weighted_targets, fit_readout

ALPHA = 5.0
SHUFFLES = 20
SEED = 20261213
CONTROLS = ("direct", "late_equal")
ARMS = (*CONTROLS, "paired", "shuffle_mean")


def permutations(sites, rng, repeats):
    """Forward index maps WSI to RNA. Reverse is its inverse. Cycle within every site."""
    rows = [np.flatnonzero(sites == site) for site in np.unique(sites)]
    identity = np.arange(len(sites))
    result = [identity]
    for _ in range(repeats):
        p = identity.copy()
        for group in rows:
            ix = rng.permutation(group)
            p[ix] = np.roll(ix, 1)
        result.append(p)
    return result


def kernel_map(train, query, weights):
    """Train-centered linear KRR, returning the query smoother including the intercept."""
    n = len(train[next(iter(weights))])
    kernel = np.zeros((n, n))
    cross = np.zeros((len(query[next(iter(weights))]), n))
    for name, w in weights.items():
        a = np.asarray(train[name], dtype=float)
        b = np.asarray(query[name], dtype=float)
        center = a.mean(0)
        a = a - center
        scale = w / max(np.square(a).sum() / n, 1e-12)
        kernel += scale * (a @ a.T)
        cross += scale * ((b - center) @ a.T)
    factor = cho_factor(kernel + ALPHA * np.eye(n))
    leverage = np.diag(cho_solve(factor, kernel))
    hat = cho_solve(factor, cross.T).T
    # Intercept = training mean. Explicit centering also removes round-off.
    hat += (1.0 - hat.sum(axis=1, keepdims=True)) / n
    return hat, dict(df=float(leverage.sum()), max_leverage=float(leverage.max()))


def build_maps(raw, train, val, sites):
    """Build five out-of-site maps for Cox training and one outer validation map."""
    n = len(train)
    if len(sites) != n or np.intersect1d(train, val).size:
        raise ValueError("Invalid outer partition")
    splits = site_folds(sites)
    full = np.r_[train, val]
    seen = np.zeros(len(full), dtype=int)
    maps, diagnostics = [], []
    for tr, va in splits + [(np.arange(n), np.arange(n, len(full)))]:
        if va.min() < n and np.intersect1d(sites[tr], sites[va]).size:
            raise ValueError("Site overlap in inner cross-fit")
        seen[va] += 1
        scaler = fit_blocks(raw, train[tr])
        x = features(raw, train[tr], scaler)
        q = features(raw, full[va], scaler)
        forward, f_diag = kernel_map(x, q, BASES["wsi"])
        reverse, r_diag = kernel_map(x, q, BASES["rna"])
        maps.append((tr, va, forward, reverse))
        diagnostics.append(
            dict(
                fit_size=len(tr),
                query_size=len(va),
                outer=bool(va.min() >= n),
                from_wsi=f_diag,
                from_rna=r_diag,
            )
        )
    if (seen != 1).any():
        raise ValueError("Incomplete or duplicate cross-fit rows")
    return maps, diagnostics


def predict_raw(targets, maps, p):
    """Apply a training permutation only at the target end of each fitted map."""
    inv = np.argsort(p)
    out = {k: np.empty_like(x, dtype=float) for k, x in targets.items()}
    for tr, va, forward, reverse in maps:
        if not np.array_equal(np.sort(p[tr]), np.sort(tr)):
            raise ValueError("Permutation crosses a fitting boundary")
        out["rna"][va] = forward @ targets["rna"][p[tr]]
        for k in ("mean", "std"):
            out[k][va] = reverse @ targets[k][inv[tr]]
    return out


def mean_errors(targets, maps):
    means = {k: np.empty_like(x, dtype=float) for k, x in targets.items()}
    for tr, va, _, _ in maps:
        for k in means:
            means[k][va] = targets[k][tr].mean(0)
    return means


def raw_errors(targets, estimate, n):
    return {
        part: {
            k: float(np.square(x[ix] - estimate[k][ix]).sum())
            for k, x in targets.items()
        }
        for part, ix in (("inner", slice(n)), ("outer", slice(n, None)))
    }


def r_squared(errors, baseline):
    return {
        part: {
            k: 1.0 - val / baseline[part][k] if baseline[part][k] else None
            for k, val in block.items()
        }
        for part, block in errors.items()
    }


def decompose(original, predicted, scaler):
    """Scale predicted RNA once in outer training coordinates. Keep each block intact."""
    x = dict(predicted)
    x["rna"] = torch.from_numpy(x["rna"]).to(torch.float32)
    pred = features(x, np.arange(len(x["rna"])), scaler)
    return {k: np.concatenate([pred[k], original[k] - pred[k]], axis=1) for k in DIRECT}


def controls(blocks, t, e, labels):
    n = len(t)
    train = {k: v[:n] for k, v in blocks.items()}
    model = fit_readout(train, t, e, labels, DIRECT)
    direct = model.predict({k: v[n:] for k, v in blocks.items()})
    risk = []
    for w in BASES.values():
        model = fit_readout(train, t, e, labels, w)
        risk.append(model.predict(blocks)[:, 0] - model.intercept[0])
    avg = np.mean(risk, axis=0)
    intercept = _offsets(avg[:n], *_weighted_targets(labels, e))
    return dict(direct=direct, late_equal=avg[n:, None] + intercept)


def fit_fold(raw, train, val, t, e, sites, fold, repeats):
    """t, e and sites must be restricted to the outer training set."""
    n = len(train)
    if len(t) != n or len(e) != n:
        raise ValueError("Expected training outcomes only")
    full = np.r_[train, val]
    targets = {k: np.asarray(raw[k][full], dtype=float) for k in DIRECT}
    maps, diagnostics = build_maps(raw, train, val, sites)
    baseline = raw_errors(targets, mean_errors(targets, maps), n)
    outer = fit_blocks(raw, train)
    original = features(raw, full, outer)
    edges = dct_bin_edges(t, e, 4)
    labels = discretize_labels(t, edges)
    logits = controls(original, t, e, labels)
    perms = permutations(sites, np.random.default_rng(SEED + fold), repeats)
    changed = [int((p != perms[0]).sum()) for p in perms[1:]]
    errors = {}
    for i, p in enumerate(perms):
        key = "paired" if not i else f"shuffle_{i:02d}"
        estimate = predict_raw(targets, maps, p)
        errors[key] = raw_errors(targets, estimate, n)
        design = decompose(original, estimate, outer)
        model = fit_readout({k: v[:n] for k, v in design.items()}, t, e, labels, DIRECT)
        logits[key] = model.predict({k: v[n:] for k, v in design.items()})
    return (
        logits,
        edges,
        dict(
            maps=diagnostics,
            changed=changed,
            baseline_sse=baseline,
            prediction_sse=errors,
            paired_r2=r_squared(errors["paired"], baseline),
        ),
    )


def summarize(rows, matrices, n_sites):
    names = list(rows[0]["scores"])
    macro = {
        key: {
            field: float(np.mean([r["scores"][key][field] for r in rows]))
            for field in ("c", "nll")
        }
        for key in names
    }
    shuffled = [key for key in names if key not in ARMS]
    comparisons = {}
    for ref in (*CONTROLS, "shuffle_mean"):
        contrast = [
            dict(count=m["count"], direct=m[ref], paired=m["paired"]) for m in matrices
        ]
        result = clustered_summary(contrast, n_sites)["paired"]
        np.testing.assert_allclose(
            result["delta"], macro["paired"]["c"] - macro[ref]["c"], atol=1e-12
        )
        result["nll_delta"] = macro["paired"]["nll"] - macro[ref]["nll"]
        comparisons[ref] = result

    def total(key=None):
        vals = [r["diagnostics"] for r in rows]
        se = [
            d["baseline_sse"] if key is None else d["prediction_sse"][key] for d in vals
        ]
        return {
            p: {k: sum(x[p][k] for x in se) for k in DIRECT} for p in ("inner", "outer")
        }

    return dict(
        macro=macro,
        paired_vs=comparisons,
        folds=rows,
        shuffle_c_at_least_paired=sum(
            macro[k]["c"] >= macro["paired"]["c"] for k in shuffled
        ),
        pooled_r2={k: r_squared(total(k), total()) for k in ["paired", *shuffled]},
    )


def evaluate(raw, t, e, sites, orders, grouped, repeats=SHUFFLES):
    rows, matrices, seen = [], [], set()
    for i, (train, val) in enumerate(orders):
        if sorted(np.r_[train, val].tolist()) != list(
            range(len(t))
        ) or seen.intersection(val):
            raise ValueError("Not a partition")
        seen.update(val)
        overlap = int(np.isin(sites[val], sites[train]).sum())
        if grouped and overlap:
            raise ValueError("Site overlap in grouped splits")
        logits, edges, diagnostics = fit_fold(
            raw,
            train,
            val,
            t[train],
            e[train],
            sites[train],
            i,
            repeats,
        )
        scores, risks = {}, {}
        for key, z in logits.items():
            metric, risks[key] = metrics(
                z, t[val], e[val], discretize_labels(t[val], edges)
            )
            scores[key] = {field: float(metric[field]) for field in ("c", "nll")}
        pairs = pair_matrices(t[val], e[val], sites[val], risks)
        shuffled = [key for key in scores if key not in ARMS]
        # Average concordance credits, never risks from different shuffles.
        pairs["shuffle_mean"] = np.mean([pairs[key] for key in shuffled], axis=0)
        scores["shuffle_mean"] = {
            field: float(np.mean([scores[key][field] for key in shuffled]))
            for field in ("c", "nll")
        }
        for key, row in scores.items():
            np.testing.assert_allclose(
                pairs[key].sum() / pairs["count"].sum(), row["c"], atol=1e-12
            )
        matrices.append({k: pairs[k] for k in ("count", *ARMS)})
        rows.append(
            dict(
                fold=i,
                val_size=len(val),
                val_events=int(e[val].sum()),
                val_sites=len(set(sites[val])),
                seen_site_patients=overlap,
                diagnostics=diagnostics,
                scores=scores,
            )
        )
        print(
            "disjoint" if grouped else "original",
            i,
            {k: round(scores[k]["c"], 4) for k in ARMS},
            flush=True,
        )
    if len(seen) != len(t):
        raise ValueError("Validation sets incomplete")
    return summarize(rows, matrices, len(set(sites)))


def run(archive, splits):
    raw, t, e, sites, original = load_development(archive, splits)
    return dict(
        cache_hash=CACHE_HASH,
        n_patients=len(t),
        n_sites=len(set(sites)),
        n_events=int(e.sum()),
        ridge=RIDGE,
        weights=DIRECT,
        kernel_alpha=ALPHA,
        inner_splits=5,
        shuffles=SHUFFLES,
        shuffle_seed_base=SEED,
        bootstrap_repeats=2000,
        original=evaluate(raw, t, e, sites, original, grouped=False),
        disjoint=evaluate(raw, t, e, sites, site_folds(sites), grouped=True),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive", type=Path, default=Path("../dss_crossfold_20261206")
    )
    parser.add_argument(
        "--splits", type=Path, default=Path("E:/SlotSPE/dataset_csv/splits/5fold/blca")
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with threadpool_limits(limits=1):
        result = run(args.archive, args.splits)
    with args.out.open("x", encoding="utf8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
