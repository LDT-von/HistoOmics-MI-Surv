"""Post hoc site sensitivity of paired Harrell concordance, without changing fitted models."""

import numpy as np

from scripts.paired_guided_blca import SEEDS
from scripts.site_survival import pair_matrices


def split_pairs(matrices, a, b):
    count = matrices["count"]
    total = count.sum()
    if not total > 0:
        raise ValueError("Fold has no comparable pairs")
    same = np.eye(len(count), dtype=bool)
    out = {}
    for label, mask in (("within", same), ("across", ~same)):
        n = count[mask].sum()
        old = matrices[a][mask].sum()
        new = matrices[b][mask].sum()
        out[label] = dict(
            pairs=int(n),
            baseline=float(old / n) if n else None,
            candidate=float(new / n) if n else None,
            delta=float((new - old) / n) if n else None,
            contribution=float((new - old) / total),
        )
    return out


def leave_one(folds, n_sites, a, b):
    """Drop validation patients from one site in every fold. Preserve the original fold weights."""
    values = []
    for site in range(n_sites):
        scores = []
        for m in folds:
            active = np.arange(len(m["count"])) != site
            keep = active[:, None] & active[None, :]
            n = m["count"][keep].sum()
            if not n:
                break
            scores.append((m[b] - m[a])[keep].sum() / n)
        if len(scores) == len(folds):
            values.append(float(np.mean(scores)))
    return dict(
        valid=len(values),
        min=min(values, default=None),
        max=max(values, default=None),
        positive=sum(v > 0 for v in values),
        negative=sum(v < 0 for v in values),
    )


def site_decomposition(preds, rows, contrasts):
    arms = {k for pair in contrasts for k in pair}
    folds = []
    sites = np.unique(np.concatenate([p["sites"] for p in preds]))
    np.testing.assert_array_equal(sites, np.arange(len(sites)))
    for p in preds:
        matrices = [
            pair_matrices(p["time"], p["event"], p["sites"], {k: p["risks"][s][k] for k in arms})
            for s in SEEDS
        ]
        folds.append({key: np.mean([m[key] for m in matrices], axis=0) for key in matrices[0]})
    comparisons = {}
    for a, b in contrasts:
        items = [split_pairs(m, a, b) for m in folds]
        for item, r in zip(items, rows, strict=True):
            expected = np.mean([r["scores"][s][b]["c"] - r["scores"][s][a]["c"] for s in SEEDS])
            np.testing.assert_allclose(
                sum(x["contribution"] for x in item.values()), expected, atol=1e-12, rtol=0
            )
        summary = {}
        for group in ("within", "across"):
            active = [r[group] for r in items if r[group]["pairs"]]
            summary[group] = {
                "pairs": sum(r["pairs"] for r in active),
                "valid_folds": len(active),
                "contribution": float(np.mean([r[group]["contribution"] for r in items])),
                **{
                    k: float(np.mean([r[k] for r in active])) if active else None
                    for k in ("baseline", "candidate", "delta")
                },
            }
        comparisons[b + "_minus_" + a] = dict(
            summary=summary, delete_one=leave_one(folds, len(sites), a, b), folds=items
        )
    return comparisons
