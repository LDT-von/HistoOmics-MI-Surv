"""Within-site matching of paired validation embeddings, with a global site bootstrap."""

from collections.abc import Mapping

import numpy as np


def _pair_scores(embeddings, n, i, j):
    x = np.asarray(embeddings)
    if x.ndim != 4 or x.shape[:3] != (2, 2, n) or x.shape[-1] == 0 or x.dtype.kind != "f":
        raise ValueError("Expected floating embeddings [2 seeds, 2 modalities, N patients, D features]")
    x = x.astype(np.float64, copy=False)
    if not np.isfinite(x).all():
        raise ValueError("Embeddings must be finite")
    scale = np.max(np.abs(x), axis=-1, keepdims=True)
    if (scale == 0).any():
        raise ValueError("Cosine similarity is undefined for a zero vector")
    # Scaling first protects the norm from both overflow and underflow.
    x = x / scale
    x /= np.linalg.norm(x, axis=-1, keepdims=True)
    sim = x[:, 0] @ x[:, 1].swapaxes(-1, -2)
    margin = (sim[:, i, i] + sim[:, j, j]) - (sim[:, i, j] + sim[:, j, i])
    accuracy = (margin > 1e-8) + 0.5 * (np.abs(margin) <= 1e-8)
    return np.stack((accuracy, margin))  # metric, seed, patient pair


def _score_fold(fold):
    if not isinstance(fold, Mapping):
        raise ValueError("Each fold must be a mapping")
    sites = np.asarray(fold.get("sites"))
    if sites.ndim != 1 or sites.dtype.kind not in "iu":
        raise ValueError("Expected a vector of global integer site IDs")
    i, j = np.nonzero(np.triu(sites[:, None] == sites, k=1))
    if not len(i):
        raise ValueError("Each fold needs at least one within-site patient pair")
    arms = [_pair_scores(fold.get(k), len(sites), i, j) for k in ("matched", "control")]
    scores = np.stack(arms, axis=1)  # metric, arm, seed, patient pair
    counts = dict(
        patients=len(sites),
        usable_patients=len(np.union1d(i, j)),
        pairs=len(i),
        sites=len(np.unique(sites)),
        usable_sites=len(np.unique(sites[i])),
    )
    # Combining uint64 and int64 IDs directly could merge large sites in float64.
    sites = sites.astype(object)
    return sites, sites[i], scores, counts


def _site_bootstrap(scored, all_sites, repeats, seed):
    rng = np.random.default_rng(seed)
    n = len(all_sites)
    draws = rng.integers(n, size=(repeats, n))
    weights = np.zeros((repeats, n), dtype=np.int64)
    np.add.at(weights, (np.arange(repeats)[:, None], draws), 1)
    valid = np.ones(repeats, dtype=bool)
    totals = np.zeros((repeats, 2))
    for _, pair_sites, scores, _ in scored:
        index = np.searchsorted(all_sites, pair_sites)
        # Each pair belongs to one cluster. A site drawn k times contributes k
        # copies of its existing pairs, with no new pairs across copies.
        delta = (scores[:, 0] - scores[:, 1]).mean(axis=1)
        site_sums = np.zeros((n, 2))
        np.add.at(site_sums, index, delta.T)
        denom = weights @ np.bincount(index, minlength=n)
        valid &= denom > 0
        totals += (weights @ site_sums) / np.maximum(denom[:, None], 1)
    return totals[valid] / len(scored)


def _summary(points):
    return dict(
        mean=float(points.mean()),
        per_seed=points.mean(axis=0).tolist(),
        per_fold=points.mean(axis=1).tolist(),
        per_fold_seed=points.tolist(),
    )


def matching_summary(folds, repeats=2000, seed=3):
    """Contrast matched and control training on the same true validation pairs.

    Within each of five folds, compare each unordered same-site patient pair
    once. Give folds and seeds equal weight. The site interval is the percentile
    interval for matched minus control, conditional on the fitted models.
    Draw from all distinct sites, including those with no eligible pair. Omit a
    draw if any fold loses every pair. A fully empty bootstrap returns two nulls.
    """
    if not isinstance(folds, (list, tuple)) or len(folds) != 5:
        raise ValueError("Expected five validation folds")
    if isinstance(repeats, bool) or not isinstance(repeats, (int, np.integer)) or repeats < 1:
        raise ValueError("repeats must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    scored = [_score_fold(fold) for fold in folds]
    sites, pair_sites, scores, counts = zip(*scored)
    all_sites = np.unique(np.concatenate(sites))
    coverage = {key: sum(c[key] for c in counts) for key in ("patients", "usable_patients", "pairs")}
    coverage.update(
        sites=len(all_sites),
        usable_sites=len(np.unique(np.concatenate(pair_sites))),
        per_fold=list(counts),
    )
    points = np.stack([values.mean(axis=-1) for values in scores])
    draws = _site_bootstrap(scored, all_sites, int(repeats), int(seed))
    result = dict(seed=int(seed), repeats=int(repeats), coverage=coverage)
    for m, name in enumerate(("accuracy", "margin")):
        matched, control = points[:, m, 0], points[:, m, 1]
        interval = np.quantile(draws[:, m], [0.025, 0.975]).tolist() if len(draws) else [None, None]
        result[name] = dict(
            matched=_summary(matched),
            control=_summary(control),
            delta=_summary(matched - control),
            site=dict(interval=interval, valid_repeats=len(draws)),
        )
    return result
