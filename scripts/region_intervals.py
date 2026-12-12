"""Paired patient and global-site intervals for two-view log-risk stability."""

import numpy as np


def _prepare(fold):
    try:
        sites, baseline, candidate = (np.asarray(fold[k]) for k in ("sites", "baseline", "candidate"))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Each fold requires sites, baseline and candidate") from exc
    if (
        sites.ndim != 1
        or len(sites) < 2
        or sites.dtype.kind not in "iu"
        or (sites < 0).any()
        or baseline.ndim != 3
        or baseline.shape[0] == 0
        or baseline.shape[1:] != (len(sites), 2)
        or candidate.shape != baseline.shape
        or any(x.dtype.kind != "f" or not np.isfinite(x).all() for x in (baseline, candidate))
    ):
        raise ValueError(
            "Expected nonnegative integer sites and finite floating [seeds, patients, 2] risks"
        )
    # Patients first, then model, seed and view. A common power-of-two scaling
    # per model/seed leaves ratios unchanged and limits overflow when squaring.
    risks = np.stack((baseline, candidate), axis=1).transpose(2, 1, 0, 3).astype(np.float64)
    exponent = np.frexp(np.max(np.abs(risks), axis=(0, 3), keepdims=True))[1]
    return sites, np.ldexp(risks, -exponent)


def _ratios(x, counts):
    """Return [draws, models], invalidating a draw if any seed has zero pooled SD."""
    # Subtract a sampled person's risk before centering. Constant resampled
    # views then have exactly zero variance, even for decimal-valued risks.
    centered = x[None] - x[counts.argmax(axis=1)][:, None]
    size = np.maximum(counts.sum(axis=1), 1)
    means = np.einsum("bp,bpmsv->bmsv", counts, centered) / size[:, None, None, None]
    centered -= means[:, None]
    # The sample size cancels between the mean squared change and pooled variance.
    pooled = 0.5 * np.einsum("bp,bpmsv,bpmsv->bms", counts, centered, centered)
    change = np.einsum("bp,pms->bms", counts, (x[..., 1] - x[..., 0]) ** 2)
    ratio2 = np.full_like(pooled, np.nan)
    np.divide(change, pooled, out=ratio2, where=pooled > 0)
    return np.sqrt(ratio2).mean(axis=2)


def _interval(prepared, repeats, rng, site_indices=None, n_sites=None):
    deltas = np.zeros(repeats)
    batch = max(1, min(256, 500_000 // max(x.size for _, x in prepared)))
    # Patient counts are drawn independently in each fold. Site counts are
    # sampled once per draw and applied across all folds, without renormalizing
    # site sizes within a fold or drawing secondary patient samples.
    if site_indices is not None:
        site_counts = rng.multinomial(n_sites, np.full(n_sites, 1.0 / n_sites), size=repeats)
    for i, (_, x) in enumerate(prepared):
        n = len(x)
        for start in range(0, repeats, batch):
            out = deltas[start : start + batch]
            if site_indices is None:
                counts = rng.multinomial(n, np.full(n, 1.0 / n), size=len(out))
            else:
                counts = site_counts[start : start + batch, :][:, site_indices[i]]
            scores = _ratios(x, counts.astype(np.float64))
            out += scores[:, 1] - scores[:, 0]
    valid = deltas[np.isfinite(deltas)] / len(prepared)
    bounds = np.quantile(valid, [0.025, 0.975]).tolist() if valid.size else [None, None]
    return dict(interval=bounds, valid_repeats=int(valid.size))


def region_intervals(folds, repeats=2000, seed=3):
    """Compare paired two-bag log risks across five held-out folds.

    The statistic is RMS(view 1 - view 2) divided by the square root of the
    mean of the two population variances, averaged equally over seeds and
    folds. A negative candidate-minus-baseline difference favors the candidate.

    Each fold supplies integer global sites [patients] and matched baseline
    and candidate arrays [seeds, patients, 2]. Both methods and all seeds
    share each resample. The seeded generator draws patients by fold first,
    then global sites in sorted ID order. Drop a repeat if any fold is empty
    or any model/seed in any fold has zero pooled variance. The 95% percentile
    intervals condition on these fixed predictions, bags, seeds and folds.
    """
    if isinstance(repeats, bool) or not isinstance(repeats, (int, np.integer)) or repeats < 1:
        raise ValueError("repeats must be a positive integer")
    if not isinstance(folds, (list, tuple)) or len(folds) != 5:
        raise ValueError("Expected five validation folds")
    prepared = [_prepare(fold) for fold in folds]
    if len({x.shape[2] for _, x in prepared}) != 1:
        raise ValueError("Seed counts must agree across folds")
    observed = [_ratios(x, np.ones((1, len(x))))[0] for _, x in prepared]
    if not np.isfinite(observed).all():
        raise ValueError("Every original fold/model/seed needs positive pooled variance")
    baseline, candidate = np.mean(observed, axis=0).tolist()
    ids = sorted({int(site) for sites, _ in prepared for site in sites})
    dense = {site: i for i, site in enumerate(ids)}
    indices = [np.array([dense[int(site)] for site in sites]) for sites, _ in prepared]
    rng = np.random.default_rng(seed)
    return dict(
        baseline=baseline,
        candidate=candidate,
        delta=candidate - baseline,
        patient=_interval(prepared, repeats, rng),
        site=_interval(prepared, repeats, rng, indices, len(ids)),
    )
