"""Paired patient bootstrap for a macro-average of within-fold Harrell C differences."""

import numpy as np


def _fold_delta(fold, repeats, rng):
    time, event, baseline, candidate = (
        np.asarray(fold[key], dtype=np.float64) for key in ("time", "event", "baseline", "candidate")
    )
    if (
        time.ndim != 1
        or time.size < 2
        or any(
            x.shape != time.shape or not np.isfinite(x).all() for x in (time, event, baseline, candidate)
        )
    ):
        raise ValueError("Each fold needs equal-length finite vectors for at least two patients")
    if not np.isin(event, [0, 1]).all():
        raise ValueError("Each event must be 0 or 1")
    observed = np.flatnonzero(event)
    if not observed.size:
        raise ValueError("No comparable pairs in original fold")

    # Rows are observed failures. At a shared time only failure vs censor counts.
    comparable = (time[observed, None] < time) | ((time[observed, None] == time) & (event == 0))
    if not comparable.any():
        raise ValueError("No comparable pairs in original fold")

    def concordance(risk):
        diff = risk[observed, None] - risk
        return np.where(np.abs(diff) <= 1e-8, 0.5, diff > 0)

    change = comparable * (concordance(candidate) - concordance(baseline))
    point = change.sum() / comparable.sum()
    # A pair i,j occurs count[i]*count[j] times in a resample. Keep only
    # event-by-patient matrices and bounded batches of resampling counts.
    weights = comparable.astype(np.float64)
    samples = np.full(repeats, np.nan)
    n = time.size
    batch_size = min(256, max(1, 500_000 // n))
    for start in range(0, repeats, batch_size):
        out = samples[start : start + batch_size]
        counts = rng.multinomial(n, np.full(n, 1.0 / n), size=len(out)).astype(np.float64)
        failures = counts[:, observed]
        numerator = ((counts @ change.T) * failures).sum(axis=1)
        denominator = ((counts @ weights.T) * failures).sum(axis=1)
        np.divide(numerator, denominator, out=out, where=denominator > 0)
    return point, samples


def paired_interval(folds, *, repeats=2000, seed=3):
    """Estimate candidate minus baseline C with a two-sided 95% percentile interval.

    Each fold contains aligned vectors time, event (1 for observed), baseline
    and candidate (larger means earlier failure). Resample patients independently
    within each fold and use identical draws for both models. Discard a replicate
    if any fold has no comparable pairs. Bounds are None if all draws fail.

    Conditional on fixed predictions and splits. This does not measure retraining
    variability, adjust for model selection, or account for overlapping train sets.
    """
    if not isinstance(repeats, (int, np.integer)) or repeats < 1:
        raise ValueError("repeats must be a positive integer")
    rng = np.random.default_rng(seed)
    results = [_fold_delta(fold, repeats, rng) for fold in folds]
    if not results:
        raise ValueError("At least one fold is required")
    points, draws = zip(*results)
    averages = np.mean(draws, axis=0)
    valid = averages[np.isfinite(averages)]
    bounds = np.quantile(valid, [0.025, 0.975]).tolist() if valid.size else [None, None]
    return dict(
        delta=float(np.mean(points)), lower=bounds[0], upper=bounds[1], valid_repeats=int(valid.size)
    )
