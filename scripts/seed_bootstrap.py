"""Paired patient bootstrap of within-fold Harrell C differences across fixed seeds."""

import numpy as np


def _fold(fold, rng, repeats):
    try:
        t, e, base, cand = (
            np.asarray(fold[k], dtype=np.float64) for k in ("time", "event", "baseline", "candidate")
        )
    except (KeyError, ValueError, TypeError) as exc:
        raise ValueError("Expected numeric time, event, baseline and candidate arrays") from exc
    if (
        t.ndim != 1
        or t.size < 2
        or e.shape != t.shape
        or base.ndim != 2
        or base.shape[0] < 1
        or base.shape[1] != t.size
        or cand.shape != base.shape
        or not all(np.isfinite(a).all() for a in (t, e, base, cand))
        or (t < 0).any()
        or not np.isin(e, (0, 1)).all()
    ):
        raise ValueError(
            "Expected nonnegative times, binary events and aligned finite [seeds, patients] risks"
        )

    failures = np.flatnonzero(e)
    end = t[failures, None]
    comparable = (end < t) | ((end == t) & (e == 0))
    pairs = comparable.sum()
    if not pairs:
        raise ValueError("Each original fold needs at least one comparable patient pair")

    def credit(risk):
        difference = risk[failures, None] - risk
        return np.where(np.abs(difference) <= 1e-8, 0.5, difference > 0)

    # All seeds share a denominator for any patient draw. Average the changes
    # in pair credit once, then apply the same pair multiplicities to all seeds.
    change = np.zeros(comparable.shape, dtype=np.float64)
    points = np.empty(len(base))
    for i, (before, after) in enumerate(zip(base, cand)):
        delta = (credit(after) - credit(before)) * comparable
        points[i] = delta.sum() / pairs
        change += delta
    change /= len(base)

    draws = np.full(repeats, np.nan)
    weights = comparable.astype(np.float64)
    n = t.size
    p = np.full(n, 1.0 / n)
    batch = min(256, max(1, 500_000 // n))
    for start in range(0, repeats, batch):
        out = draws[start : start + batch]
        counts = rng.multinomial(n, p, size=len(out)).astype(np.float64)
        observed = counts[:, failures]
        # In an expanded resample, pair (i, j) occurs counts[i] * counts[j] times.
        num = ((counts @ change.T) * observed).sum(axis=1)
        den = ((counts @ weights.T) * observed).sum(axis=1)
        np.divide(num, den, out=out, where=den > 0)
    return points, draws


def paired_seed_interval(folds, *, repeats=2000, seed=3):
    """Estimate candidate minus baseline C, averaging equally over folds and seeds.

    Each fold has time, event (1 for failure), baseline and candidate. Risks
    are [seeds, patients], larger for earlier failure, in matched seed order.
    A draw samples patients independently within each fold, sharing counts
    across both methods and all seeds. A draw without pairs in any fold is
    discarded. Bounds are 95% percentile limits or None if no draw is valid.
    This conditions on fixed models, seeds and splits, without refitting.
    """
    if isinstance(repeats, bool) or not isinstance(repeats, (int, np.integer)) or repeats < 1:
        raise ValueError("repeats must be a positive integer")
    rng = np.random.default_rng(seed)
    results = [_fold(fold, rng, repeats) for fold in folds]
    if not results:
        raise ValueError("At least one fold is required")
    points, draws = zip(*results)
    if len({len(row) for row in points}) != 1:
        raise ValueError("All folds must have the same seeds in the same order")
    per_seed = np.mean(points, axis=0)
    macro = np.mean(draws, axis=0)
    valid = macro[np.isfinite(macro)]
    lower, upper = np.quantile(valid, [0.025, 0.975]).tolist() if valid.size else (None, None)
    return dict(
        delta=float(per_seed.mean()),
        lower=lower,
        upper=upper,
        valid_repeats=int(valid.size),
        per_seed_delta=per_seed.tolist(),
    )
