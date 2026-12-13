"""Paired four-condition interaction in Harrell C and per-patient NLL."""

import numpy as np


def _fold(data):
    try:
        sites, time, event, risks, losses = (
            np.asarray(data[k]) for k in ("sites", "time", "event", "risks", "losses")
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Expected sites, time, event, risks and losses") from exc
    n = sites.size
    if (
        sites.ndim != 1
        or n < 2
        or sites.dtype.kind not in "iu"
        or (sites < 0).any()
        or time.shape != (n,)
        or time.dtype.kind not in "iuf"
        or not np.isfinite(time).all()
        or (time < 0).any()
        or event.shape != (n,)
        or not np.isin(event, (0, 1)).all()
        or risks.ndim != 3
        or risks.shape[0] == 0
        or risks.shape[1:] != (4, n)
        or losses.shape != risks.shape
        or any(x.dtype.kind != "f" or not np.isfinite(x).all() for x in (risks, losses))
    ):
        raise ValueError(
            "Expected aligned integer sites, times, binary events and [seeds, 4, patients] floats"
        )

    failures = np.flatnonzero(event)
    end = time[failures, None]
    comparable = (end < time) | ((end == time) & (event == 0))
    pairs = comparable.sum()
    if not pairs:
        raise ValueError("Each original fold must have comparable patients")

    def credit(risk):
        diff = risk[failures, None] - risk
        return np.where(np.abs(diff) <= 1e-8, 0.5, diff > 0)

    # Only the denominators are shared. Score each condition before differencing.
    # This lets each draw reuse the mean change in credit over fixed training seeds.
    change = np.zeros(comparable.shape, dtype=np.float64)
    c = np.empty(len(risks))
    for i, (a, b, c_view, d) in enumerate(risks.astype(np.float64, copy=False)):
        interaction = ((credit(d) - credit(c_view)) - (credit(b) - credit(a))) * comparable
        c[i] = interaction.sum() / pairs
        change += interaction
    a, b, c_view, d = losses.astype(np.float64, copy=False).transpose(1, 0, 2)
    loss_change = (d - c_view) - (b - a)
    points = np.stack((c, loss_change.mean(axis=1)))
    kernels = failures, comparable.astype(np.float64), change / len(risks), loss_change.mean(axis=0)
    return sites, points, kernels


def _resampled(kernels, weights):
    failures, comparable, change, loss_change = kernels
    # A pair i,j occurs w_i*w_j times. A loss for patient i occurs w_i times.
    observed = weights[:, failures]
    pairs = ((weights @ comparable.T) * observed).sum(axis=1)
    net_credit = ((weights @ change.T) * observed).sum(axis=1)
    n = weights.sum(axis=1)
    scores = np.full((2, len(weights)), np.nan)
    np.divide(net_credit, pairs, out=scores[0], where=pairs > 0)
    np.divide(weights @ loss_change, n, out=scores[1], where=n > 0)
    return scores


def _interval(draws):
    valid = draws[np.isfinite(draws)]
    bounds = np.quantile(valid, [0.025, 0.975]).tolist() if valid.size else [None, None]
    return dict(interval=bounds, valid_repeats=int(valid.size))


def coverage_intervals(folds, repeats=2000, seed=3):
    """Estimate (D-C)-(B-A), equally weighting seeds and validation folds.

    Conditions A/B are small/large bags for original training, C/D small/large
    bags for dual-view training. Each fold supplies global integer sites,
    time, event (1 = failure) and floating risks and losses [seeds, 4, patients].
    Higher risk predicts earlier failure. Positive C or negative NLL interactions
    favor dual-view training for the change from small to large bags.

    Draw patients separately by fold, then draw global sites in sorted ID order.
    Each resample is shared across methods, seeds and metrics. An empty fold
    invalidates both metrics, while a nonempty fold with no pairs only invalidates
    C. The 95% percentile intervals condition on fixed predictions and splits.
    """
    if isinstance(repeats, bool) or not isinstance(repeats, (int, np.integer)) or repeats < 1:
        raise ValueError("repeats must be a positive integer")
    if not isinstance(folds, (list, tuple)) or len(folds) != 5:
        raise ValueError("Expected five validation folds")
    prepared = [_fold(fold) for fold in folds]
    if len({points.shape[1] for _, points, _ in prepared}) != 1:
        raise ValueError("Seed counts must agree across folds")
    points = np.stack([p for _, p, _ in prepared])
    rng = np.random.default_rng(seed)
    patient = np.zeros((2, repeats))
    site = np.zeros_like(patient)
    batch = min(256, max(1, 500_000 // max(len(ids) for ids, _, _ in prepared)))
    for ids, _, kernels in prepared:
        n = len(ids)
        p = np.full(n, 1.0 / n)
        for start in range(0, repeats, batch):
            out = patient[:, start : start + batch]
            counts = rng.multinomial(n, p, size=out.shape[1]).astype(np.float64)
            out += _resampled(kernels, counts)

    unique = sorted({int(s) for ids, _, _ in prepared for s in ids})
    dense = {s: i for i, s in enumerate(unique)}
    columns = [np.array([dense[int(s)] for s in ids]) for ids, _, _ in prepared]
    m = len(unique)
    for start in range(0, repeats, batch):
        out = site[:, start : start + batch]
        counts = rng.multinomial(m, np.full(m, 1.0 / m), size=out.shape[1]).astype(np.float64)
        for ix, (_, _, kernels) in zip(columns, prepared):
            out += _resampled(kernels, counts[:, ix])

    return {
        metric: dict(
            delta=float(points[:, j].mean()),
            fold_deltas=points[:, j].mean(axis=1).tolist(),
            per_seed_delta=points[:, j].mean(axis=0).tolist(),
            patient=_interval(patient[j] / len(prepared)),
            site=_interval(site[j] / len(prepared)),
        )
        for j, metric in enumerate(("c", "nll"))
    }
