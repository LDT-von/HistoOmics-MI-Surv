"""Within-fold, within-site WSI donor permutations for fixed RNA recipients."""

from collections.abc import Mapping

import numpy as np


def _inputs(fold, methods):
    try:
        t, e, sites = (np.asarray(fold[k]) for k in ("time", "event", "sites"))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Expected time, event and sites for each fold") from exc
    n = t.size
    if (
        t.ndim != 1
        or n < 2
        or t.dtype.kind not in "iuf"
        or not np.isfinite(t).all()
        or (t < 0).any()
        or e.shape != (n,)
        or e.dtype.kind not in "biuf"
        or not np.isin(e, (0, 1)).all()
        or sites.shape != (n,)
        or sites.dtype.kind not in "iu"
    ):
        raise ValueError("Expected aligned nonnegative times, binary events and integer site IDs")
    comparable = (e[:, None] == 1) & ((t[:, None] < t) | ((t[:, None] == t) & (e == 0)))
    earlier, later = np.nonzero(comparable)
    if not len(earlier):
        raise ValueError("Each fold needs at least one comparable pair")
    same_site = sites[:, None] == sites

    def stack(key):
        values = fold.get(key)
        if not isinstance(values, Mapping) or set(values) != set(methods):
            raise ValueError("Every fold must have the same methods in risks and losses")
        arrays = []
        for name in methods:
            x = np.asarray(values[name])
            if x.shape != (2, n, n) or x.dtype.kind != "f" or not np.isfinite(x[:, same_site]).all():
                raise ValueError(
                    f"Expected [2, N, N] float {key} with finite within-site values for {name}"
                )
            arrays.append(x)
        return np.stack(arrays).astype(np.float64, copy=False)

    return sites, earlier, later, stack("risks"), stack("losses")


def _donors(sites, repeats, rng):
    n = len(sites)
    groups = [np.flatnonzero(sites == s) for s in np.unique(sites)]
    movable = [g for g in groups if len(g) > 1]
    patients = np.arange(n)
    # Row zero is the observed pairing. Uniform bijections can retain fixed points.
    donors = np.tile(patients, (1 + repeats, 1))
    for row in donors[1:]:
        for g in movable:
            row[g] = rng.permutation(g)
    # A uniform permutation fixes one person in expectation in each nonempty group.
    changed = n - len(groups)
    counts = dict(
        patients=n,
        groups=len(groups),
        exchangeable_patients=sum(len(g) for g in movable),
        exchangeable_groups=len(movable),
        expected_changed=changed,
        expected_changed_fraction=changed / n,
        realized_changed_fraction=float(np.mean(donors[1:] != patients)),
    )
    return donors, counts


def _scores(fold, methods, repeats, rng):
    sites, early, late, risks, losses = _inputs(fold, methods)
    donors, counts = _donors(sites, repeats, rng)
    # Dimensions: metric, method, seed, observed pair followed by permutations.
    scores = np.empty((2, len(methods), 2, repeats + 1))
    recipients = np.arange(len(sites))
    batch = max(1, min(256, 500_000 // (2 * len(methods) * len(early))))
    for start in range(0, repeats + 1, batch):
        chunk = slice(start, start + batch)
        donor = donors[chunk]
        risk = risks[:, :, recipients, donor]
        diff = risk[..., early] - risk[..., late]
        # Full credit above tolerance, half credit inside the closed tie interval.
        credit2 = (diff > 1e-8).sum(axis=-1) + (diff >= -1e-8).sum(axis=-1)
        scores[0, ..., chunk] = credit2 / (2 * len(early))
        scores[1, ..., chunk] = losses[:, :, recipients, donor].mean(axis=-1)
    return scores, counts


def _summary(values):
    # [fold, seed] or [fold, seed, randomization]. Aggregate aligned draws before
    # quantiles so the randomization covariance between seeds and methods survives.
    points = values if values.ndim == 2 else values.mean(axis=-1)
    result = dict(
        mean=float(points.mean()),
        per_seed=points.mean(axis=0).tolist(),
        per_fold=points.mean(axis=1).tolist(),
        per_fold_seed=points.tolist(),
    )
    if values.ndim == 3:
        draws = values.mean(axis=(0, 1))
        result["permutation_q025_q975"] = np.quantile(draws, [0.025, 0.975]).tolist()
        result["mc_se"] = float(draws.std(ddof=1) / np.sqrt(draws.size)) if draws.size > 1 else None
    return result


def pairing_randomization(folds, reference="late", repeats=2000, seed=3):
    """Evaluate sensitivity to random within-site reassignment of pathology.

    Each fold contains time, event (1 = failure), global integer sites and
    method-keyed risks and losses [2 seeds, RNA recipient, WSI donor]. The
    diagonal is observed. Off-site cells are never used and may be NaN.
    In input fold order, draw independent permutations by repeat then by
    sorted site ID, skipping singletons. All methods and seeds share donors.

    Positive degradation means poorer scores on reassignment. Positive excess
    means greater degradation than the reference. Quantiles describe random
    reassignments, not confidence intervals. The Monte Carlo SE describes
    simulation error in the mean, conditional on fixed patients and fits.
    """
    if isinstance(repeats, bool) or not isinstance(repeats, (int, np.integer)) or repeats < 1:
        raise ValueError("repeats must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    if (
        not isinstance(folds, (list, tuple))
        or not folds
        or not all(isinstance(f, Mapping) for f in folds)
    ):
        raise ValueError("Expected a nonempty list of folds")
    risks = folds[0].get("risks")
    if (
        not isinstance(risks, Mapping)
        or not all(isinstance(k, str) and k for k in risks)
        or reference not in risks
    ):
        raise ValueError("Expected named methods including the reference")
    methods = sorted(risks)
    rng = np.random.default_rng(seed)
    scores, counts = zip(*(_scores(fold, methods, repeats, rng) for fold in folds))
    scores = np.stack(scores)
    totals = ("patients", "groups", "exchangeable_patients", "exchangeable_groups", "expected_changed")
    coverage = {k: sum(row[k] for row in counts) for k in totals}
    coverage.update(
        per_fold=list(counts),
        expected_changed_fraction=coverage["expected_changed"] / coverage["patients"],
        macro_expected_changed_fraction=float(
            np.mean([row["expected_changed_fraction"] for row in counts])
        ),
        realized_changed_fraction=sum(
            row["realized_changed_fraction"] * row["patients"] for row in counts
        )
        / coverage["patients"],
    )
    details = {name: {} for name in methods}
    for j, metric in enumerate(("c", "nll")):
        original = scores[:, j, :, :, 0]
        permuted = scores[:, j, :, :, 1:]
        change = original[..., None] - permuted if metric == "c" else permuted - original[..., None]
        ref = change[:, methods.index(reference)]
        for i, name in enumerate(methods):
            details[name][metric] = dict(
                original=_summary(original[:, i]),
                permuted=_summary(permuted[:, i]),
                degradation=_summary(change[:, i]),
                excess_vs_reference=_summary(change[:, i] - ref),
            )
    return dict(
        reference=reference,
        repeats=int(repeats),
        seed=int(seed),
        coverage=coverage,
        methods=details,
        uncertainty="Randomization quantiles, not confidence intervals. MC SE is for the permutation mean.",
    )
