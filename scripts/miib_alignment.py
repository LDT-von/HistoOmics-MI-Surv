"""Frozen-feature geometry diagnostics. No outcome data or permutations are needed."""

import numpy as np


BRANCHES = ("fusion", "wsi_cls", "rna_cls", "synergy")
BATCH = 8


def _unit(matrix):
    norm = np.linalg.norm(matrix)
    if not np.isfinite(norm):
        raise ValueError("Nonfinite kernel norm")
    return matrix / norm if norm else np.zeros_like(matrix)


def _gram(x):
    # Subtracting the first row first also makes repeated decimals exactly constant.
    x = x - x[:1]
    x -= x.mean(0)
    return _unit(x @ x.T)


def _measure(blocks):
    """Use the four targets of cls_geometry_loss on one group of clean features."""
    wsi = _unit(_gram(blocks["mean"]) + _gram(blocks["std"]))
    rna = _gram(blocks["rna"])
    product = wsi * rna
    product -= product.mean(0)
    product -= product.mean(1, keepdims=True)
    targets = (_unit(wsi + rna), wsi, rna, _unit(product))
    stats = {}
    for name, target in zip(BRANCHES, targets):
        actual = _gram(blocks[name])
        if len(actual) < 2 or not actual.any() or not target.any():
            continue
        # The permutation average of B is tr(B) * H / (n - 1) for centered B,
        # where H centers the rows. Thus <A, E[B]> uses only the two traces.
        observed = float(np.sum(actual * target))
        expected = float(actual.trace() * target.trace() / (len(actual) - 1))
        stats[name] = observed, expected
    return stats


def _summary(groups):
    result = {}
    for name in BRANCHES:
        valid = [g[name] for g in groups if name in g]
        obs, expected, excess = None, None, None
        if valid:
            obs, expected = np.mean(valid, axis=0).tolist()
            excess = obs - expected
        result[name] = dict(
            observed=obs, permutation_expectation=expected, excess=excess, valid_groups=len(valid)
        )
    return result


def alignment_report(blocks, n):
    """Compute alignment separately within train and validation, using pre-clipped RNA.

    Groups of eight are consecutive rows of the clean frozen features, not training
    logs. Incomplete groups only enter the whole split. Undefined kernel cosines
    are excluded per branch and reported as null if no valid group remains.
    """
    data = {key: np.asarray(blocks[key], dtype=np.float64) for key in (*BRANCHES, "mean", "std", "rna")}
    size = data["fusion"].shape[:1]
    for name, x in data.items():
        if x.ndim != 2 or x.shape[:1] != size or not x.shape[1] or not np.isfinite(x).all():
            raise ValueError(f"Expected aligned finite matrices, invalid {name}")
    if not isinstance(n, (int, np.integer)) or isinstance(n, bool) or not 0 < n < size[0]:
        raise ValueError("Expected a nonempty training and validation split")

    def measure(a, b):
        return _measure({key: x[a:b] for key, x in data.items()})

    result = {}
    for key, start, stop in (("train", 0, int(n)), ("val", int(n), size[0])):
        batches = [measure(i, i + BATCH) for i in range(start, stop - BATCH + 1, BATCH)]
        result[key] = dict(
            n=stop - start,
            whole=_summary([measure(start, stop)]),
            batches_of_8=_summary(batches),
            batch_count=len(batches),
            dropped_from_batches=(stop - start) % BATCH,
        )
    return result
