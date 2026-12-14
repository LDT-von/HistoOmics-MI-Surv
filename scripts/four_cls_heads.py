"""Four-bin survival heads on one frozen feature matrix. No validation inputs at fit time."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from survival_readout import FOUR, RIDGE, Readout, _offsets, _weighted_targets, fit_readout


BINS = 4
# With four identical slopes, the penalty must equal that of one shared slope.
INDEPENDENT_RIDGE = RIDGE / BINS
DEVIATION_FACTOR = 4.0


def four_blocks(features):
    x = np.asarray(features)
    if x.ndim != 2 or not x.shape[0] or not x.shape[1] or x.shape[1] % len(FOUR):
        raise ValueError("Expected a nonempty four-CLS feature matrix")
    return dict(zip(FOUR, np.split(x, len(FOUR), axis=1)))


def _pooled_loss(theta, design, y, weight, factor):
    """Weighted discrete log loss per patient with mean and deviation penalties."""
    beta = theta[:-BINS].reshape(-1, BINS)
    mean = beta.mean(axis=1, keepdims=True)
    deviation = beta - mean
    logits = design @ beta + theta[-BINS:]
    residual = (weight * expit(logits) - y) / len(design)
    value = (weight * np.logaddexp(0.0, logits) - y * logits).sum() / len(design)
    value += 0.5 * RIDGE * (np.square(mean).sum() + factor * np.square(deviation).sum() / BINS)
    gradient = design.T @ residual + RIDGE / BINS * (mean + factor * deviation)
    return value, np.r_[gradient.ravel(), residual.sum(axis=0)]


def fit_pooled(blocks, event, labels, *, factor=DEVIATION_FACTOR):
    """Share the average slope, shrink four time-specific deviations, leave biases free."""
    e, y = np.asarray(event, dtype=float), np.asarray(labels, dtype=float)
    if (
        e.ndim != 1
        or e.shape != y.shape
        or not np.isin(e, (0, 1)).all()
        or not np.isin(y, np.arange(BINS)).all()
        or not np.isfinite(factor)
        or factor < 1
    ):
        raise ValueError("Invalid training response or deviation penalty")
    targets, weight = _weighted_targets(y, e)
    # An unpenalized logit intercept has no finite optimum for a one-class bin.
    if (targets.sum(0) <= 0).any() or ((weight - targets).sum(0) <= 0).any():
        raise ValueError("Each training bin needs an event and a surviving observation")
    parts, centers, scales = [], {}, {}
    for key, fraction in FOUR.items():
        x = np.asarray(blocks[key], dtype=float)
        if x.ndim != 2 or len(x) != len(e) or not x.shape[1] or not np.isfinite(x).all():
            raise ValueError(f"Invalid training block {key}")
        centers[key] = x.mean(axis=0)
        x = x - centers[key]
        scales[key] = np.sqrt(fraction / max(np.square(x).sum() / len(e), 1e-12))
        parts.append(x * scales[key])
    design = np.ascontiguousarray(np.concatenate(parts, axis=1))
    init = np.r_[np.zeros(design.shape[1] * BINS), _offsets(np.zeros(len(e)), targets, weight)]
    result = minimize(
        _pooled_loss,
        init,
        args=(design, targets, weight, factor),
        jac=True,
        method="L-BFGS-B",
        options=dict(maxiter=180, gtol=1e-7, ftol=1e-11),
    )
    if not result.success or not np.isfinite(result.fun) or not np.isfinite(result.x).all():
        raise RuntimeError(f"Partial pooling did not converge: {result.message}")
    slopes = result.x[:-BINS].reshape(-1, BINS)
    pieces = np.split(slopes, np.cumsum([x.shape[1] for x in parts])[:-1])
    return Readout(centers, {k: b * scales[k] for k, b in zip(FOUR, pieces)}, result.x[-BINS:])


def fit_heads(train_features, time, event, labels):
    """All five fits receive the same four frozen blocks and training outcomes."""
    blocks = four_blocks(train_features)
    args = blocks, time, event, labels, FOUR
    return {
        "pooled": fit_pooled(blocks, event, labels),
        "independent": fit_readout(*args, objective="discrete", ridge=INDEPENDENT_RIDGE),
        "historical_discrete": fit_readout(*args, objective="discrete", ridge=RIDGE),
        "shared": fit_readout(*args, objective="shared", ridge=RIDGE),
        "cox": fit_readout(*args, objective="cox", ridge=RIDGE),
    }
