"""Train-only, regularized readouts for the frozen MIIB encoder and direct modality paths."""

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize, brentq
from scipy.special import expit, logsumexp

CLS = ("fusion", "wsi_cls", "rna_cls", "synergy")
DIRECT = {"rna": 0.5, "mean": 0.25, "std": 0.25}
MODALITIES = {"wsi": {"mean": 0.5, "std": 0.5}, "rna": {"rna": 1.0}}
FOUR = {key: 0.25 for key in CLS}
COMBINED = {**{key: w * 2 / 3 for key, w in DIRECT.items()}, **{key: w / 3 for key, w in FOUR.items()}}
RIDGE = 0.03


def feature_blocks(four, rna, mean, std):
    """RNA must already be standardized using only training fold statistics."""
    if four.ndim != 2 or four.shape[1] != 4 * mean.shape[1] or std.shape != mean.shape:
        raise ValueError("Inconsistent four-CLS and WSI widths")
    return dict(zip(CLS, np.split(four, 4, axis=1)), rna=np.clip(rna, -5.0, 5.0), mean=mean, std=std)


def _cox_risk_sets(time, event, strata=None):
    # Unique event times, all subjects observed through that time including tied censorings.
    if strata is None:
        ticks, counts = np.unique(time[event == 1], return_counts=True)
        at_risk = time[None, :] >= ticks[:, None]
    else:
        strata = np.asarray(strata)
        if strata.shape != time.shape or (strata.dtype.kind in "fc" and not np.isfinite(strata).all()):
            raise ValueError("Expected one valid stratum per training patient")
        # Ties are shared only within one stratum. One row per event, including repeated rows.
        observed = event == 1
        counts = np.ones(int(observed.sum()), dtype=float)
        at_risk = (time[None, :] >= time[observed, None]) & (strata[None, :] == strata[observed, None])
    mask = np.where(at_risk, 0.0, -np.inf)

    def loss(risk):
        scores = mask + risk[None, :]
        denom = logsumexp(scores, axis=1)
        nll = (counts @ denom - event @ risk) / counts.sum()
        grad = (counts @ np.exp(scores - denom[:, None]) - event) / counts.sum()
        return nll, grad

    return loss


def _weighted_targets(labels, event):
    bins = np.arange(4)[None, :]
    y = (labels[:, None] == bins) * event[:, None]
    weight = (labels[:, None] >= bins) * (0.5 + 0.5 * event[:, None])
    return y, weight


def _offsets(risk, y, weight):
    # Solve four train-only, smoothed intercept score equations at a fixed unit slope.
    def offset(k):
        def derivative(b):
            return weight[:, k] @ expit(risk + b) - y[:, k].sum() + expit(b) - 0.5

        bound = 50.0 + np.abs(risk).max()
        return brentq(derivative, -bound, bound)

    return np.array([offset(k) for k in range(4)])


@dataclass
class Readout:
    centers: dict
    coefficients: dict
    intercept: np.ndarray

    def predict(self, blocks):
        """Discrete hazard logits. No held-out outcomes or batch statistics used."""
        return self.intercept + sum(
            (np.asarray(blocks[k], dtype=float) - self.centers[k]) @ beta
            for k, beta in self.coefficients.items()
        )


def fit_readout(blocks, time, event, labels, weights, *, objective="cox", ridge=RIDGE, strata=None):
    """Fit a linear readout. Coefficients are returned in the original block units.

    Use a common risk score for Cox or shared-slope logistic hazards, or four
    independent slopes for the discrete control. The latter two use alpha=.5.
    Optional strata restrict Cox comparisons at fit time. The held-out log-risk
    uses a common slope and pooled training intercepts, without test-site labels.
    """
    t, e, labels = (np.asarray(a, dtype=np.float64) for a in (time, event, labels))
    if (
        t.ndim != 1
        or t.shape != e.shape
        or labels.shape != t.shape
        or not np.isfinite(t).all()
        or (t < 0).any()
        or not np.isin(e, [0, 1]).all()
        or not e.any()
        or not np.isin(labels, np.arange(4)).all()
    ):
        raise ValueError("Invalid survival outcomes or no observed events")
    if not np.isfinite(ridge) or ridge <= 0 or objective not in ("cox", "shared", "discrete"):
        raise ValueError("Invalid objective or ridge")
    if not weights or not np.isclose(sum(weights.values()), 1.0) or min(weights.values()) <= 0:
        raise ValueError("Expected positive block weights summing to one")
    centers, scales, parts = {}, {}, []
    for k, fraction in weights.items():
        x = np.asarray(blocks[k], dtype=np.float64)
        if x.ndim != 2 or x.shape[0] != len(e) or not np.isfinite(x).all():
            raise ValueError(f"Invalid training features for {k}")
        centers[k] = x.mean(0)
        x = x - centers[k]
        scales[k] = np.sqrt(fraction / max(np.square(x).sum() / len(e), 1e-12))
        parts.append(x * scales[k])
    design = np.ascontiguousarray(np.concatenate(parts, axis=1))
    y, weight = _weighted_targets(labels, e)
    if strata is not None and objective != "cox":
        raise ValueError("Stratification is available only for the Cox objective")
    cox = _cox_risk_sets(t, e, strata)
    width = 4 if objective == "discrete" else 1
    size = design.shape[1] * width
    init = np.zeros(size)
    if objective != "cox":
        init = np.r_[init, _offsets(np.zeros(len(e)), y, weight)]

    def value_grad(theta):
        beta = theta[:size].reshape(-1, width)
        z = design @ beta
        if objective == "cox":
            loss, grad = cox(z[:, 0])
            g = (design.T @ grad).ravel()
        else:
            z = z + theta[size:]
            loss = (weight * np.logaddexp(0.0, z) - y * z).sum() / len(e)
            grad = (weight * expit(z) - y) / len(e)
            slopes = grad if width == 4 else grad.sum(axis=1, keepdims=True)
            g = np.r_[(design.T @ slopes).ravel(), grad.sum(0)]
        g[:size] += ridge * theta[:size]
        return loss + 0.5 * ridge * np.square(beta).sum(), g

    result = minimize(
        value_grad, init, method="L-BFGS-B", jac=True, options=dict(maxiter=180, gtol=1e-7, ftol=1e-11)
    )
    if not result.success or not np.isfinite(result.fun):
        raise RuntimeError(f"Readout fit did not converge: {result.message}")
    beta = result.x[:size].reshape(-1, width)
    intercept = _offsets((design @ beta)[:, 0], y, weight) if objective == "cox" else result.x[size:]
    pieces = np.split(beta, np.cumsum([x.shape[1] for x in parts])[:-1])
    return Readout(centers, {k: b * scales[k] for k, b in zip(weights, pieces)}, intercept)


def fit_equal_late(blocks, time, event, labels, *, ridge=RIDGE):
    """Fit two Cox models, average their log risks and refit the four training biases.

    The disjoint inputs allow this predictor to use the same checkpoint format as
    the joint Cox model. Never average independent bin intercepts or hazard logits.
    """
    centers, coefficients = {}, {}
    for weights in MODALITIES.values():
        branch = fit_readout(blocks, time, event, labels, weights, ridge=ridge)
        centers.update(branch.centers)
        coefficients.update({k: 0.5 * v for k, v in branch.coefficients.items()})
    model = Readout(centers, coefficients, np.zeros(4))
    target = _weighted_targets(np.asarray(labels), np.asarray(event))
    model.intercept = _offsets(model.predict(blocks)[:, 0], *target)
    return model
