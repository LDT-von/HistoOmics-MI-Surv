"""Fixed risk readouts on two additional pathology bags. No validation outcomes are needed."""

import numpy as np

from cancer_parity import dct_bin_edges, discretize_labels
from survival_readout import CLS, COMBINED, FOUR, feature_blocks, fit_readout


def risk_metrics(pair):
    z = np.asarray(pair, dtype=float)
    if z.ndim != 2 or z.shape[1] != 2 or len(z) < 2 or not np.isfinite(z).all():
        raise ValueError("Expected two finite log risks for each patient")
    sd = z.std(axis=0)
    if (sd <= 0).any():
        raise ValueError("No variation in risk across patients")
    scale = np.sqrt(np.mean(sd**2))
    rms = np.sqrt(np.mean((z[:, 0] - z[:, 1]) ** 2))
    return dict(
        sd=float(scale),
        rms=float(rms),
        relative_rms=float(rms / scale),
        correlation=float(np.corrcoef(z.T)[0, 1]),
    )


def representation_metrics(pair):
    """Distances per feature. Use participation ratio of each centered patient Gram matrix."""
    x = np.asarray(pair, dtype=float)
    if x.ndim != 3 or x.shape[1] != 2 or len(x) < 2 or not x.shape[-1] or not np.isfinite(x).all():
        raise ValueError("Expected two finite embeddings for each patient")
    centered = x - x.mean(axis=0)
    n = len(x)
    between = np.sqrt(2 * n / (n - 1) * np.mean(centered**2))
    change = np.sqrt(np.mean((x[:, 0] - x[:, 1]) ** 2))
    ranks = []
    for y in centered.transpose(1, 0, 2):
        gram = y @ y.T
        denom = np.sum(gram**2)
        ranks.append(float(np.trace(gram) ** 2 / denom) if denom > 0 else 0.0)
    return dict(
        between_rms=float(between), change_rms=float(change), effective_rank=float(np.mean(ranks))
    )


def held_out_risks(training, extra, eligible, t, e):
    """Refit the prespecified primary-bag model. Hold primary direct inputs fixed at test time."""
    n = len(t)
    if len(e) != n or len(eligible) != len(training["rna"]) - n:
        raise ValueError("Training outcomes must exclude all held-out patients")
    if (
        eligible.dtype != bool
        or int(eligible.sum()) != len(extra)
        or extra.ndim != 3
        or extra.shape[1] != 2
    ):
        raise ValueError("Inconsistent additional views")
    y = discretize_labels(t, dct_bin_edges(t, e, 4))
    train = {k: v[:n] for k, v in training.items()}
    val = {k: v[n:][eligible] for k, v in training.items()}
    results = {}
    for kind, weights in (("four", FOUR), ("joint", COMBINED)):
        head = fit_readout(train, t, e, y, weights)
        predictions = []
        for i in range(2):
            blocks = {**val, **dict(zip(CLS, np.split(extra[:, i], 4, axis=1), strict=True))}
            predictions.append(head.predict(blocks)[:, 0] - head.intercept[0])
        results[kind] = np.stack(predictions, axis=1)
    return results


def audit(c, q):
    n = c["train_size"]
    t, e = (c[k][:n].numpy() for k in ("time", "event"))
    eligible = q["eligible"].numpy()
    other = [c[k].numpy() for k in ("rna", "mean", "std")]
    predictions, diagnostics = {}, {}
    for label, primary, extra in (
        ("geometry", c["four"], q["reference"]),
        ("region", q["four"], q["extra"]),
    ):
        blocks = feature_blocks(primary.numpy(), *other)
        z = held_out_risks(blocks, extra.numpy(), eligible, t, e)
        predictions[label] = z
        diagnostics[label] = {k: risk_metrics(a) for k, a in z.items()}
        for k, x in zip(CLS, np.split(extra.numpy(), 4, axis=2), strict=True):
            diagnostics[label][k] = representation_metrics(x)
    return predictions, diagnostics


def means(diagnostics):
    """Equal-weight summaries across precomputed matched fold/seed estimates."""
    return {
        arm: {
            key: {s: float(np.mean([d[arm][key][s] for d in diagnostics])) for s in v}
            for key, v in source.items()
        }
        for arm, source in diagnostics[0].items()
    }
