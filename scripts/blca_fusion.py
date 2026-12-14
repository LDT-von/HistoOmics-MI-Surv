"""BLCA first-bag fusion contrasts. All penalties fixed before the new replay."""

import numpy as np
import torch

from cancer_parity import discrete_nll
from scripts.residual_gain import fit_residual, linear_gram
from survival_readout import (
    FOUR,
    MODALITIES,
    RIDGE,
    _offsets,
    _weighted_targets,
    fit_readout,
)

PRIMARY = ("frozen_joint", "rna")
# Penalties per group of unit trace per training patient, in multiples of RIDGE.
# WSI is split equally between mean and SD, CLS equally across its four paths.
PLAN = {
    "rna": (1, 0, 0),
    "rna_2": (2, 0, 0),
    "rna_3": (3, 0, 0),
    "direct": (2, 2, 0),
    "direct_aligned": (1, 2, 0),
    "no_cls_strong": (3, 3, 0),
    "no_cls_aligned": (1, 3, 0),
    "joint": (3, 3, 3),
    "joint_aligned": (1, 3, 3),
    "frozen_no_cls": (1, 3, 0),
    "frozen_joint": (1, 3, 3),
}
FACTORS = {
    "direct": ("rna", "rna_2", "direct_aligned", "direct"),
    "joint": ("rna", "rna_3", "joint_aligned", "joint"),
}
CONTRASTS = (
    PRIMARY,
    ("frozen_joint", "frozen_no_cls"),
    ("frozen_no_cls", "rna"),
    ("frozen_joint", "joint_aligned"),
    ("frozen_joint", "joint"),
    ("frozen_joint", "direct"),
    ("frozen_joint", "late"),
    ("joint_aligned", "no_cls_aligned"),
    ("joint", "no_cls_strong"),
    ("no_cls_strong", "direct"),
    ("joint", "direct"),
    ("no_cls_aligned", "rna"),
    ("rna_cls_only", "rna"),
    ("wsi_cls_only", "wsi"),
    ("late", "rna"),
) + tuple(pair for r, s, a, f in FACTORS.values() for pair in ((s, r), (f, s), (a, r), (f, a), (f, r)))


def group_design(multipliers):
    """Represent group-specific ridge penalties with normalized block weights."""
    if len(multipliers) != 3 or any(m < 0 or not np.isfinite(m) for m in multipliers) or not any(multipliers):
        raise ValueError("Expected three nonnegative penalties, zero skips a group")
    scale = 1 / sum(1 / m for m in multipliers if m)
    weights = {
        k: scale * w / m
        for group, m in zip((MODALITIES["rna"], MODALITIES["wsi"], FOUR), multipliers)
        if m
        for k, w in group.items()
    }
    return weights, RIDGE * scale


def predict_fusion(blocks, time, event, labels):
    """Return validation logits, never requiring validation outcomes or fitting on validation rows."""
    n = len(time)
    tr = {k: v[:n] for k, v in blocks.items()}
    va = {k: v[n:] for k, v in blocks.items()}
    if any(not len(v) or not np.isfinite(v).all() for v in va.values()):
        raise ValueError("Missing or nonfinite validation features")
    result = {}
    rna = fit_readout(tr, time, event, labels, MODALITIES["rna"])
    # Remove the intercept before adding a Cox offset. Refit all four biases on training only.
    offset = rna.predict(blocks)[:, 0] - rna.intercept[0]
    target = _weighted_targets(labels, event)
    # Keep the very same WSI coordinates in both residual solves. A zero CLS
    # block must leave even the numerical conditioning of the solver unchanged.
    wsi_gram = linear_gram(blocks, MODALITIES["wsi"], n)
    cls_gram = linear_gram(blocks, FOUR, n)
    for key, penalties in PLAN.items():
        if key == "rna":
            result[key] = rna.predict(va)
        elif key.startswith("frozen_"):
            _, wsi, cls = penalties
            gram = wsi_gram if not cls else wsi_gram + (wsi / cls) * cls_gram
            extra = fit_residual(gram, time, event, offset, ridge=RIDGE * wsi)
            risk = offset + extra
            result[key] = risk[n:, None] + _offsets(risk[:n], *target)
        elif key not in ("direct", "joint"):  # Reuse the original predictions for the historical arms.
            weights, ridge = group_design(penalties)
            result[key] = fit_readout(tr, time, event, labels, weights, ridge=ridge).predict(va)
    for key in ("rna_cls", "wsi_cls"):
        result[key + "_only"] = fit_readout(tr, time, event, labels, {key: 1.0}).predict(va)
    return result


def decomposition(scores):
    """Two paths from RNA to historical fusion. Interaction is the difference of feature gains."""
    result = {}
    for name, (r, s, a, f) in FACTORS.items():
        row = {}
        for metric in ("c", "nll"):
            weak, strong, aligned, fused = [scores[key][metric] for key in (r, s, a, f)]
            row[metric] = dict(
                total=fused - weak,
                penalty_on_rna_only=strong - weak,
                added_features_at_strong=fused - strong,
                added_features_at_base=aligned - weak,
                penalty_in_fusion=fused - aligned,
                interaction=(fused - strong) - (aligned - weak),
            )
        result[name] = row
    return result


def nll_intervals(predictions, outcomes, comparisons, repeats):
    """Patient-paired percentile intervals for mean weighted NLL differences."""
    _, e, y = outcomes
    per_row = {
        key: discrete_nll(
            torch.as_tensor(z), torch.as_tensor(y), torch.as_tensor(1 - e), alpha=0.5, reduction="none"
        )
        .double()
        .numpy()
        for key, z in predictions.items()
    }
    n = len(e)
    counts = np.random.default_rng(3).multinomial(n, np.full(n, 1.0 / n), size=repeats)
    for pair, row in comparisons.items():
        a, b = pair.split("_vs_")
        delta = per_row[a] - per_row[b]
        if delta.shape != (n,) or not np.isclose(delta.mean(), row["nll"], rtol=0, atol=1e-6):
            raise ValueError("Inconsistent paired NLL")
        samples = counts @ delta / n
        lo, hi = np.quantile(samples, [0.025, 0.975])
        row["nll_interval"] = dict(lower=float(lo), upper=float(hi), valid_repeats=repeats)
