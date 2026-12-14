"""Fixed-model diagnostics for the four-CLS independent discrete readout."""

import numpy as np
import torch

from scripts.four_cls_heads import INDEPENDENT_RIDGE
from survival_readout import CLS, fit_readout


# Keep the full head fixed except for the explicitly labeled refits.
PRIMARY = ("independent", "without_synergy")
CONTRASTS = (
    (PRIMARY,)
    + tuple(
        ("independent", key)
        for key in (
            "refit_no_synergy",
            "without_fusion",
            "without_rna_cls",
            "without_wsi_cls",
            "without_joint_cls",
            "refit_modal_only",
            "additive",
            "probe",
            "rna",
            "direct",
            "late",
        )
    )
    + (("joint", "direct"), ("joint", "late"), ("joint", "rna"))
)


@torch.no_grad()
def synergy_single_inputs(model, bags, rna, device):
    """Evaluate the frozen Synergy pool on each patient's own tokens, one modality at a time."""
    if model.training or len(bags) != len(rna):
        raise ValueError("Expected frozen evaluation and paired first bags")
    result = []
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        for i, bag in enumerate(bags):
            w = bag.x[None].to(device) + model.path_type
            r = model.rna_input(rna[i : i + 1].to(device))
            result.append((model.synergy(w).float() + model.synergy(r).float()).cpu())
    return torch.cat(result).numpy()


def _summary(values):
    # Only aggregate logits. A hazard probability need not be additive.
    return dict(
        mean_by_bin=values.mean(0).tolist(),
        mean_abs_by_bin=np.abs(values).mean(0).tolist(),
        positive_fraction_by_bin=(values > 0).mean(0).tolist(),
    )


def branch_audit(head, blocks, single_sum, t, e, y):
    """Compute validation logits from the same fitted four-bin head and matched refits."""
    n = len(t)
    x = {k: np.asarray(blocks[k], dtype=float) for k in CLS}
    single_sum = np.asarray(single_sum, dtype=float)
    if (
        single_sum.ndim != 2
        or not 0 < n < len(single_sum)
        or not np.isfinite(single_sum).all()
        or any(v.shape != single_sum.shape or not np.isfinite(v).all() for v in x.values())
    ):
        raise ValueError("Missing or inconsistent four-CLS inputs")
    val = {k: v[n:] for k, v in x.items()}
    full = head.predict(val)
    pieces = {k: (val[k] - head.centers[k]) @ head.coefficients[k] for k in CLS}
    error = np.abs(head.intercept + sum(pieces.values()) - full).max()
    if full.shape != (len(single_sum) - n, 4) or not np.isfinite(error) or error > 1e-8:
        raise ValueError("Branch logit reconstruction failed")
    predictions = {"without_" + k: full - z for k, z in pieces.items()}
    predictions["without_joint_cls"] = full - pieces["fusion"] - pieces["synergy"]

    # Centering cancels the constant empty/empty term of the mixed difference.
    # For Fusion the two single-input outputs are the actual WSI and RNA CLS.
    mixed = {}
    for k, singles in (("fusion", x["wsi_cls"] + x["rna_cls"]), ("synergy", single_sum)):
        delta = x[k] - singles
        mixed[k] = (delta[n:] - delta[:n].mean(0)) @ head.coefficients[k]
    predictions["additive"] = full - sum(mixed.values())

    # Keep ridge / fraction fixed for every retained block, even though their number changes.
    train = {k: v[:n] for k, v in x.items()}
    for key, keep in (("refit_no_synergy", CLS[:3]), ("refit_modal_only", ("wsi_cls", "rna_cls"))):
        model = fit_readout(
            train,
            t,
            e,
            y,
            {k: 1 / len(keep) for k in keep},
            objective="discrete",
            ridge=INDEPENDENT_RIDGE * len(CLS) / len(keep),
        )
        predictions[key] = model.predict(val)

    return predictions, dict(
        readout="independent",
        scale="four discrete hazard logits relative to training feature means",
        max_reconstruction_error=float(error),
        branches={k: _summary(v) for k, v in pieces.items()},
        interaction_reference="omit tokens of one modality, center differences on training rows",
        centered_interaction={k: _summary(v) for k, v in mixed.items()},
    )
