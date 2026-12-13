"""Equal late fusion of modality-specific Cox readouts augmented with frozen CLS features."""

import numpy as np

from survival_readout import Readout, _offsets, _weighted_targets, fit_readout


BRANCH_JOINT = {"mean": 1 / 6, "std": 1 / 6, "wsi_cls": 1 / 6, "rna": 1 / 3, "rna_cls": 1 / 6}


def fit_branch_late(blocks, time, event, labels):
    """Average two independently fitted log risks and calibrate on the training rows."""
    centers, coefficients = {}, {}
    for keys in (("mean", "std", "wsi_cls"), ("rna", "rna_cls")):
        weights = {key: 2 * BRANCH_JOINT[key] for key in keys}
        branch = fit_readout(blocks, time, event, labels, weights)
        centers.update(branch.centers)
        coefficients.update({key: 0.5 * beta for key, beta in branch.coefficients.items()})
    model = Readout(centers, coefficients, np.zeros(4))
    target = _weighted_targets(np.asarray(labels), np.asarray(event))
    model.intercept = _offsets(model.predict(blocks)[:, 0], *target)
    return model
