"""Negative control: reassign standardized RNA only while fitting the self-supervised encoder."""

from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
import torch

import comparison_miib as miib


def donors(sites, group, fold):
    """A fixed within-training-fold site cycle, independent of outcomes and optimizer randomness."""
    s = np.asarray(sites)
    if s.ndim != 1 or not len(s) or s.dtype.kind not in "iu":
        raise ValueError("Expected nonempty integer sites")
    if group not in ("original", "disjoint") or type(fold) is not int or not 0 <= fold < 5:
        raise ValueError("Unknown split")
    rng = np.random.default_rng(20261213 + fold + 100 * (group == "disjoint"))
    out = np.arange(len(s), dtype=np.int64)
    for site in np.unique(s):
        ix = rng.permutation(np.flatnonzero(s == site))
        out[ix] = np.roll(ix, 1)
    size = (s[:, None] == s[None, :]).sum(axis=1)
    if not np.array_equal(s[out], s) or not np.array_equal(out == np.arange(len(s)), size == 1):
        raise ValueError("Wrong within-site assignment")
    return torch.from_numpy(out)


@contextmanager
def ssl_pairing(mapping):
    """Single-process adapter. Keep the frozen probe and evaluation fully paired."""
    if (
        not isinstance(mapping, torch.Tensor)
        or mapping.dtype != torch.long
        or mapping.ndim != 1
        or mapping.device.type != "cpu"
        or not len(mapping)
        or not torch.equal(mapping.sort().values, torch.arange(len(mapping)))
    ):
        raise ValueError("Expected a permutation of training RNA rows")
    use = mapping.clone()
    audit = dict(fit_calls=0, probe_calls=0, changed=int((use != torch.arange(len(use))).sum()))
    fit = miib.fit_miib
    probe = miib.fit_frozen_probe

    def controlled(plan, train, val_bags, val_rna, schedules, device, likelihood, **kwargs):
        if audit["fit_calls"] or kwargs.get("prognosis_guided") or kwargs.get("geometry_weight") != 1.0:
            raise ValueError("Expected one unguided region-view fit with geometry weight 1")
        if len(train["bags"]) != len(use) or len(train["rna"]) != len(use):
            raise ValueError("Wrong training fold size")
        audit["fit_calls"] += 1
        private = dict(bags=train["bags"], rna=train["rna"][use])

        def restore(model, model_kwargs, config, batch, bags, rna, *args, **opts):
            if (
                audit["probe_calls"]
                or batch is not private
                or bags is not val_bags
                or rna is not val_rna
                or model.training
                or any(p.requires_grad for p in model.parameters())
            ):
                raise RuntimeError("Unexpected probe boundary")
            audit["probe_calls"] += 1
            return probe(model, model_kwargs, config, train, bags, rna, *args, **opts)

        with patch.object(miib, "fit_frozen_probe", restore):
            return fit(plan, private, val_bags, val_rna, schedules, device, likelihood, **kwargs)

    with patch.object(miib, "fit_miib", controlled):
        yield audit
    if audit["fit_calls"] != 1 or audit["probe_calls"] != 1:
        raise RuntimeError("Missing pretraining or frozen-probe boundary")
