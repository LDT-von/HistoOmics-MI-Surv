"""Checks for pairing and train-only morphology fitting."""

import numpy as np
import pytest
import torch
from threadpoolctl import threadpool_limits

from scripts.paired_pretraining import check_pair
from scripts.structured_survival import ARMS, morphology


def test_morphology_does_not_fit_held_out_patients():
    rng = np.random.default_rng(33)
    x = rng.normal(size=(14, 64, 11)).astype(np.float32)
    with threadpool_limits(limits=1):
        first = morphology(x, 10, clusters=4)
        x[11:] *= -10
        second = morphology(x, 10, clusters=4)
    np.testing.assert_array_equal(first[:11], second[:11])
    np.testing.assert_allclose((first**2).sum(1), 1.0)
    for arm in ARMS.values():
        assert sum(arm.values()) == pytest.approx(1.0)


def test_paired_replay_checks_inputs_and_fold_order():
    a = dict(train_size=5, ssl_epochs=20, history=[{}] * 15)
    for key in ("indices", "time", "event", "rna", "mean", "std"):
        a[key] = torch.arange(8)
    check_pair(a, dict(a))
    for key in ("indices", "time", "event", "rna", "mean", "std"):
        b = dict(a)
        b[key] = a[key].flip(0)
        with pytest.raises(ValueError, match="Mismatched"):
            check_pair(a, b)
    with pytest.raises(ValueError, match="training sets"):
        check_pair(a, dict(a, train_size=6))
