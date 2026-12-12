"""Multiseed evaluation must respect patients, folds and the probability scale."""

import numpy as np
import pytest
import torch
from scipy.special import expit

from scripts.multiseed_survival import (
    check_cache,
    ensemble_logits,
    readouts,
    score,
    summarize,
)
from cancer_parity import dct_bin_edges, discretize_labels


def test_ensemble_averages_curves_and_handles_single_seed():
    z = np.random.default_rng(1).normal(size=(3, 14, 4)) * 2
    mean_curve = np.cumprod(expit(-z), axis=2).mean(0)
    np.testing.assert_allclose(np.cumprod(expit(-ensemble_logits(z)), axis=1), mean_curve, atol=1e-12)
    np.testing.assert_allclose(ensemble_logits(z[:1]), z[0], atol=1e-9)
    assert np.isfinite(ensemble_logits(np.full_like(z, 800.0))).all()
    for invalid in (z[0], z[:, :, :3], z[:0], z * np.nan):
        with pytest.raises(ValueError):
            ensemble_logits(invalid)


def test_cache_identity():
    train, val = torch.tensor([3, 0]), torch.tensor([2, 1])
    order = torch.cat((train, val))
    data = dict(time=torch.arange(4), event=torch.tensor([0, 1, 1, 0]))
    c = dict(seed=13, train_size=2, indices=order, **{k: v[order] for k, v in data.items()})
    check_cache(c, 13, 0, (train, val), data)
    for key, value in [
        ("seed", 29),
        ("train_size", 1),
        ("indices", order.flip(0)),
        ("time", data["time"]),
        ("prognosis_guided", True),
        ("geometry_weight", 1),
        ("event", 1 - c["event"]),
    ]:
        with pytest.raises(ValueError):
            check_cache({**c, key: value}, 13, 0, (train, val), data)


def test_matched_readouts_and_paired_summary():
    g = torch.Generator().manual_seed(9)

    def rand(d):
        return torch.randn(70, d, generator=g)

    n = 50
    c = dict(
        train_size=n,
        time=torch.arange(70).float() + 1,
        event=torch.tensor([1.0, 0.0] * 35),
        mean=rand(4),
        std=rand(4).abs(),
        rna=rand(9),
        four=rand(16),
        logits=rand(4)[n:],
    )
    new = {**c, "four": rand(16)}
    init = rand(16)
    t, e = c["time"].numpy().copy(), c["event"].numpy().copy()
    labels = discretize_labels(t, dct_bin_edges(t[:n], e[:n], 4))
    z, stats = readouts(c, new, init)
    c["time"][n:] = 0
    c["event"][n:] = 0
    for k, v in readouts(c, new, init)[0].items():
        np.testing.assert_array_equal(z[k], v)
    scores, risks = score(z, (t[n:], e[n:], labels[n:]))
    row = dict(scores={3: scores, 13: scores}, geometry={3: stats, 13: stats})
    preds = dict(time=t[n:], event=e[n:], risks={3: risks, 13: risks})
    single, repeated = (summarize([row], [preds], seeds) for seeds in [(3,), (3, 13)])
    for key, entry in single["paired"].items():
        for stat in ("delta", "lower", "upper"):
            assert repeated["paired"][key][stat] == pytest.approx(entry[stat])
