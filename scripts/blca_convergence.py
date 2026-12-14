"""Training-only stability checks for the shared BLCA encoder."""

from collections import deque

import numpy as np
import torch

import comparison_miib as miib
from survival_readout import CLS

MIN_EPOCH = 20
MAX_EPOCH = 100
WINDOW = 12
MIN_DELTA = 1e-3
DRIFT_LIMIT = 0.05


def loss_trend(losses, ema, best):
    """Heuristic in loss units. Staleness alone cannot establish a plateau."""
    if len(ema) < WINDOW:
        return dict(trend="warmup")
    values = np.asarray(ema[-WINDOW:])
    x = np.linspace(-0.5, 0.5, WINDOW)
    change = float((x @ values) / (x @ x))
    span = float(np.ptp(values))
    raw_sd = float(np.std(losses[-WINDOW:]))
    gap = float(values[-1] - best)
    if change > 0.005:
        trend = "degrading"
    elif change < -0.005:
        trend = "improving"
    elif span > 0.015 or raw_sd > 0.02:
        trend = "oscillating"
    elif gap > 0.01:
        trend = "degrading"
    else:
        trend = "stable"
    return dict(trend=trend, ema_change=change, ema_span=span, loss_sd=raw_sd, best_gap=gap)


class Monitor:
    """Only use fixed, clean training bags for representation diagnostics."""

    def __init__(self, primary, rna, chunk_size):
        ix = np.linspace(0, len(primary) - 1, min(16, len(primary)), dtype=int)
        self.bags = [primary[i] for i in ix]
        self.rna = rna[ix]
        self.settings = dict(patch_chunk_size=chunk_size)
        self.history = deque(maxlen=WINDOW)
        self.losses = []
        self.ema = []
        self.best = self.reference = float("inf")
        self.best_epoch = self.reference_epoch = None

    @torch.no_grad()
    def representations(self, model, device):
        training = model.training
        try:
            encoded = miib.encode_probe_features(model.eval(), self.bags, self.rna, self.settings, device)
        finally:
            model.train(training)
        # [branches, training patients, channels]. Remove shared feature offsets.
        current = torch.stack(encoded.double().chunk(4, dim=1))
        current -= current.mean(dim=1, keepdim=True)
        var = current.square().mean(dim=(1, 2))
        if not torch.isfinite(var).all():
            raise FloatingPointError("Nonfinite training CLS")
        result = dict(cls_variance=dict(zip(CLS, var.tolist())))
        for label, lag in (("drift_1", 1), ("drift_window", WINDOW)):
            if len(self.history) >= lag:
                prior = self.history[-lag]

                def norm(x):
                    return torch.linalg.vector_norm(x, dim=(1, 2))

                drift = 2 * norm(current - prior) / (norm(current) + norm(prior)).clamp_min(1e-12)
                result[label] = dict(zip(CLS, drift.tolist()))
        self.history.append(current)
        return result

    def update(self, loss, diagnostics):
        self.losses.append(float(loss))
        epoch = len(self.losses)
        value = float(loss) if epoch == 1 else 0.7 * self.ema[-1] + 0.3 * float(loss)
        self.ema.append(value)
        if epoch >= MIN_EPOCH:
            if value < self.best:
                self.best, self.best_epoch = value, epoch
            if value < self.reference - MIN_DELTA:
                self.reference, self.reference_epoch = value, epoch
        stale = 0 if self.reference_epoch is None else epoch - self.reference_epoch
        trend = loss_trend(self.losses, self.ema, self.best) if epoch >= MIN_EPOCH else dict(trend="warmup")
        stable = (
            stale >= WINDOW
            and trend["trend"] == "stable"
            and min(diagnostics["cls_variance"].values()) > 1e-10
            and all(
                key in diagnostics and max(diagnostics[key].values()) <= DRIFT_LIMIT
                for key in ("drift_1", "drift_window")
            )
        )
        return dict(ema=value, best_epoch=self.best_epoch, stale=stale, stable=stable, **trend, **diagnostics)
