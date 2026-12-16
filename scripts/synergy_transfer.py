"""Joint dependence control for the actual frozen survival readout.

See SYNERGY_TRANSFER.md for the population result and the finite-batch limits.
This file operates only on modality inputs and representations, never on events.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


MIN_BATCH = 4
LEAKAGE_WEIGHT = 2.0
TRANSFER_FEATURES = ('fusion_cls', 'wsi_cls', 'rna_cls', 'clean_synergy')


class _FactorPool(nn.Module):
    """Each head pools its own block of values across the valid tokens."""

    def __init__(self, width, heads):
        super().__init__()
        self.score = nn.Linear(width, heads, bias=False)
        self.value = nn.Linear(width, width, bias=False)

    def forward(self, tokens):
        weights = self.score(tokens).float().softmax(dim=1)
        values = self.value(tokens).unflatten(-1, (weights.size(-1), -1))
        pooled = (weights.unsqueeze(-1) * values.float()).sum(dim=1)
        return pooled.flatten(1).tanh()


class SynergyTransfer(nn.Module):
    """One shared product encoder for the clean and two augmented inputs."""

    def __init__(self, width, heads):
        super().__init__()
        if width < 1 or heads < 1 or width % heads:
            raise ValueError('Synergy width must be divisible by the positive head count')
        self.wsi = _FactorPool(width, heads)
        self.rna = _FactorPool(width, heads)
        self.scale = math.sqrt(width)

    def forward(self, path, rna):
        if len(path) != len(rna):
            raise ValueError('Expected one WSI bag per RNA sequence')
        # Avoid padding bags or retaining a second full set of WSI activations.
        factors = [checkpoint(self.wsi, bag, use_reentrant=False)
                   if torch.is_grad_enabled() else self.wsi(bag) for bag in path]
        product = torch.cat(factors, dim=0) * self.rna(rna)
        return self.scale * F.normalize(product, dim=-1, eps=1e-6)


def _squared_distances(gram):
    diagonal = gram.diagonal()
    return (diagonal[:, None] + diagonal[None, :] - 2 * gram).clamp_min(0)


def _lifted_kernel(rows):
    # Appending a fixed positive coordinate keeps radial information.
    lifted = F.pad(rows, (0, 1), value=math.sqrt(rows.shape[1]))
    unit = F.normalize(lifted, dim=1)
    return (-2 * _squared_distances(unit @ unit.T)).exp()


@torch.no_grad()
def source_kernels(path, rna):
    """Fixed reference kernels. path is a list of [1, n_i, width] bags.

    Accumulate the Gram of ordered, zero-padded bags in blocks. The appended
    scalar is shared at the same final coordinate for every bag size.
    """
    if rna.ndim != 2 or not path or len(path) != len(rna):
        raise ValueError('Reference WSI and RNA inputs must have the same patient count')
    width = path[0].shape[-1]
    if any(p.ndim != 3 or p.size(0) != 1 or p.size(1) < 1 or p.size(2) != width for p in path):
        raise ValueError('Expected nonempty [1, patches, width] reference bags')
    lengths = [p.size(1) for p in path]
    n = torch.tensor(lengths, device=rna.device, dtype=torch.float64)
    offset = (n * width).sqrt()
    gram = offset[:, None] * offset[None, :]
    # Convert only a chunk at a time to FP32, then sum small matrices in FP64.
    chunk = 128
    for start in range(0, max(lengths), chunk):
        end = min(max(lengths), start + chunk)
        rows = [p[0, start:end] for p in path]
        block = torch.stack([F.pad(x, (0, 0, 0, end - start - len(x))) for x in rows])
        block = block.flatten(1).float()
        gram.add_((block @ block.T).double())
    inv = gram.diagonal().rsqrt()
    distances = _squared_distances(inv[:, None] * gram * inv[None, :])
    distances = distances + (n.log()[:, None] - n.log()[None, :]).square()
    whole = (-2 * distances).exp()
    means = torch.cat([p.mean(dim=1, dtype=torch.float32) for p in path])
    return (whole + _lifted_kernel(means.double())) / 2, _lifted_kernel(rna.double())


def _off_diagonal(matrix):
    return matrix - matrix.diagonal().diag()


def unbiased_hsic(k, source):
    """Order-four U-statistic. Negative estimates are legitimate."""
    n = len(k)
    if n < MIN_BATCH or k.shape != (n, n) or source.shape != k.shape:
        raise ValueError('HSIC needs two matching square Gram matrices with at least four patients')
    k, source = _off_diagonal(k.double()), _off_diagonal(source.double())
    row_k, row_source = k.sum(1), source.sum(1)
    return ((k * source).sum() + row_k.sum() * row_source.sum() / ((n - 1) * (n - 2))
            - 2 * (row_k * row_source).sum() / (n - 2)) / (n * (n - 3))


def transfer_loss(clean, first, second, source_grams):
    """Minimize D - V + 2*(h_W + h_R) on pre-MLP outputs.

    All three readouts have the same patient order. Call outside autocast.
    This is a differentiable kernel score, not a mutual information estimate.
    """
    if clean.ndim != 2 or first.shape != clean.shape or second.shape != clean.shape:
        raise ValueError('Expected three matching [patients, width] tensors')
    n, width = clean.shape
    if n < MIN_BATCH or not width:
        raise ValueError('Synergy transfer requires at least four patients and positive width')
    outputs = torch.cat((clean, first, second)).double()
    gram = (-_squared_distances(outputs @ outputs.T) / (2 * width)).exp()
    c, a, b = gram.split(n)
    kc, kca, kcb = c.split(n, dim=1)
    _, ka, kab = a.split(n, dim=1)
    kb = b[:, 2*n:]
    kz = ka * kb
    kt = kc + kz + kc * kz
    spread = 1 - _off_diagonal(kc).sum() / (n * (n - 1))
    error = (1.5 + 0.5 * kab.diagonal() - kca.diagonal() - kcb.diagonal()).mean()
    wsi, rna = source_grams
    hx, hy = unbiased_hsic(kt, wsi), unbiased_hsic(kt, rna)
    loss = error - spread + LEAKAGE_WEIGHT * (hx + hy)
    diagnostics = dict(spread=spread.detach(), transfer_error=error.detach(),
                       hsic_wsi=hx.detach(), hsic_rna=hy.detach(), synergy_loss=loss.detach())
    return loss, diagnostics
