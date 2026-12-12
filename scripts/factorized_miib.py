"""Exact single-CLS attention factorization for inference on arbitrary WSI/RNA pairs.

The CLS query is constant per head, and pre-attention LayerNorm acts on each
token independently. Cache one normalized weighted value and log partition
per modality and head. Count the CLS key exactly once, in the WSI group.
"""

from dataclasses import dataclass
import math

import torch
from torch.nn import functional as F


@dataclass
class TokenSummary:
    maximum: torch.Tensor
    log_remainder: torch.Tensor
    value: torch.Tensor


@torch.no_grad()
def prepare_pool(pool, path, rna):
    """Inputs are WSI tokens with type embedding and packed RNA tokens, no padding rows."""
    a = pool.attention
    if (
        path.ndim != 3
        or rna.ndim != 3
        or path.shape[0] != rna.shape[0]
        or min(len(path), path.shape[1], rna.shape[1]) < 1
        or path.shape[-1] != a.width
        or rna.shape[-1] != a.width
        or a.query_length != 1
        or path.device != rna.device
        or path.device != pool.cls.device
    ):
        raise ValueError("Expected paired unpadded tokens with matching patients and widths")
    with torch.autocast(path.device.type, enabled=False):
        qkv = F.linear(pool.before_attention(pool.cls).float(), a.in_proj_weight, a.in_proj_bias)
        q = qkv[..., : a.width].reshape(1, a.heads, 1, a.head_dim)

        def reduce(block, include_cls):
            row = []
            for x in block.split(16):
                if include_cls:
                    x = torch.cat((pool.cls.expand(len(x), -1, -1), x), dim=1)
                y = pool.before_attention(x).float()
                kv = F.linear(y, a.in_proj_weight[a.width :], a.in_proj_bias[a.width :])
                k, v = [
                    t.reshape(len(x), len(x[0]), a.heads, a.head_dim).transpose(1, 2)
                    for t in kv.chunk(2, -1)
                ]
                scores = (q @ k.transpose(-2, -1)) * math.sqrt(1.0 / a.head_dim)
                peak = scores.amax(dim=-1, keepdim=True)
                numer = (scores - peak).exp()
                denom = numer.sum(-1, keepdim=True)
                value = ((numer / denom) @ v).squeeze(-2)
                row.append((peak.flatten(1), denom.log().flatten(1), value))
            return TokenSummary(*(torch.cat(part) for part in zip(*row)))

        return reduce(path, True), reduce(rna, False)


def rna_weights(state, i, j):
    """RNA fraction of the joint softmax per patient pair and attention head."""
    path, rna = state
    delta = (rna.maximum[j] - path.maximum[i]) + (rna.log_remainder[j] - path.log_remainder[i])
    return torch.sigmoid(delta)


@torch.no_grad()
def pool_pairs(pool, state, i, j, *, bf16=False):
    """Match FullQueryPool on path[i], RNA[j], including out projection and token MLP."""
    if i.ndim != 1 or j.shape != i.shape or not len(i) or i.dtype != torch.long or j.dtype != torch.long:
        raise ValueError("Expected aligned nonempty 1-D index vectors")
    device = pool.cls.device.type
    with torch.autocast(device, enabled=False):
        path, rna = state
        a = rna_weights(state, i, j).unsqueeze(-1)
        joined = (1.0 - a) * path.value[i] + a * rna.value[j]
        z = pool.cls[:, 0] + pool.attention.out_proj(joined.flatten(1))
    with torch.autocast(device, dtype=torch.bfloat16, enabled=bf16):
        activation = pool.fc(pool.before_mlp(z))
        return pool.output_norm(
            z + pool.projection(activation * torch.sigmoid(1.702 * activation))
        ).float()


@dataclass
class Margins:
    row: torch.Tensor
    column: torch.Tensor
    grand: torch.Tensor

    def additive(self, i, j):
        return self.row[i] + self.column[j] - self.grand


@torch.no_grad()
def product_margins(pool, state, n, *, bf16=False, rows=8):
    """All training backgrounds, never using another validation patient's features.

    With n training and v held-out rows, evaluate n*(n+v) + v*n pairs.
    The largest temporary output has rows*(n+v) feature vectors.
    """
    total, width = len(state[0].value), pool.attention.width
    if not 0 < n <= total or rows < 1:
        raise ValueError("Invalid training count or row block")
    ix = torch.arange(total, device=pool.cls.device)
    row = pool.cls.new_empty((total, width), dtype=torch.float64)
    column = torch.zeros_like(row)

    def chunk(i, j):
        a = i.repeat_interleave(len(j))
        b = j.repeat(len(i))
        return pool_pairs(pool, state, a, b, bf16=bf16).view(len(i), len(j), width)

    for i in ix[:n].split(rows):
        z = chunk(i, ix)
        row[i] = z[:, :n].mean(dim=1, dtype=torch.float64)
        column += z.sum(dim=0, dtype=torch.float64)
    column /= n
    if n < total:
        for i in ix[n:].split(rows):
            row[i] = chunk(i, ix[:n]).mean(dim=1, dtype=torch.float64)
    grand = row[:n].mean(0)
    torch.testing.assert_close(grand, column[:n].mean(0), atol=1e-10, rtol=1e-10)
    return Margins(row, column, grand)
