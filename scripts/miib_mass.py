"""Inference diagnostic for the count of pathology keys in single-query attention."""

import math

import torch
from torch.nn import functional as F


@torch.no_grad()
def mass_pair(pool, path, rna, log_factor):
    """Run both the original and the pathology-shifted softmax, projecting each token only once.

    Inputs already contain type embeddings. Last output is [B, 2, heads, 3]:
    original/shifted, then CLS/pathology/RNA masses. An absent RNA stream has mass zero.
    """
    a = pool.attention
    if (
        path.ndim != 3
        or min(path.shape[:2]) < 1
        or path.shape[2] != a.width
        or a.query_length != 1
        or not math.isfinite(log_factor)
        or (
            rna is not None
            and (rna.ndim != 3 or len(rna) != len(path) or not rna.shape[1] or rna.shape[2] != a.width)
        )
    ):
        raise ValueError("Expected one CLS query, nonempty unpadded bags and a finite scalar log factor")
    batch, count, width = path.shape
    end = count + 1
    parts = [pool.cls.expand(batch, -1, -1), path]
    if rna is not None:
        parts.append(rna)
    tokens = torch.cat(parts, dim=1)
    with torch.autocast(tokens.device.type, enabled=False):
        normalized = pool.before_attention(tokens).float()
        qkv = F.linear(normalized, a.in_proj_weight, a.in_proj_bias)
        q, k, v = (
            z.reshape(batch, -1, a.heads, a.head_dim).transpose(1, 2) for z in qkv.chunk(3, dim=-1)
        )
        logits = (q[:, :, :1] @ k.transpose(-1, -2)) * math.sqrt(1.0 / a.head_dim)
        shifted = logits.clone()
        shifted[..., 1:end] += log_factor
        masses, outputs = [], []
        for raw in (logits, shifted):
            w = raw.softmax(-1)
            masses.append(
                torch.cat(
                    (
                        w[..., :1],
                        w[..., 1:end].sum(-1, keepdim=True),
                        w[..., end:].sum(-1, keepdim=True),
                    ),
                    -1,
                ).squeeze(2)
            )
            value = (w @ v).transpose(1, 2).reshape(batch, width)
            outputs.append(tokens[:, 0] + a.out_proj(value))

    def finish(x):
        u = pool.fc(pool.before_mlp(x))
        return pool.output_norm(x + pool.projection(u * torch.sigmoid(1.702 * u))).float()

    return finish(outputs[0]), finish(outputs[1]), torch.stack(masses, dim=1)
