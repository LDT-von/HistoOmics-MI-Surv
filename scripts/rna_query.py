"""Let RNA reorder the pathology patches of Synergy without changing the head's modality budget."""

import math

import torch
from torch.nn import functional as F

from comparison_miib import ExplicitMultiheadAttention
from scripts.local_dss_cache import BatchedMIIB


class RNAQueryAttention(ExplicitMultiheadAttention):
    def __init__(self, width, heads, rna_tokens):
        super().__init__(width, heads)
        if rna_tokens <= 0:
            raise ValueError("Expected RNA tokens")
        self.rna_tokens = rna_tokens
        self.conditioned = True

    def routing(self, tokens):
        """Return original and conditioned weights, with the same CLS and RNA masses."""
        if tokens.ndim != 3 or tokens.shape[1] < self.rna_tokens + 2 or tokens.size(-1) != self.width:
            raise ValueError("Expected CLS, real patch tokens, and RNA")
        with torch.autocast(tokens.device.type, enabled=False):
            n, length, _ = tokens.shape
            k = self.rna_tokens
            qkv = F.linear(tokens.float(), self.in_proj_weight, self.in_proj_bias)
            q, key, v = [
                x.view(n, length, self.heads, self.head_dim).transpose(1, 2) for x in qkv.chunk(3, -1)
            ]
            scale = math.sqrt(1.0 / self.head_dim)
            old = ((q[:, :, :1] @ key.transpose(-2, -1)) * scale).softmax(-1)
            bias = self.in_proj_bias[: self.width].view(1, self.heads, 1, self.head_dim)
            label = (q[:, :, -k:] - bias).sum(2, keepdim=True) / math.sqrt(k)
            conditional = (q[:, :, :1] - bias + label) / math.sqrt(2.0) + bias
            path = ((conditional @ key[:, :, 1:-k].transpose(-2, -1)) * scale).softmax(-1)
            path = path * old[:, :, :, 1:-k].sum(-1, keepdim=True)
            weights = torch.cat((old[:, :, :, :1], path, old[:, :, :, -k:]), dim=-1)
            return old, weights, v

    def forward(self, tokens):
        if not self.conditioned:
            return super().forward(tokens)
        with torch.autocast(tokens.device.type, enabled=False):
            _, weights, v = self.routing(tokens)
            pooled = (weights @ v).transpose(1, 2).reshape(len(tokens), 1, self.width)
            return self.out_proj(pooled)


class RNAQueryMIIB(BatchedMIIB):
    """Same parameter names, order, values and RNG state as the existing equal-bag encoder."""

    def __init__(self, width, rna_dim, heads):
        super().__init__(width, rna_dim, heads)
        with torch.random.fork_rng(devices=[]):
            a = RNAQueryAttention(width, heads, self.rna_tokens)
        a.load_state_dict(self.synergy.attention.state_dict())
        self.synergy.attention = a
