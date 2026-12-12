"""Check the routing intervention with fixed held-out slides and training-only RNA donors."""

import argparse
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from scripts.paired_rna_query import COHORTS, SEEDS, VARIANT, inputs, load_inputs, load_pair
from scripts.rna_query import RNAQueryMIIB


def measure(pool, path, rna, donor):
    """Return patient-by-head summaries for a matched and a switched RNA input."""
    if path.ndim != 3 or rna.shape != donor.shape or len(rna) != len(path):
        raise ValueError("Expected two RNA inputs per slide")
    k = pool.attention.rna_tokens
    cls = pool.cls.expand(len(path), -1, -1)
    if rna.shape[1] != k:
        raise ValueError("Unexpected RNA token count")

    def shares(r):
        tokens = pool.before_attention(torch.cat((cls, path, r), dim=1))
        a, b, _ = pool.attention.routing(tokens)
        torch.testing.assert_close(a[..., :1], b[..., :1], atol=0, rtol=0)
        torch.testing.assert_close(a[..., -k:], b[..., -k:], atol=0, rtol=0)
        x, y = (u[:, :, 0, 1:-k] for u in (a, b))
        m, n = x.sum(-1), y.sum(-1)
        torch.testing.assert_close(m, n, atol=1e-6, rtol=0)
        # A full softmax can allocate less than the FP32 normal range to all patches.
        # Compute internal distributions *before* scaling, and check actual output weights.
        attn = pool.attention
        q, key, _ = torch.nn.functional.linear(
            tokens.float(), attn.in_proj_weight, attn.in_proj_bias
        ).chunk(3, dim=-1)
        q, key = (v.reshape(len(path), -1, attn.heads, attn.head_dim).transpose(1, 2) for v in (q, key))
        bias = attn.in_proj_bias[: attn.width].reshape(1, attn.heads, attn.head_dim)
        base = q[:, :, 0]
        conditional = (
            base - bias + (q[:, :, -k:] - bias[:, :, None]).sum(2) / math.sqrt(k)
        ) / math.sqrt(2) + bias

        def relative(query, actual):
            logits = (query.unsqueeze(2) @ key[:, :, 1:-k].transpose(-1, -2)) * math.sqrt(
                1 / attn.head_dim
            )
            norm = logits.squeeze(2).softmax(-1)
            torch.testing.assert_close(norm * m[..., None], actual, atol=2e-6, rtol=1e-5)
            return norm

        return relative(base, x), relative(conditional, y), m, (m - n).abs()

    a, b, mass, err = shares(rna)
    other_a, other_b, other_mass, other_err = shares(donor)
    old_shift = (a - other_a).abs().sum(-1) * 0.5
    new_shift = (b - other_b).abs().sum(-1) * 0.5
    if old_shift.max() > 1e-5:
        raise ValueError("Unconditioned within-head pathology shares depend on RNA")
    return {
        "pathology_mass": mass,
        "negligible_mass": (mass < 1e-6).float(),
        "subnormal_or_zero_mass": (mass < torch.finfo(mass.dtype).tiny).float(),
        "mass_error": torch.maximum(err, other_err),
        "off_tv": old_shift,
        "on_tv": new_shift,
        "on_tv_common_mass": new_shift * torch.minimum(mass, other_mass),
        "off_top_changed": (a.argmax(-1) != other_a.argmax(-1)).float(),
        "on_top_changed": (b.argmax(-1) != other_b.argmax(-1)).float(),
        "off_effective_patches": 1.0 / a.square().sum(-1),
        "on_effective_patches": 1.0 / b.square().sum(-1),
    }


@torch.no_grad()
def inspect_fold(data, c, q, device):
    model = RNAQueryMIIB(**q["model_kwargs"])
    model.load_state_dict(q["model_state"], strict=True)
    model = model.to(device).eval().requires_grad_(False)
    n = c["train_size"]
    # Fixed training positions, selected without accessing outcomes or other validation rows.
    parts = []
    for ix in torch.arange(len(c["indices"]) - n).split(8):
        x = data["patches"][c["indices"][n + ix]].to(device) + model.path_type
        r = model.rna_input(c["rna"][n + ix].to(device))
        d = model.rna_input(c["rna"][ix % n].to(device))
        parts.append(measure(model.synergy, x, r, d))
    values = {k: torch.cat([p[k] for p in parts]).double() for k in parts[0]}
    return dict(
        val_size=len(values["on_tv"]),
        heads=model.synergy.attention.heads,
        mean={k: float(v.mean()) for k, v in values.items()},
        max_off_tv=float(values["off_tv"].max()),
        max_mass_error=float(values["mass_error"].max()),
    )


def run(args):
    data, orders, sites, meta = load_inputs(args)
    results = dict(variant=VARIANT, n_patients=len(sites), seeds=SEEDS)
    for group in COHORTS:
        rows = []
        for fold, order in enumerate(orders[group]):
            for seed in SEEDS:
                c, q = load_pair(args, group, fold, seed, meta, data, order)
                stats = inspect_fold(data, c, q, torch.device("cuda:0"))
                rows.append(dict(fold=fold, seed=seed, **stats))
            print(group, fold, "routing checked", flush=True)
        results[group] = dict(
            mean={k: float(np.mean([r["mean"][k] for r in rows])) for k in rows[0]["mean"]},
            max_off_tv=max(r["max_off_tv"] for r in rows),
            max_mass_error=max(r["max_mass_error"] for r in rows),
            folds=rows,
        )
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    inputs(p)
    p.add_argument("--experiment", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        p.error("Use a new output path")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    output = run(args)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(output, f, indent=2, allow_nan=False)
        f.write("\n")
