"""Check what the local encoder retains compared with its exact seed initialization."""

import argparse
import os
from pathlib import Path
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import torch
from threadpoolctl import threadpool_limits
from scripts.compare_survival_readouts import geometry, metrics
from cancer_parity import dct_bin_edges, discretize_labels
from scripts.local_dss_cache import BatchedMIIB
from survival_readout import feature_blocks, fit_readout, FOUR, DIRECT, COMBINED, RIDGE


@torch.no_grad()
def rna_mass(model, patches, rna, pool):
    """Exact fraction of CLS softmax weight on the RNA keys, averaged over heads."""
    tokens = torch.cat(
        (pool.cls.expand(len(rna), -1, -1), patches + model.path_type, model.rna_input(rna)), dim=1
    )
    x = pool.before_attention(tokens)
    attn = pool.attention
    qkv = torch.nn.functional.linear(x.float(), attn.in_proj_weight, attn.in_proj_bias)
    q, k, _ = [
        z.reshape(len(x), len(x[0]), attn.heads, attn.head_dim).transpose(1, 2)
        for z in qkv.chunk(3, dim=-1)
    ]
    scores = (q[:, :, :1] @ k.transpose(-2, -1)) * attn.head_dim**-0.5
    return scores.softmax(-1)[..., -model.rna_tokens :].sum(-1).mean((1, 2)).cpu()


@torch.no_grad()
def check(cache, x):
    device = torch.device("cuda:0")
    n = cache["train_size"]
    t, e = cache["time"].numpy(), cache["event"].numpy()
    y = discretize_labels(t, dct_bin_edges(t[:n], e[:n]))
    rna = cache["rna"]
    torch.manual_seed(cache["seed"])
    model = BatchedMIIB(**cache["model_kwargs"]).to(device).eval().requires_grad_(False)
    out = {}
    for name in ("initialized", "pretrained"):
        if name == "pretrained":
            model.load_state_dict(cache["model_state"])
        mass = {"fusion": [], "synergy": []}
        feats = []
        for ix in torch.arange(len(t)).split(8):
            p, r = x[cache["indices"][ix]].to(device), rna[ix].to(device)
            if name == "initialized":
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    for patch, expr in zip(p.split(1), r.split(1)):
                        feats.append(model.four_cls([patch], expr).float().cpu())
            tr = ix < n
            if tr.any():
                for key in mass:
                    mass[key].append(rna_mass(model, p[tr], r[tr], getattr(model, key)))
        four = torch.cat(feats) if feats else cache["four"]
        blocks = feature_blocks(*(v.numpy() for v in (four, rna, cache["mean"], cache["std"])))
        train, val = [{k: a[s] for k, a in blocks.items()} for s in (slice(n), slice(n, None))]
        sensitivity = {}
        arms = {"four": FOUR}
        if name == "pretrained":
            arms.update(direct=DIRECT, combined=COMBINED)
        for arm, weights in arms.items():
            sensitivity[arm] = {}
            for ridge in (0.0003, 0.003, RIDGE, 0.3):
                readout = fit_readout(train, t[:n], e[:n], y[:n], weights, ridge=ridge)
                sensitivity[arm][str(ridge)] = metrics(readout.predict(val), t[n:], e[n:], y[n:])[0]["c"]
        readout = fit_readout(train, t[:n], e[:n], y[:n], FOUR)
        out[name] = dict(
            geometry=geometry(train),
            sensitivity=sensitivity,
            rna_attention={k: float(torch.cat(v).mean()) for k, v in mass.items()},
            cox_four=metrics(readout.predict(val), t[n:], e[n:], y[n:])[0],
        )
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--archive", type=Path, default=Path("../dss_crossfold_20261206"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    x = torch.load(args.archive / "sampled_cohort.pt", weights_only=True, map_location="cpu", mmap=True)[
        "patches"
    ]
    records = []
    with threadpool_limits(limits=1):
        for i in range(5):
            c = torch.load(args.cache / f"fold_{i}.pt", map_location="cpu", weights_only=True, mmap=True)
            records.append(check(c, x))
            print(i, records[-1], flush=True)
    with args.out.open("x") as f:
        json.dump(records, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
