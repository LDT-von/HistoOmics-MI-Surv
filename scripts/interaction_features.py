"""Compute fold-only product marginals of pre-projection MIIB embeddings.

No outcome is used for pair construction or feature decomposition. Per-patient
vectors are private intermediate files. Do not distribute the output directory.
"""

import argparse
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from comparison_miib import FullQueryMIIB
from scripts.crossfit_modal import permutations
from scripts.factorized_miib import prepare_pool, pool_pairs, product_margins, rna_weights
from scripts.local_dss_cache import indices
from scripts.multiseed_survival import check_cache
from scripts.paired_guided_blca import SEEDS
from scripts.site_geometry_queue import patient_sites, verify_splits
from scripts.site_survival import CACHE_HASH
from scripts.train_guided_blca import REFERENCE, check_inputs, checksum, now

REPEATS = 20
COHORTS = ("original", "disjoint")
BRANCHES = {"fusion": 0, "synergy": 3}
RANDOM_BASE = 20261213
GUIDANCE = REFERENCE.parent.parent / "blca_guidance_20261213"


def source_path(controls, site_root, group, seed, fold):
    base = controls if group == "original" else site_root / "runs"
    return base / f"geometry20_s{seed}" / f"fold_{fold}.pt"


def background(data, splits, site_root):
    ref = json.loads(REFERENCE.read_text())
    check_inputs(splits, ref["sha256"])
    groups = verify_splits(data, site_root / "splits")
    original = indices(data, splits)
    _, sites = patient_sites(data)
    return dict(original=original, disjoint=groups), sites


def training_permutations(sites, fold):
    return np.stack(permutations(sites, np.random.default_rng(RANDOM_BASE + fold), REPEATS)[1:])


def rms(t):
    return float(t.square().mean().sqrt().item())


@torch.no_grad()
def paired_features(pool, path, rna, n, shuffles, stored):
    state = prepare_pool(pool, path, rna)
    ix = torch.arange(len(path), device=path.device)
    # Deterministic checks on matched rows and on crossed query pairs.
    a = torch.linspace(0, len(ix) - 1, steps=min(16, len(ix)), device=path.device).long()
    i = torch.cat((a, a))
    j = torch.cat((a, (a + n // 3 + 1) % n))
    explicit = pool(torch.cat((path[i], rna[j]), dim=1)).float()
    fast = pool_pairs(pool, state, i, j)
    torch.testing.assert_close(fast, explicit, atol=1e-4, rtol=3e-5)
    split_match = fast[: len(a)] - explicit[: len(a)]
    split_cross = fast[len(a) :] - explicit[len(a) :]
    fraction = rna_weights(state, ix, ix)
    diagnostics = dict(
        matched_fp32_max_abs=float(split_match.abs().max()),
        crossed_fp32_max_abs=float(split_cross.abs().max()),
        mean_rna_mass=float(fraction[n:].mean()),
        max_rna_mass=float(fraction[n:].max()),
        mean_by_head=fraction[n:].mean(0).cpu().tolist(),
    )
    result = {}
    for bf16, name in [(False, "fp32"), (True, "mixed")]:
        diagonal = pool_pairs(pool, state, ix, ix, bf16=bf16)
        error = diagonal - stored
        diagnostics[name + "_vs_cache_rms"] = rms(error)
        if not torch.isfinite(error).all() or (bf16 and rms(error) > 0.015):
            raise ValueError("Inconsistent cached and recomputed CLS features")
        margins = product_margins(pool, state, n, bf16=bf16)
        additive = margins.additive(ix, ix)
        residual = diagonal.double() - additive
        if not torch.isfinite(residual).all():
            raise ValueError("Nonfinite decomposition")
        if not bf16:
            # For each negative control replace only the RNA side of the training interaction.
            p = torch.as_tensor(shuffles, device=ix.device)
            if p.shape != (REPEATS, n) or not torch.equal(p.sort(dim=1).values, ix[:n].expand_as(p)):
                raise ValueError("Expected training-only permutations")
            shuffled = []
            for b in p.split(4):
                ii = ix[:n].repeat(len(b))
                jj = b.flatten()
                raw = pool_pairs(pool, state, ii, jj)
                mix = raw.double() - margins.additive(ii, jj)
                shuffled.append(mix.float().cpu().view(len(b), n, -1))
            result["shuffled"] = torch.cat(shuffled)
        result[name + "_full"] = diagonal.cpu()
        result[name + "_interaction"] = residual.float().cpu()
        diagnostics[name + "_interaction_rms"] = rms(residual[n:])
        diagnostics[name + "_full_centered_rms"] = rms(diagonal[n:] - diagonal[:n].mean(0))
    return result, diagnostics


@torch.no_grad()
def extract(cache, raw, training_sites, fold, device):
    model = FullQueryMIIB(**cache["model_kwargs"])
    model.load_state_dict(cache["model_state"], strict=True)
    model = model.to(device).eval().requires_grad_(False)
    path = raw["patches"][cache["indices"]].to(device) + model.path_type
    rna = model.rna_input(cache["rna"].to(device))
    n = cache["train_size"]
    if len(training_sites) != n or path.shape[1] != 256:
        raise ValueError("Unexpected development data dimensions")
    p = training_permutations(training_sites, fold)
    if not np.all(training_sites[p] == training_sites[None, :]):
        raise ValueError("Control crossed a training site boundary")
    vectors, diagnostics = {}, {}
    for branch, index in BRANCHES.items():
        saved = cache["four"].chunk(4, dim=1)[index].to(device)
        vectors[branch], diagnostics[branch] = paired_features(
            getattr(model, branch),
            path,
            rna,
            n,
            p,
            saved,
        )
    diagnostics["shuffled_count"] = int((p[0] != np.arange(n)).sum())
    diagnostics["training_background_size"] = n
    return vectors, diagnostics


def check_source(c, seed, order, data):
    check_cache(c, seed, 1.0, order, data)
    if (
        c["ssl_epochs"] != 20
        or c["ssl"]["epochs"] != 20
        or c["ssl"]["geometry_weight"] != 1.0
        or "prognosis_guidance" in c["ssl"]
        or len(c["history"]) != 15
    ):
        raise ValueError("Expected a geometry-only 20+15 encoder")


def run(args):
    path = args.archive / "sampled_cohort.pt"
    if checksum(path) != CACHE_HASH:
        raise ValueError("Input archive identity mismatch")
    raw = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    orders, sites = background(raw, args.splits, args.site_root)
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    meta = dict(
        start=now(),
        cache_sha256=CACHE_HASH,
        seeds=SEEDS,
        shuffle_seed_base=RANDOM_BASE,
        shuffles=REPEATS,
        device=torch.cuda.get_device_name(0),
        files={},
    )
    for group in COHORTS:
        for fold, order in enumerate(orders[group]):
            for seed in SEEDS:
                start = time.perf_counter()
                src = source_path(args.controls, args.site_root, group, seed, fold)
                digest = checksum(src)
                c = torch.load(src, map_location="cpu", weights_only=True, mmap=True)
                check_source(c, seed, order, raw)
                tensors, diag = extract(c, raw, sites[order[0].numpy()], fold, torch.device("cuda:0"))
                if digest != checksum(src):
                    raise ValueError("Encoder changed during analysis")
                key = f"{group}_{fold}_{seed}"
                dest = out / (key + ".pt")
                torch.save(tensors, dest)
                meta["files"][key] = dict(
                    encoder_sha256=digest, derived_sha256=checksum(dest), diagnostics=diag
                )
                print(key, round(time.perf_counter() - start, 1), flush=True)
                del c, tensors
    meta["end"] = now()
    meta["peak_allocated_MiB"] = torch.cuda.max_memory_allocated() / 2**20
    with (out / "manifest.json").open("x", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, allow_nan=False)
        f.write("\n")


def inputs(p):
    p.add_argument("--archive", type=Path, default=Path("../dss_crossfold_20261206"))
    p.add_argument("--splits", type=Path, default=Path("E:/SlotSPE/dataset_csv/splits/5fold/blca"))
    p.add_argument("--controls", type=Path, default=Path("outputs"))
    p.add_argument("--site-root", type=Path, default=Path("outputs/geometry_tss_20261213"))
    p.add_argument("--out", type=Path, required=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    inputs(parser)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    run(args)
