"""Paired local-only training, changing Synergy's query and no other architecture setting."""

import argparse
import json
import os
from pathlib import Path
import sys
import time
from unittest.mock import patch

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

import comparison_miib as miib
from cancer_parity import dct_bin_edges, discretize_labels, discrete_nll
from cancer_rna import fit_rna_scaler, transform_rna
from comparison_batching import patient_batches
from scripts.interaction_features import (
    inputs,
    background,
    check_source,
    checksum,
    source_path,
    now,
    COHORTS,
    SEEDS,
    CACHE_HASH,
)
from scripts.local_dss_cache import Bag
from scripts.rna_query import RNAQueryMIIB

VARIANT = "synergy_rna_query_fixed_mass_v1"


def train_one(data, c, order, seed, device):
    tr, va = order
    n = len(tr)
    x = data["patches"]
    if x.shape != (379, 256, 1024):
        raise ValueError("Wrong pathology patch dimensions")
    rna = transform_rna(data["rna"], fit_rna_scaler(data["rna"][tr]))
    idx = torch.cat(order)
    if not torch.equal(rna[idx], c["rna"]):
        raise ValueError("Training RNA transform differs from baseline")
    t, e = [data[k][tr].numpy() for k in ("time", "event")]
    y = torch.from_numpy(discretize_labels(t, dct_bin_edges(t, e, 4)))
    g = torch.Generator().manual_seed(3)
    batches = [patient_batches(torch.randperm(n, generator=g), 8, 2) for _ in range(20)]
    train = dict(bags=[Bag(x[i]) for i in tr], rna=rna[tr], label=y, censorship=1 - data["event"][tr])
    val = [Bag(x[i]) for i in va]
    plan = dict(
        settings=dict(patch_chunk_size=256, n_bins=4, lr=0.0005, weight_decay=0.0005),
        miib_settings=dict(miib.MIIB_SETTINGS),
        inputs=dict(path_dim=1024, rna_dim=rna.shape[1]),
    )
    torch.manual_seed(seed)
    # Reuse the original training routine in this single-process experiment.
    with patch.object(miib, "FullQueryMIIB", RNAQueryMIIB):
        saved, state, history, ssl, _, _ = miib.fit_miib(
            plan,
            train,
            val,
            rna[va],
            batches[:15],
            device,
            lambda z, b: discrete_nll(z.double(), b["label"], b["censorship"].double(), alpha=0.5),
            ssl_schedules=batches,
            geometry_weight=1.0,
        )
    if state["model_kwargs"] != c["model_kwargs"] or [r["batches"] for r in ssl["history"]] != [
        r["batches"] for r in c["ssl"]["history"]
    ]:
        raise ValueError("Model shape or update schedule changed")
    model = RNAQueryMIIB(**state["model_kwargs"]).to(device).eval().requires_grad_(False)
    model.load_state_dict(state["model_state"])
    bags = train["bags"] + val
    feats = miib.encode_probe_features(model, bags, rna[idx], plan["settings"], device)
    head = state["probe_state"]
    z = torch.nn.functional.linear(
        feats[n:].to(device), head["weight"].to(device), head["bias"].to(device)
    ).cpu()
    torch.testing.assert_close(z, saved.cpu(), atol=1e-5, rtol=0)
    # Only Synergy changes in this inference ablation. Refit the Cox head separately.
    model.synergy.attention.conditioned = False
    disabled = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for i in idx:
            path = x[i : i + 1].to(device) + model.path_type
            tokens = model.rna_input(rna[i : i + 1].to(device))
            disabled.append(model.synergy(torch.cat([path, tokens], dim=1)).float().cpu())
    return dict(
        variant=VARIANT,
        seed=seed,
        indices=idx,
        train_size=n,
        four=feats,
        unconditioned_synergy=torch.cat(disabled),
        model_state=model.cpu().state_dict(),
        model_kwargs=state["model_kwargs"],
        probe_state={k: v.cpu() for k, v in head.items()},
        ssl=ssl,
        history=history,
        logits=z,
    )


def run(args):
    archive = args.archive / "sampled_cohort.pt"
    if checksum(archive) != CACHE_HASH:
        raise ValueError("Unexpected patient data")
    data = torch.load(archive, weights_only=True, map_location="cpu", mmap=True)
    orders, _ = background(data, args.splits, args.site_root)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if (out / "training.json").exists():
        raise ValueError("Completed run already exists")
    files = [Path(__file__), Path(__file__).with_name("rna_query.py")]
    hashes = {p.name: checksum(p) for p in files}
    manifest = dict(
        start=now(),
        variant=VARIANT,
        seed_order=SEEDS,
        source_sha256=hashes,
        cache_sha256=CACHE_HASH,
        files={},
    )
    for group in COHORTS:
        for seed in SEEDS:
            for fold, order in enumerate(orders[group]):
                key = f"{group}_{fold}_{seed}"
                dest = out / (key + ".pt")
                marker = out / (key + ".json")
                src = source_path(args.controls, args.site_root, group, seed, fold)
                ck = checksum(src)
                c = torch.load(src, weights_only=True, map_location="cpu", mmap=True)
                check_source(c, seed, order, data)
                if marker.exists():
                    record = json.loads(marker.read_text())
                    if (
                        record["source"] != hashes
                        or record["baseline"] != ck
                        or record["result"] != checksum(dest)
                    ):
                        raise ValueError("Stale prior fold")
                else:
                    if dest.exists() or {p.name: checksum(p) for p in files} != hashes:
                        raise ValueError("Unverified fold or changed source")
                    start = time.monotonic()
                    model = train_one(data, c, order, seed, torch.device("cuda:0"))
                    if checksum(src) != ck:
                        raise ValueError("Baseline changed")
                    with dest.open("xb") as f:
                        torch.save(model, f)
                    del model
                    record = dict(
                        source=hashes,
                        baseline=ck,
                        result=checksum(dest),
                        seconds=round(time.monotonic() - start, 2),
                    )
                    with marker.open("x") as f:
                        json.dump(record, f, indent=2)
                    print("Completed", key, now(), record["seconds"], flush=True)
                manifest["files"][key] = record
    if checksum(archive) != CACHE_HASH:
        raise ValueError("Patient archive changed")
    manifest["end"] = now()
    with (out / "training.json").open("x") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    inputs(parser)
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    run(args)
