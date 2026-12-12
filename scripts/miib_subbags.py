"""Re-encode one fixed set of real UNI rows as a whole and as disjoint bags. Private outputs."""

import argparse
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from cancer_parity import select_patch_rows
from scripts.interaction_features import (
    CACHE_HASH,
    COHORTS,
    SEEDS,
    background,
    check_source,
    checksum,
    inputs,
    now,
    source_path,
)
from scripts.local_dss_cache import BatchedMIIB

LENGTH = 256
LIMIT = 16
VIEWS = ("first", "second", "even", "odd", "average", "whole")


def bag_indices(total):
    k = min(total // LENGTH, LIMIT)
    if k < 1:
        raise ValueError("Patient cannot supply one real bag")
    ids = np.arange(k * LENGTH, dtype=np.int64) * total // (k * LENGTH)
    ids = ids.reshape(LENGTH, k).T.copy()
    if not np.array_equal(ids[0], select_patch_rows(total, LENGTH, "eval")[0]):
        raise ValueError("Different first bag")
    return ids


def patient_rows(manifest, data):
    if checksum(manifest) != data["source_hashes"]["manifest"]:
        raise ValueError("Wrong development manifest")
    with manifest.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != len(data["patients"]) or {r["patient_id"] for r in rows} != set(data["patients"]):
        raise ValueError("Changed development cohort")
    for r in rows:
        ix = data["patients"][r["patient_id"]]
        names = r["wsi_pt"]
        files = json.loads(names) if names.startswith("[") else [names]
        parts = [
            torch.load(manifest.parent / f, map_location="cpu", weights_only=True, mmap=True)
            for f in files
        ]
        x = torch.cat(parts) if len(parts) > 1 else parts[0]
        selected = x[bag_indices(len(x))].float()
        if selected.shape[1:] != (LENGTH, 1024) or not torch.isfinite(selected).all():
            raise ValueError("Invalid patch rows")
        torch.testing.assert_close(selected[0], data["patches"][ix], atol=0, rtol=0)
        yield ix, selected


@torch.no_grad()
def encode_bags(model, patches, rna):
    """All views use the same patient. Exclude singleton patients in subsequent stability analyses."""
    k = len(patches)
    if patches.ndim != 3 or not 1 <= k <= LIMIT or rna.ndim != 2 or len(rna) != 1:
        raise ValueError("Expected one patient's WSI and one RNA profile")
    part = model.four_cls(list(patches.split(1)), rna.expand(k, -1)).float()
    whole = model.four_cls([patches.transpose(0, 1).flatten(0, 1)[None]], rna).float()[0]
    return dict(
        first=part[0],
        second=part[min(1, k - 1)],
        even=part[::2].mean(0),
        odd=part[1::2].mean(0) if k > 1 else part[0],
        average=part.mean(0),
        whole=whole,
    )


def load_models(args, data, orders, device):
    runs = {}
    for group in COHORTS:
        for fold, order in enumerate(orders[group]):
            for seed in SEEDS:
                tag = f"{group}_{fold}_{seed}"
                src = source_path(args.controls, args.site_root, group, seed, fold)
                c = torch.load(src, map_location="cpu", weights_only=True, mmap=True)
                check_source(c, seed, order, data)
                model = BatchedMIIB(**c["model_kwargs"])
                model.load_state_dict(c["model_state"], strict=True)
                # Projection is used only for the self-supervised training loss.
                model.project = torch.nn.Identity()
                runs[tag] = dict(
                    model=model.to(device).eval().requires_grad_(False),
                    position=torch.argsort(c["indices"]).tolist(),
                    rna=c["rna"].to(device),
                    baseline=checksum(src),
                    src=src,
                    views={v: torch.empty_like(c["four"], device=device) for v in VIEWS},
                )
    return runs


@torch.no_grad()
def run(args):
    path = args.archive / "sampled_cohort.pt"
    if checksum(path) != CACHE_HASH:
        raise ValueError("Unknown patient archive")
    data = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    orders, _ = background(data, args.splits, args.site_root)
    device = torch.device("cuda:0")
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    meta = dict(
        start=now(),
        cache=CACHE_HASH,
        source=checksum(Path(__file__)),
        manifest=checksum(args.manifest),
        length=LENGTH,
        limit=LIMIT,
        files={},
    )
    models = load_models(args, data, orders, device)
    print("Models loaded", now(), flush=True)
    n = len(data["patients"])
    count = torch.zeros(n, dtype=torch.long)
    means, stds = (torch.empty(n, 1024) for _ in range(2))
    for j, (ix, x) in enumerate(patient_rows(args.manifest, data)):
        count[ix] = len(x)
        stds[ix], means[ix] = torch.std_mean(x.transpose(0, 1).flatten(0, 1), dim=0, unbiased=False)
        bags = x.to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for item in models.values():
                i = item["position"][ix]
                z = encode_bags(item["model"], bags, item["rna"][i : i + 1])
                for name in VIEWS:
                    item["views"][name][i].copy_(z[name])
        if (j + 1) % 25 == 0 or j == 0:
            torch.cuda.synchronize()
            print(j + 1, "patients", now(), torch.cuda.max_memory_allocated() / 2**20, flush=True)
    if not torch.all(count > 0):
        raise ValueError("Incomplete coverage")
    meta["bag_histogram"] = {int(i): int((count == i).sum()) for i in count.unique()}
    stats = out / "stats.pt"
    torch.save(dict(mean=means, std=stds, count=count), stats)
    meta["stats"] = checksum(stats)
    for tag, item in models.items():
        if checksum(item["src"]) != item["baseline"]:
            raise ValueError("Changed checkpoint")
        c = torch.load(item["src"], weights_only=True, map_location="cpu", mmap=True)
        views = {key: arr.cpu() for key, arr in item["views"].items()}
        if not all(torch.isfinite(v).all() for v in views.values()):
            raise ValueError("Invalid CLS")
        # Reuse the cached RNA-only embedding exactly, including BF16 rounding.
        gene = c["four"].chunk(4, 1)[2]
        for v in views.values():
            torch.testing.assert_close(v.chunk(4, 1)[2], gene, atol=0.05, rtol=0.01)
            v.chunk(4, 1)[2].copy_(gene)
        diff = views["first"] - c["four"]
        rms = float(diff.square().mean().sqrt())
        if rms > 0.005:
            raise ValueError("First bag does not reproduce cached CLS")
        dest = out / (tag + ".pt")
        torch.save(views, dest)
        meta["files"][tag] = dict(
            baseline=item["baseline"],
            features=checksum(dest),
            replay_rms=rms,
            replay_max=float(diff.abs().max()),
        )
    meta.update(end=now(), peak_MiB=torch.cuda.max_memory_allocated() / 2**20)
    with (out / "manifest.json").open("x", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    inputs(p)
    p.add_argument("--manifest", required=True, type=Path)
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    run(args)
