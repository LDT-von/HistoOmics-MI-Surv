"""Complete the missing large-bag cell of the paired BLCA training-by-coverage experiment."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from scripts.interaction_features import CACHE_HASH, COHORTS, SEEDS, checksum, inputs, now
from scripts.local_dss_cache import BatchedMIIB
from scripts.miib_subbags import LIMIT, patient_rows
from scripts.paired_region_views import load_inputs, read, read_pairs
from scripts.patch_mass_features import SOURCE_FILES, allocate, fill_views, verify_real_example
from scripts.train_guided_blca import matches_text

SOURCES = ("coverage_features.py", *SOURCE_FILES)
BROAD = ("neutral", "whole")


def arguments(p):
    inputs(p)
    p.add_argument("--experiment", type=Path, required=True, help="Completed region-view training")
    p.add_argument("--bags", type=Path, required=True, help="Reference subbag archive")
    p.add_argument("--mass", type=Path, required=True, help="Frozen original large-bag representations")


def references(args):
    data, sites, orders, saved, count = load_inputs(args)
    old = json.loads((args.mass / "manifest.json").read_text())
    bag_info = json.loads((args.bags / "manifest.json").read_text())
    stats_file = args.bags / "stats.pt"
    if (
        old["cache"] != CACHE_HASH
        or old["bags"] != checksum(args.bags / "manifest.json")
        or old["bags"] != saved["regions"]["key"]["prior"]
        or len(old["files"]) != 20
        or bag_info["manifest"] != data["source_hashes"]["manifest"]
        or checksum(stats_file) != bag_info["stats"]
        or not all(matches_text(Path(__file__).with_name(k), old["source"][k]) for k in SOURCE_FILES)
    ):
        raise ValueError("Reference experiments use different data or feature code")
    stats = read(stats_file)
    if not torch.equal(stats["count"], count):
        raise ValueError("Changed patch budget")
    return data, sites, orders, saved, count, old, stats


def load_models(args, data, orders, saved, count, old, device):
    models = {}
    for group in COHORTS:
        for fold, order in enumerate(orders[group]):
            for seed, (c, q) in read_pairs(args, group, fold, order, saved, data, count).items():
                tag = f"{group}_{fold}_{seed}"
                if saved["files"][tag]["baseline"] != old["files"][tag]["baseline"]:
                    raise ValueError("Unmatched primary and large-bag baseline")
                model = BatchedMIIB(**q["model_kwargs"])
                model.load_state_dict(q["model_state"], strict=True)
                model.project = torch.nn.Identity()
                item = dict(
                    src=args.experiment / (tag + ".pt"),
                    train_size=c["train_size"],
                    heldout_checks=0,
                    max_whole_error=torch.zeros((), device=device),
                    views={},
                    model=model.eval().requires_grad_(False).to(device),
                    rna=c["rna"].to(device),
                    position=torch.argsort(q["indices"]).tolist(),
                )
                allocate(item, device)
                models[tag] = item
    return models


def check_patient(patches, ix, stats, regions):
    """Check the union, identity of the second training bag and both held-out views."""
    k = len(patches)
    if k != int(stats["count"][ix]):
        raise ValueError("Unexpected patient length")
    rows = patches.transpose(0, 1).flatten(0, 1)
    std, mean = torch.std_mean(rows, dim=0, unbiased=False)
    torch.testing.assert_close(mean, stats["mean"][ix], rtol=0, atol=0)
    torch.testing.assert_close(std, stats["std"][ix], rtol=0, atol=0)
    h = k // 2
    if not torch.equal(regions["second"][ix], patches[h]):
        raise ValueError("Changed alternate training region")
    if k >= 4 and not torch.equal(regions["holdout"][ix], patches[[1, h + 1]]):
        raise ValueError("Changed extra validation regions")


def check_views(views, primary, counts):
    """Require exact replay of the primary input and equality on true singleton bags."""
    torch.testing.assert_close(views["first"], primary, atol=0, rtol=0)
    for key in BROAD:
        v = views[key]
        if v.shape != primary.shape or not torch.isfinite(v).all():
            raise ValueError("Invalid coverage features")
        torch.testing.assert_close(v.chunk(4, 1)[2], primary.chunk(4, 1)[2], atol=0, rtol=0)
        torch.testing.assert_close(v[counts == 1], primary[counts == 1], atol=0, rtol=0)


@torch.no_grad()
def run(args):
    data, _, orders, saved, count, old, stats = references(args)
    if checksum(args.manifest) != data["source_hashes"]["manifest"]:
        raise ValueError("Unexpected patient manifest")
    args.out.mkdir(parents=True, exist_ok=False)
    meta = dict(
        start=now(),
        cache=CACHE_HASH,
        training=checksum(args.experiment / "training.json"),
        previous=checksum(args.mass / "manifest.json"),
        source={k: checksum(Path(__file__).with_name(k)) for k in SOURCES},
        files={},
    )
    device = torch.device("cuda:0")
    models = load_models(args, data, orders, saved, count, old, device)
    regions = read(args.experiment / "regions.pt")
    seen = set()
    print("Loaded", len(models), "encoders", now(), flush=True)
    for j, (ix, patches) in enumerate(patient_rows(args.manifest, data)):
        if ix in seen:
            raise ValueError("Duplicate patient")
        seen.add(ix)
        check_patient(patches, ix, stats, regions)
        bags = patches.to(device)
        for item in models.values():
            i = item["position"][ix]
            if "check" not in item and len(bags) == LIMIT:
                item["check"] = verify_real_example(
                    item["model"], bags[:1], item["rna"][i : i + 1], len(bags)
                )
            with torch.autocast("cuda", dtype=torch.bfloat16):
                fill_views(item, i, bags)
                if i >= item["train_size"]:
                    # Independent whole-bag forward with the unmodified model for every held-out patient.
                    whole = bags.transpose(0, 1).flatten(0, 1).unsqueeze(0)
                    ref = item["model"].four_cls([whole], item["rna"][i : i + 1]).float()[0]
                    error = (ref - item["features"]["whole"][i]).abs().max()
                    item["max_whole_error"] = torch.maximum(item["max_whole_error"], error)
                    item["heldout_checks"] += 1
        if j == 0 or (j + 1) % 50 == 0:
            torch.cuda.synchronize()
            print(j + 1, "patients", now(), flush=True)
    if len(models) != len(COHORTS) * len(SEEDS) * 5 or seen != set(range(len(count))):
        raise ValueError("Incomplete coverage")
    for tag, item in models.items():
        q = read(item["src"])
        rec = saved["files"][tag]
        if checksum(item["src"]) != rec["result"]:
            raise ValueError("Training checkpoint changed")
        views = {k: v.cpu() for k, v in item["features"].items()}
        if (
            item["heldout_checks"] != len(count) - q["train_size"]
            or not float(item["max_whole_error"]) <= 1e-5
        ):
            raise ValueError("Unmodified model and whole-bag reconstruction disagree")
        check_views(views, q["four"], count[q["indices"]])
        dest = args.out / (tag + ".pt")
        with dest.open("xb") as f:
            torch.save({k: views[k] for k in BROAD}, f)
        meta["files"][tag] = dict(
            baseline=rec["baseline"],
            candidate=rec["result"],
            heldout_checks=item["heldout_checks"],
            max_whole_error=float(item["max_whole_error"]),
            derived=checksum(dest),
            fp32_check=item["check"],
        )
    meta.update(end=now(), peak_MiB=torch.cuda.max_memory_allocated() / 2**20)
    with (args.out / "manifest.json").open("x", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    arguments(p)
    p.add_argument("--manifest", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    run(args)
