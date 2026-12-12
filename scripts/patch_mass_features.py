"""Generate private views of the same patient at two coverage and two attention-count levels."""

import argparse
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from scripts.interaction_features import CACHE_HASH, background, checksum, inputs, now
from scripts.miib_mass import mass_pair
from scripts.miib_subbags import LENGTH, LIMIT, load_models, patient_rows
from scripts.train_guided_blca import matches_text

ARMS = ("first", "repeat", "neutral", "whole")
BRANCHES = (("fusion", 0, True), ("wsi_cls", 1, False), ("synergy", 3, True))
SOURCE_FILES = ("patch_mass_features.py", "miib_mass.py", "miib_subbags.py")


@torch.no_grad()
def verify_real_example(model, path, rna, k):
    """Explicit repetition is a check only. Use FP32 in both implementations for this comparison."""
    single = path + model.path_type
    tokens = model.rna_input(rna)
    errors = {}
    for branch, _, with_rna in BRANCHES:
        pool = model.synergy if branch == "synergy" else model.fusion
        r = tokens if with_rna else None
        base, repeat, _ = mass_pair(pool, single, r, math.log(k))
        for name, x, got in (("first", single, base), ("repeat", single.repeat(1, k, 1), repeat)):
            explicit = pool(x if r is None else torch.cat((x, r), 1))
            torch.testing.assert_close(got, explicit, atol=1e-4, rtol=2e-5)
            errors[branch + "_" + name] = float((got - explicit).abs().max())
    return errors


@torch.no_grad()
def fill_views(item, i, bags):
    model = item["model"]
    rna = model.rna_input(item["rna"][i : i + 1])
    k = len(bags)
    whole = bags.transpose(0, 1).flatten(0, 1).unsqueeze(0)
    for raw, changed, x, shift in (
        ("first", "repeat", bags[:1], math.log(k)),
        ("whole", "neutral", whole, -math.log(k)),
    ):
        path = x + model.path_type
        for branch, block, with_rna in BRANCHES:
            pool = model.synergy if branch == "synergy" else model.fusion
            a, b, mass = mass_pair(pool, path, rna if with_rna else None, shift)
            for j, (name, v) in enumerate(((raw, a), (changed, b))):
                item["features"][name][i].chunk(4)[block].copy_(v[0])
                item["mass"][branch][name][i].copy_(mass[0, j])


def allocate(item, device):
    model = item["model"]
    c = torch.load(item["src"], map_location="cpu", mmap=True, weights_only=True)
    item.pop("views")
    item["features"] = {arm: c["four"].to(device, copy=True) for arm in ARMS}
    item["mass"] = {
        branch: {
            arm: torch.empty(len(c["four"]), model.synergy.attention.heads, 3, device=device)
            for arm in ARMS
        }
        for branch, _, _ in BRANCHES
    }


def validation_masses(d, n):
    report = {}
    for branch, modes in d.items():
        masses = {a: m[n:].cpu().double() for a, m in modes.items()}
        for m in masses.values():
            torch.testing.assert_close(m.sum(-1), torch.ones_like(m[..., 0]), rtol=0, atol=2e-6)
        for small, large in (("first", "repeat"), ("neutral", "whole")):
            if (masses[small][..., 1] - masses[large][..., 1]).max() > 2e-6:
                raise ValueError("Increased pathology count reduced its probability mass")
        report[branch] = {
            a: dict(
                mean=m.mean((0, 1)).tolist(),
                per_head=m.mean(0).tolist(),
                both_modalities_above_1pct=float(
                    ((m[..., 1] > 0.01) & (m[..., 2] > 0.01)).double().mean()
                ),
            )
            for a, m in masses.items()
        }
    return report


def save(item, tag, args, old):
    record = old["files"][tag]
    ref = args.bags / (tag + ".pt")
    if (
        item["baseline"] != record["baseline"]
        or checksum(ref) != record["features"]
        or checksum(item["src"]) != item["baseline"]
    ):
        raise ValueError("Mismatched reference encoder or earlier bag views")
    c, prior = (
        torch.load(f, map_location="cpu", weights_only=True, mmap=True) for f in (item["src"], ref)
    )
    views = {a: v.cpu() for a, v in item["features"].items()}
    if any(not torch.isfinite(v).all() for v in views.values()):
        raise ValueError("Non-finite representations")
    errors = {}
    for a, x in (("first", c["four"]), ("whole", prior["whole"])):
        delta = views[a] - x
        rms = float(delta.square().mean().sqrt())
        errors[a] = dict(rms=rms, max_abs=float(delta.abs().max()))
        if rms > 0.001:
            raise ValueError("Unexpected replay error")
    diagnostics = validation_masses(item["mass"], c["train_size"])
    path = args.out / (tag + ".pt")
    torch.save(views, path)
    return dict(
        baseline=item["baseline"],
        features=checksum(path),
        fp32_check=item["check"],
        replay=errors,
        validation_mass=diagnostics,
    )


def run(args):
    path = args.archive / "sampled_cohort.pt"
    old = json.loads((args.bags / "manifest.json").read_text())
    if (
        checksum(path) != CACHE_HASH
        or old["cache"] != CACHE_HASH
        or old["manifest"] != checksum(args.manifest)
        or not matches_text(Path(__file__).with_name("miib_subbags.py"), old["source"])
        or old["length"] != LENGTH
        or old["limit"] != LIMIT
        or old["stats"] != checksum(args.bags / "stats.pt")
    ):
        raise ValueError("Unverified preceding experiment")
    data = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    counts = torch.load(args.bags / "stats.pt", map_location="cpu", weights_only=True)["count"]
    orders, _ = background(data, args.splits, args.site_root)
    args.out.mkdir(parents=True, exist_ok=False)
    meta = dict(
        start=now(),
        cache=CACHE_HASH,
        bags=checksum(args.bags / "manifest.json"),
        source={k: checksum(Path(__file__).with_name(k)) for k in SOURCE_FILES},
        mass_order=["cls", "path", "rna"],
        files={},
    )
    device = torch.device("cuda:0")
    models = load_models(args, data, orders, device)
    for item in models.values():
        allocate(item, device)
    print("Models loaded", now(), flush=True)
    seen = set()
    for j, (ix, patches) in enumerate(patient_rows(args.manifest, data)):
        if ix in seen or len(patches) != int(counts[ix]):
            raise ValueError("Unexpected patient order or number of bags")
        seen.add(ix)
        bags = patches.to(device)
        for item in models.values():
            i = item["position"][ix]
            if "check" not in item and len(bags) == LIMIT:
                item["check"] = verify_real_example(
                    item["model"], bags[:1], item["rna"][i : i + 1], len(bags)
                )
            with torch.autocast("cuda", dtype=torch.bfloat16):
                fill_views(item, i, bags)
        if j == 0 or (j + 1) % 50 == 0:
            torch.cuda.synchronize()
            print(j + 1, "patients", now(), flush=True)
    if seen != set(range(len(counts))) or len(models) != 20:
        raise ValueError("Incomplete coverage")
    for tag, item in models.items():
        meta["files"][tag] = save(item, tag, args, old)
    meta.update(end=now(), peak_MiB=torch.cuda.max_memory_allocated() / 2**20)
    with (args.out / "manifest.json").open("x", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, allow_nan=False)
        f.write("\n")
    print("Completed", now(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    inputs(p)
    p.add_argument("--bags", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    run(args)
