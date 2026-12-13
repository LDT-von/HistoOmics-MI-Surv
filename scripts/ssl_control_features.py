"""Recover held-out and train features from SSL-only pairing controls, using true patient pairs throughout."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from scripts.coverage_features import check_patient, check_views, SOURCES
from scripts.interaction_features import COHORTS, SEEDS, checksum, now
from scripts.local_dss_cache import BatchedMIIB
from scripts.miib_subbags import patient_rows
from scripts.paired_region_views import read, read_pairs
from scripts.pairing_features import add_inputs, checked_wide, inputs
from scripts.patch_mass_features import allocate, fill_views
from scripts.ssl_pair_control import donors
from scripts.train_guided_blca import matches_text
from scripts.train_ssl_control import binding, checked_read, plan, ROOT

EXTRA = ("ssl_control_features.py", "pairing_features.py", *SOURCES)


def arguments(p):
    add_inputs(p)
    p.add_argument("--trained", type=Path, required=True, help="Completed SSL-only reassignment run")


def checked_inputs(args):
    source = inputs(args)
    training = json.loads((args.trained / "training.json").read_text())
    identity = json.loads((args.trained / "identity.json").read_text())
    settings = training["settings"]
    expected = plan(args)
    if (
        len(training["files"]) != 20
        or expected["sources"].keys() != settings["sources"].keys()
        or any(not matches_text(ROOT / k, v) for k, v in settings["sources"].items())
        or {**expected, "sources": settings["sources"]} != settings
        or training["identity"] != identity
        or identity["settings"] != settings
        or not identity["exact"]
        or identity["matched"] != source[3]["files"]["original_0_13"]["result"]
        or identity["audit"] != dict(fit_calls=1, probe_calls=1, changed=0)
    ):
        raise ValueError("Wrong training references or missing identity control")
    return source, training


def check_neutral(wide, primary, counts):
    if wide.shape != primary.shape or not torch.isfinite(wide).all():
        raise ValueError("Invalid large-bag activations")
    torch.testing.assert_close(wide.chunk(4, 1)[2], primary.chunk(4, 1)[2], atol=0, rtol=0)
    torch.testing.assert_close(wide[counts == 1], primary[counts == 1], atol=0, rtol=0)


def fold_models(args, source, training, group, fold):
    data, sites, orders, saved, count, old, _, meta = source
    order = orders[group][fold]
    tr, va = order
    mapping = donors(sites[tr.numpy()], group, fold)
    pairs = read_pairs(args, group, fold, order, saved, data, count)
    for seed in SEEDS:
        key = f"{group}_{fold}_{seed}"
        c, matched = pairs[seed]
        link = binding(saved, key, mapping)
        control, rec = checked_read(
            args.trained, key, training["settings"], link, c, matched, count, training["files"][key]
        )
        wide = checked_wide(args, key, saved, old, meta, len(va))
        check_neutral(wide, matched["four"], count[c["indices"]])
        yield key, seed, c, matched, control, wide, rec


def models(args, source, training, device):
    items = {}
    for group in COHORTS:
        for fold in range(5):
            for tag, _, c, _, q, _, _ in fold_models(args, source, training, group, fold):
                model = BatchedMIIB(**q["model_kwargs"])
                model.load_state_dict(q["model_state"], strict=True)
                model.project = torch.nn.Identity()
                item = dict(
                    src=args.trained / (tag + ".pt"),
                    train_size=c["train_size"],
                    views={},
                    model=model.eval().requires_grad_(False).to(device),
                    rna=c["rna"].to(device),
                    position=torch.argsort(q["indices"]).tolist(),
                    checks=0,
                    error=torch.zeros((), device=device),
                )
                allocate(item, device)
                items[tag] = item
    return items


def record_key(args):
    return dict(
        training=checksum(args.trained / "training.json"),
        reference=checksum(args.features / "manifest.json"),
        source={k: checksum(Path(__file__).with_name(k)) for k in EXTRA},
    )


@torch.no_grad()
def run(args):
    source, training = checked_inputs(args)
    data, _, _, _, count, _, stats, _ = source
    if checksum(args.manifest) != data["source_hashes"]["manifest"]:
        raise ValueError("Unexpected manifest")
    args.out.mkdir(parents=True, exist_ok=False)
    meta = dict(start=now(), key=record_key(args), files={})
    device = torch.device("cuda:0")
    items = models(args, source, training, device)
    regions = read(args.experiment / "regions.pt")
    print("Encoders verified", len(items), now(), flush=True)
    seen = set()
    for ix, patches in patient_rows(args.manifest, data):
        if ix in seen:
            raise ValueError("Duplicate donor")
        seen.add(ix)
        check_patient(patches, ix, stats, regions)
        bags = patches.to(device)
        whole = bags.transpose(0, 1).flatten(0, 1).unsqueeze(0)
        for item in items.values():
            i = item["position"][ix]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                fill_views(item, i, bags)
                if i >= item["train_size"]:
                    ref = item["model"].four_cls([whole], item["rna"][i : i + 1]).float()[0]
                    error = (ref - item["features"]["whole"][i]).abs().max()
                    item["error"] = torch.maximum(error, item["error"])
                    item["checks"] += 1
        if len(seen) % 50 == 0:
            torch.cuda.synchronize()
            print(len(seen), "patients", now(), flush=True)
    if seen != set(range(len(count))) or len(items) != 20 or record_key(args) != meta["key"]:
        raise ValueError("Incomplete or changed feature run")
    for tag, item in items.items():
        ref = training["files"][tag]["result"]
        if checksum(item["src"]) != ref:
            raise ValueError("Checkpoint changed")
        control = read(item["src"])
        views = {k: v.cpu() for k, v in item["features"].items()}
        if item["checks"] != len(count) - item["train_size"] or float(item["error"]) != 0:
            raise ValueError("Inexact whole-bag replay")
        check_views(views, control["four"], count[control["indices"]])
        dest = args.out / (tag + ".pt")
        with dest.open("xb") as f:
            torch.save(dict(neutral=views["neutral"]), f)
        meta["files"][tag] = dict(
            checkpoint=ref,
            derived=checksum(dest),
            heldout_checks=item["checks"],
            max_whole_error=float(item["error"]),
        )
    meta.update(end=now(), peak_MiB=torch.cuda.max_memory_allocated() / 2**20)
    with (args.out / "manifest.json").open("x", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    parser.add_argument("--manifest", type=Path, required=True)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    run(parser.parse_args())
