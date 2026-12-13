"""Train site-preserving pairing controls for the frozen dual-region BLCA experiment."""

import argparse
import contextlib
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from scripts.interaction_features import CACHE_HASH, COHORTS, SEEDS, checksum, inputs, now
from scripts.paired_region_views import load_inputs, read, read_pairs, verify_candidate
from scripts.ssl_pair_control import donors, ssl_pairing
from scripts.train_region_views import train_one

VARIANT = "within_training_site_rna_cycle_ssl_only_v1"
ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    "scripts/train_ssl_control.py",
    "scripts/ssl_pair_control.py",
    "scripts/train_region_views.py",
    "scripts/region_views.py",
    "scripts/local_dss_cache.py",
    "comparison_miib.py",
    "comparison_batching.py",
    "cancer_rna.py",
)


def source_hashes():
    return {k: checksum(ROOT / k) for k in SOURCES}


def plan(args):
    return dict(
        control=VARIANT,
        training=checksum(args.experiment / "training.json"),
        archive=CACHE_HASH,
        sources=source_hashes(),
    )


def binding(saved, key, mapping):
    return dict(
        matched=saved["files"][key]["result"],
        baseline=saved["files"][key]["baseline"],
        train_size=len(mapping),
        changed=int((mapping != torch.arange(len(mapping))).sum()),
        mapping_sha256=hashlib.sha256(mapping.numpy().tobytes()).hexdigest(),
    )


def exact_replay(a, b):
    for k in ("seed", "train_size", "audit", "model_kwargs", "history"):
        if a[k] != b[k]:
            raise ValueError("Identity replay changed " + k)
    for k in ("indices", "four", "logits", "extra", "reference", "eligible"):
        torch.testing.assert_close(a[k], b[k], atol=0, rtol=0)
    for k in ("model_state", "probe_state"):
        if a[k].keys() != b[k].keys():
            raise ValueError("State dict mismatch")
        for name, value in a[k].items():
            torch.testing.assert_close(value, b[k][name], atol=0, rtol=0)
    for k, v in a["ssl"].items():
        if k != "wall_seconds" and v != b["ssl"][k]:
            raise ValueError("Pretraining mismatch on the identity assignment")


def verify_control(c, matched, candidate, count, link):
    verify_candidate(c, candidate, count)
    if (
        candidate["pairing_control"] != VARIANT
        or candidate["pairing"] != link
        or candidate["boundary"] != dict(fit_calls=1, probe_calls=1, changed=link["changed"])
        or candidate["audit"] != matched["audit"]
        or not torch.equal(candidate["reference"], matched["reference"])
        or candidate["model_state"].keys() != matched["model_state"].keys()
        or not link["changed"]
        or all(torch.equal(v, matched["model_state"][k]) for k, v in candidate["model_state"].items())
    ):
        raise ValueError("Invalid control pairing or unchanged model")


def checked_read(root, key, settings, link, c, matched, count, manifest_record=None):
    data = root / (key + ".pt")
    rec = json.loads((root / (key + ".json")).read_text())
    if (
        rec["settings"] != settings
        or rec["pairing"] != link
        or rec["result"] != checksum(data)
        or (manifest_record is not None and manifest_record != rec)
    ):
        raise ValueError("Unverified control files")
    candidate = read(data)
    verify_control(c, matched, candidate, count, link)
    return candidate, rec


def save_meta(path, info):
    with path.open("x", encoding="utf-8") as f:
        json.dump(info, f, allow_nan=False, indent=2)
        f.write("\n")


def fit(data, regions, c, order, seed, mapping, log):
    with (
        log.open("a", encoding="utf-8") as f,
        contextlib.redirect_stdout(f),
        ssl_pairing(mapping) as audit,
    ):
        model = train_one(data, regions, c, order, seed, torch.device("cuda:0"))
    return model, audit


def run(args):
    data, sites, orders, saved, count = load_inputs(args)
    regions = read(args.experiment / "regions.pt")
    settings = plan(args)
    root = args.out
    root.mkdir(exist_ok=True, parents=True)
    if (root / "training.json").exists():
        raise ValueError("Already completed")
    manifest = dict(start=now(), settings=settings, files={})
    identity_path = root / "identity.json"
    first = "original_0_13"
    for group in COHORTS:
        for fold, order in enumerate(orders[group]):
            mapping = donors(sites[order[0].numpy()], group, fold)
            pair = read_pairs(args, group, fold, order, saved, data, count)
            for seed in SEEDS:
                c, matched = pair[seed]
                key = f"{group}_{fold}_{seed}"
                link = binding(saved, key, mapping)
                if key == first:
                    if not identity_path.exists():
                        print("Identity replay", key, now(), flush=True)
                        replay, audit = fit(
                            data,
                            regions,
                            c,
                            order,
                            seed,
                            torch.arange(len(mapping)),
                            root / "identity.log",
                        )
                        exact_replay(replay, matched)
                        del replay
                        save_meta(
                            identity_path,
                            dict(
                                settings=settings,
                                matched=link["matched"],
                                audit=audit,
                                completed=now(),
                                exact=True,
                            ),
                        )
                    identity = json.loads(identity_path.read_text())
                    if (
                        identity["settings"] != settings
                        or identity["matched"] != link["matched"]
                        or identity["audit"] != dict(fit_calls=1, probe_calls=1, changed=0)
                        or identity["exact"] is not True
                    ):
                        raise ValueError("Mismatched identity replay")
                    manifest["identity"] = identity
                    print("Identity verified", now(), flush=True)
                if "identity" not in manifest or source_hashes() != settings["sources"]:
                    raise ValueError("No identity control or changed code")
                marker = root / (key + ".json")
                dest = root / (key + ".pt")
                if marker.exists():
                    _, rec = checked_read(root, key, settings, link, c, matched, count)
                else:
                    if dest.exists():
                        raise ValueError("Unverified existing checkpoint")
                    started = time.monotonic()
                    model, audit = fit(data, regions, c, order, seed, mapping, root / (key + ".log"))
                    model.update(pairing=link, boundary=audit, pairing_control=VARIANT)
                    verify_control(c, matched, model, count, link)
                    if (
                        checksum(args.experiment / dest.name) != link["matched"]
                        or source_hashes() != settings["sources"]
                    ):
                        raise ValueError("Changed reference or source")
                    with dest.open("xb") as f:
                        torch.save(model, f)
                    del model
                    rec = dict(
                        settings=settings,
                        pairing=link,
                        result=checksum(dest),
                        seconds=round(time.monotonic() - started, 2),
                    )
                    save_meta(marker, rec)
                manifest["files"][key] = rec
                print("Verified", key, now(), rec["seconds"], flush=True)
    if (
        len(manifest["files"]) != 20
        or plan(args) != settings
        or checksum(args.archive / "sampled_cohort.pt") != CACHE_HASH
        or checksum(args.experiment / "regions.pt") != saved["regions"]["result"]
    ):
        raise ValueError("Incomplete or changed inputs")
    manifest.update(end=now(), peak_MiB=torch.cuda.max_memory_allocated() / 2**20)
    save_meta(root / "training.json", manifest)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    inputs(p)
    p.add_argument("--experiment", type=Path, required=True)
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    run(p.parse_args())
