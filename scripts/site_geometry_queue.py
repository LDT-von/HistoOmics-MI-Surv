"""Rebuild geometry-only BLCA encoders with tissue source sites disjoint across each split."""

import argparse
import csv
from itertools import zip_longest
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from scripts.local_dss_cache import indices
from scripts.site_survival import CACHE_HASH, site_folds
from scripts.train_guided_blca import REFERENCE, checksum, train_folds


def patient_sites(cache):
    patients = cache["patients"]
    ids = sorted(patients, key=patients.get)
    if sorted(patients.values()) != list(range(379)) or not all(
        re.fullmatch(r"TCGA-[A-Za-z0-9]{2}-[A-Za-z0-9]{4}", p) for p in ids
    ):
        raise ValueError("Unexpected patient index or site format")
    names, sites = np.unique([p.split("-")[1] for p in ids], return_inverse=True)
    if len(names) != 33:
        raise ValueError("Expected the original 33 tissue source sites")
    return ids, sites


def site_orders(cache):
    _, sites = patient_sites(cache)
    orders = []
    for tr, va in site_folds(sites):
        if np.intersect1d(sites[tr], sites[va]).size:
            raise ValueError("Overlapping sites")
        orders.append((torch.as_tensor(tr, dtype=torch.long), torch.as_tensor(va, dtype=torch.long)))
    return orders


def verify_splits(cache, directory):
    orders = site_orders(cache)
    loaded = indices(cache, directory)
    for a, b in zip(orders, loaded, strict=True):
        if not all(torch.equal(x, y) for x, y in zip(a, b)):
            raise ValueError("Site fold disagrees with the fixed partition")
    return orders


def write_site_splits(cache, directory):
    ids, _ = patient_sites(cache)
    directory.mkdir(exist_ok=False, parents=True)
    for i, (tr, va) in enumerate(site_orders(cache)):
        with (directory / f"fold_{i}.csv").open("x", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["train", "val"])
            writer.writerows(
                zip_longest([ids[j] for j in tr.tolist()], [ids[j] for j in va.tolist()], fillvalue="")
            )
    verify_splits(cache, directory)


def site_reference(splits):
    ref = json.loads(REFERENCE.read_text())
    for name in ref["sha256"]:
        if name.endswith(".csv"):
            ref["sha256"][name] = checksum(splits / name)
    return ref


def run(root, archive):
    source = archive / "sampled_cohort.pt"
    if checksum(source) != CACHE_HASH:
        raise ValueError("Unexpected archive")
    cache = torch.load(source, weights_only=True, mmap=True, map_location="cpu")
    root.mkdir(parents=True, exist_ok=False)
    splits = root / "splits"
    write_site_splits(cache, splits)
    train_folds(root / "runs", archive, splits, site_reference(splits), guided=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, default=Path("../dss_crossfold_20261206"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    run(args.out, args.archive)
