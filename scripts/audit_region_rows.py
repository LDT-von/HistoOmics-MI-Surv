"""Count duplicate feature vectors and compare the two bag pairs without outcomes or model predictions."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from scripts.interaction_features import CACHE_HASH, checksum


def row_keys(x):
    a = np.asarray(x)
    if a.ndim != 2 or min(a.shape) < 1 or not np.isfinite(a).all():
        raise ValueError("Invalid feature rows")
    # Count feature-vector equality at float32 precision, canonicalizing signed zeros.
    y = np.ascontiguousarray(a, dtype=np.float32) + np.float32(0.0)
    return {hashlib.sha256(row).digest() for row in y}


def compare(data, regions):
    primary = data["patches"]
    n = len(primary)
    count = regions["count"]
    alternate = regions["second"]
    holdout = regions["holdout"]
    if (
        primary.ndim != 3
        or count.shape != (n,)
        or alternate.shape != primary.shape
        or holdout.shape != (n, 2, *primary.shape[1:])
        or not torch.all((count >= 1) & (count <= 16))
    ):
        raise ValueError("Mismatched regional views")
    previous = set()
    total = duplicates = zeros = 0
    collisions = 0
    rows = {"training": [], "extra": [], "between_pairs": []}
    rms = {"training": [], "extra": []}
    for i in range(n):
        views = [primary[i]]
        if count[i] >= 2:
            views.append(alternate[i])
        elif not torch.equal(primary[i], alternate[i]):
            raise ValueError("Wrong single-bag fallback")
        if count[i] >= 4:
            views.extend(holdout[i].unbind(0))
        keys = []
        for v in views:
            k = row_keys(v.numpy())
            total += len(v)
            duplicates += len(v) - len(k)
            zeros += int((v == 0).all(dim=1).sum())
            keys.append(k)
        union = set().union(*keys)
        collisions += len(union & previous)
        previous.update(union)
        for j, arm in ((0, "training"), (2, "extra")):
            if len(keys) >= j + 2:
                rows[arm].append(len(keys[j] & keys[j + 1]))
                gap = views[j].double().mean(0) - views[j + 1].double().mean(0)
                rms[arm].append(float(gap.square().mean().sqrt()))
        if len(keys) == 4:
            rows["between_pairs"].append(len((keys[0] | keys[1]) & (keys[2] | keys[3])))
    result = dict(
        n_patients=n,
        total_rows=total,
        within_bag_repeats=duplicates,
        zero_vectors=zeros,
        unique_patient_rows_seen_in_prior_patients=collisions,
    )
    for arm, values in rows.items():
        result[arm] = dict(
            n=len(values), matched_vectors=sum(values), patients_with_match=sum(v > 0 for v in values)
        )
        if arm in rms and rms[arm]:
            result[arm]["median_centroid_rms"] = float(np.median(rms[arm]))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, default=Path("../dss_crossfold_20261206"))
    p.add_argument("--experiment", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        p.error("Use a new file")
    torch.set_num_threads(1)
    raw = args.archive / "sampled_cohort.pt"
    path = args.experiment / "regions.pt"
    metadata = json.loads((args.experiment / "regions.json").read_text())
    if (
        checksum(raw) != CACHE_HASH
        or metadata["key"]["cache"] != CACHE_HASH
        or checksum(path) != metadata["result"]
    ):
        raise ValueError("Unverified patch archive")
    result = compare(
        *(torch.load(f, map_location="cpu", weights_only=True, mmap=True) for f in (raw, path))
    )
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
