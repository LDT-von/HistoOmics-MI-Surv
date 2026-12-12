"""Check direct UNI + RNA survival under 4096 real-or-fewer patches in the same local folds."""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from threadpoolctl import threadpool_limits
import torch

from scripts.local_dss_cache import indices
from scripts.compare_survival_readouts import metrics
from scripts.paired_c_bootstrap import paired_interval
from cancer_parity import dct_bin_edges, discretize_labels, select_patch_rows
from cancer_rna import fit_rna_scaler, transform_rna
from survival_readout import fit_equal_late, fit_readout, DIRECT


def pool(manifest, cache):
    if hashlib.sha256(manifest.read_bytes()).hexdigest() != cache["source_hashes"]["manifest"]:
        raise ValueError("Manifest identity mismatch")
    with manifest.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != len(cache["patients"]) or {r["patient_id"] for r in rows} != set(cache["patients"]):
        raise ValueError("Inconsistent cohort")
    means = torch.empty(len(rows), 1024)
    stds = torch.empty_like(means)
    short = 0
    for j, row in enumerate(rows):
        ix = cache["patients"][row["patient_id"]]
        raw = row["wsi_pt"]
        slides = json.loads(raw) if raw.startswith("[") else [raw]
        tensors = [
            torch.load(manifest.parent / f, map_location="cpu", weights_only=True, mmap=True)
            for f in slides
        ]
        x = torch.cat(tensors) if len(tensors) > 1 else tensors[0]
        prev, _ = select_patch_rows(len(x), 256, "eval")
        torch.testing.assert_close(x[prev].float(), cache["patches"][ix], atol=0, rtol=0)
        current, padding = select_patch_rows(len(x), 4096, "eval")
        short += int(padding > 0)
        stds[ix], means[ix] = torch.std_mean(x[current].float(), dim=0, unbiased=False)
        if j % 50 == 0:
            print(j, "patients verified", flush=True)
    return means.numpy(), stds.numpy(), short


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--archive", type=Path, default=Path("../dss_crossfold_20261206"))
    p.add_argument("--splits", type=Path, default=Path("E:/SlotSPE/dataset_csv/splits/5fold/blca"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(2)
    cache = torch.load(
        args.archive / "sampled_cohort.pt", weights_only=True, map_location="cpu", mmap=True
    )
    orders = indices(cache, args.splits)
    mean, std, short = pool(args.manifest, cache)
    out = dict(short_bags=short, folds=[])
    preds = []
    with threadpool_limits(limits=1):
        for t, v in orders:
            times, events = [cache[k].numpy() for k in ("time", "event")]
            edges = dct_bin_edges(times[t], events[t], 4)
            y = discretize_labels(times, edges)
            rna = transform_rna(cache["rna"], fit_rna_scaler(cache["rna"][t])).clamp(-5.0, 5.0).numpy()
            choices = {
                "direct_256": (
                    cache["patches"].mean(1).numpy(),
                    cache["patches"].std(1, unbiased=False).numpy(),
                    DIRECT,
                ),
                "direct_4096": (mean, std, DIRECT),
                "late_equal_4096": (mean, std, None),
                "wsi_4096": (mean, std, {"mean": 0.5, "std": 0.5}),
                "rna": (mean, std, {"rna": 1.0}),
            }
            fold, risks = {}, {}
            for arm, (m, s, w) in choices.items():
                blocks = dict(mean=m, std=s, rna=rna)
                train = {k: x[t] for k, x in blocks.items()}
                if w is None:
                    head = fit_equal_late(train, times[t], events[t], y[t])
                else:
                    head = fit_readout(train, times[t], events[t], y[t], w)
                z = head.predict({k: x[v] for k, x in blocks.items()})
                fold[arm], risks[arm] = metrics(z, times[v], events[v], y[v])
            out["folds"].append(fold)
            preds.append(dict(time=times[v], event=events[v], **risks))
        out["macro"] = {
            k: {key: float(np.mean([r[k][key] for r in out["folds"]])) for key in ("c", "nll")}
            for k in choices
        }
        out["paired_c"] = {
            k: paired_interval(
                [
                    dict(time=r["time"], event=r["event"], baseline=r[k], candidate=r["direct_4096"])
                    for r in preds
                ]
            )
            for k in ("direct_256", "wsi_4096", "rna", "late_equal_4096")
        }
    print(out["macro"])
    with args.out.open("x") as f:
        json.dump(out, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
