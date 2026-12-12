"""Compare two development pretraining runs after checking exact input and outcome pairing."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from scripts.compare_survival_readouts import compare
from scripts.paired_c_bootstrap import paired_interval


def check_pair(a, b):
    if a["train_size"] != b["train_size"]:
        raise ValueError("Different training sets")
    for k in ("time", "event", "indices", "rna", "mean", "std"):
        if not torch.equal(a[k], b[k]):
            raise ValueError(f"Mismatched {k} in purportedly paired runs")
    for data in (a, b):
        if data["ssl_epochs"] != 20 or len(data["history"]) != 15:
            raise ValueError("Expected 20+15 training protocol")


def config(cache):
    return (
        int(cache["seed"]),
        float(cache.get("geometry_weight", 0.0)),
        bool(cache.get("prognosis_guided", False)),
    )


def run(before, after):
    seen = set()
    configurations = set()
    raw = []
    summaries = []
    for i in range(5):
        a, b = [
            torch.load(d / f"fold_{i}.pt", mmap=True, weights_only=True, map_location="cpu")
            for d in (before, after)
        ]
        check_pair(a, b)
        ix = a["indices"].tolist()
        n = a["train_size"]
        configurations.add((config(a), config(b)))
        if len(configurations) != 1 or sorted(ix) != list(range(379)) or seen.intersection(ix[n:]):
            raise ValueError("Invalid comparison across folds")
        seen.update(ix[n:])
        row = {}
        preds = dict(time=a["time"][n:].numpy(), event=a["event"][n:].numpy())
        for name, c in (("old", a), ("new", b)):
            r, p = compare(c)
            if name == "old":
                preds["direct"] = p["cox_direct"]
                row["direct"] = r["scores"]["cox_direct"]
            np.testing.assert_array_equal(p["cox_direct"], preds["direct"])
            row[name + "_geometry"] = r["train_geometry"]
            for arm in ("original", "cox_four", "cox_combined", "discrete_four"):
                preds[name + "_" + arm] = p[arm]
                row[name + "_" + arm] = r["scores"][arm]
        raw.append(preds)
        summaries.append(row)
    if len(seen) != 379:
        raise ValueError("Incomplete validation partition")
    avg = {
        k: {s: float(np.mean([r[k][s] for r in summaries])) for s in summaries[0][k]}
        for k in summaries[0]
    }
    paired = {}
    for a, b in [
        ("old_original", "new_original"),
        ("old_cox_four", "new_cox_four"),
        ("old_cox_combined", "new_cox_combined"),
        ("direct", "new_cox_combined"),
        ("direct", "new_cox_four"),
        ("direct", "new_discrete_four"),
    ]:
        d = paired_interval(
            [dict(time=r["time"], event=r["event"], baseline=r[a], candidate=r[b]) for r in raw]
        )
        d["wins"] = sum(x[b]["c"] > x[a]["c"] for x in summaries)
        d["delta_nll"] = avg[b]["nll"] - avg[a]["nll"]
        paired[b + "_minus_" + a] = d
    old, new = configurations.pop()
    keys = ["seed", "geometry_weight", "prognosis_guided"]
    return dict(
        before=dict(zip(keys, old)),
        after=dict(zip(keys, new)),
        macro=avg,
        paired=paired,
        folds=summaries,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        result = run(args.before, args.after)
    with args.out.open("x", encoding="utf-8") as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(result["paired"])
