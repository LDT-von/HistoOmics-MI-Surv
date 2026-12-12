"""Local BLCA diagnostic: train-fold morphology proportions and Hallmark means."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits
from cancer_parity import dct_bin_edges, discretize_labels
from scripts.compare_survival_readouts import metrics
from scripts.paired_c_bootstrap import paired_interval
from survival_readout import DIRECT, FOUR, feature_blocks, fit_readout

GENES_HASH = "b4ff11995c45eb7876c155c43e76bc21842a6b07cf83a6387c634a6321e20f05"
GMT_HASH = "f22066af72e215ccb7b89d88e492c07e1eef17534c2ca7b0f9902cfecbbdd8e9"


def mixture(first, second, fraction):
    return {
        **{k: (1.0 - fraction) * w for k, w in first.items()},
        **{k: fraction * w for k, w in second.items()},
    }


STRUCTURED = mixture(DIRECT, {"morph": 0.5, "hallmark": 0.5}, 0.30)
ARMS = {
    "direct": DIRECT,
    "plus_morph": mixture(DIRECT, {"morph": 1.0}, 0.15),
    "plus_hallmark": mixture(DIRECT, {"hallmark": 1.0}, 0.15),
    "structured": STRUCTURED,
    "structured_cls": mixture(STRUCTURED, FOUR, 0.20),
}


def membership(genes, gmt):
    for path, expected in [(genes, GENES_HASH), (gmt, GMT_HASH)]:
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError("Unexpected gene order or Hallmark version")
    names = genes.read_text(encoding="utf-8-sig").splitlines()
    ids = {s: i for i, s in enumerate(names)}
    paths = [line.split("\t")[2:] for line in gmt.read_text(encoding="utf-8-sig").splitlines()]
    W = np.zeros((len(names), len(paths)), dtype=np.float32)
    for j, symbols in enumerate(paths):
        for gene in symbols:
            if gene in ids:
                W[ids[gene], j] = 1.0
    if W.shape != (4168, 50) or np.min(W.sum(0)) < 1 or len(ids) != len(names):
        raise ValueError("Incomplete Hallmark mapping")
    return W / W.sum(0)


def morphology(patches, n, clusters=16):
    """Train on 32 evenly selected patches per patient; evaluate using every supplied patch."""
    if n <= 0 or n > len(patches):
        raise ValueError("Invalid training size")
    subset = patches[:n, :: max(1, patches.shape[1] // 32)].reshape(-1, patches.shape[-1]).copy()
    subset /= np.maximum(np.linalg.norm(subset, axis=1, keepdims=True), 1e-8)
    km = KMeans(n_clusters=clusters, random_state=3, n_init=1, max_iter=40).fit(subset)
    hist = []
    for bag in patches:
        x = bag / np.maximum(np.linalg.norm(bag, axis=1, keepdims=True), 1e-8)
        hist.append(np.sqrt(np.bincount(km.predict(x), minlength=clusters) / len(x)))
    return np.stack(hist)


def run(args):
    W = membership(args.genes, args.gmt)
    raw = torch.load(
        args.archive / "sampled_cohort.pt", mmap=True, weights_only=True, map_location="cpu"
    )
    seen = set()
    records, predictions = [], []
    configs = set()
    for i in range(5):
        data = torch.load(args.cache / f"fold_{i}.pt", mmap=True, weights_only=True, map_location="cpu")
        n, ix = data["train_size"], data["indices"]
        configs.add(
            (
                data["seed"],
                data["ssl_epochs"],
                data.get("geometry_weight", 0.0),
                data.get("prognosis_guided", False),
            )
        )
        if (
            sorted(ix.tolist()) != list(range(379))
            or seen.intersection(ix[n:].tolist())
            or len(configs) > 1
        ):
            raise ValueError("Inconsistent development protocol")
        seen.update(ix[n:].tolist())
        blocks = feature_blocks(*(data[k].numpy() for k in ("four", "rna", "mean", "std")))
        patches = raw["patches"][ix].numpy()
        np.testing.assert_allclose(patches.mean(1), blocks["mean"], atol=1e-5, rtol=1e-5)
        blocks["morph"] = morphology(patches, n)
        blocks["hallmark"] = blocks["rna"] @ W
        del patches
        t, e = [data[k].numpy() for k in ("time", "event")]
        y = discretize_labels(t, dct_bin_edges(t[:n], e[:n]))
        train, val = [{k: a[s] for k, a in blocks.items()} for s in (slice(n), slice(n, None))]
        scores, risks = {}, dict(time=t[n:], event=e[n:])
        for arm, weights in ARMS.items():
            head = fit_readout(train, t[:n], e[:n], y[:n], weights)
            scores[arm], risks[arm] = metrics(head.predict(val), t[n:], e[n:], y[n:])
        records.append(scores)
        predictions.append(risks)
        print(i, {k: round(v["c"], 4) for k, v in scores.items()}, flush=True)
    if len(seen) != 379:
        raise ValueError("Missing validation patients")
    paired = {}
    for a, b in [("direct", k) for k in ARMS if k != "direct"] + [("structured", "structured_cls")]:
        paired[b + "_minus_" + a] = paired_interval(
            [dict(time=r["time"], event=r["event"], baseline=r[a], candidate=r[b]) for r in predictions]
        )
    avg = {
        k: {metric: float(np.mean([r[k][metric] for r in records])) for metric in ("c", "nll")}
        for k in ARMS
    }
    return dict(
        arms=ARMS,
        folds=records,
        macro=avg,
        paired=paired,
        config=list(configs.pop()),
        gene_order_sha256=GENES_HASH,
        gmt_sha256=GMT_HASH,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--archive", type=Path, default=Path("../dss_crossfold_20261206"))
    p.add_argument("--genes", type=Path, required=True)
    p.add_argument("--gmt", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        report = run(args)
    print(report["macro"])
    with args.out.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
