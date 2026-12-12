"""Paired readout and held-out sensitivity to patch sampling, using frozen geometry encoders."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from threadpoolctl import threadpool_limits
import torch

from cancer_parity import dct_bin_edges, discretize_labels
from scripts.interaction_features import (
    CACHE_HASH,
    COHORTS,
    GUIDANCE,
    SEEDS,
    background,
    check_source,
    checksum,
    inputs,
    source_path,
)
from scripts.miib_subbags import LENGTH, LIMIT, VIEWS
from scripts.multiseed_survival import ensemble_logits, score
from scripts.paired_guided_blca import paired_summaries, patient_losses
from scripts.paired_pretraining import check_pair
from scripts.train_guided_blca import matches_text
from survival_readout import (
    COMBINED,
    DIRECT,
    FOUR,
    MODALITIES,
    feature_blocks,
    fit_equal_late,
    fit_readout,
)

CONTRASTS = (
    ("first_joint", "average_joint"),
    ("cached_joint", "first_joint"),
    ("whole_joint", "average_joint"),
    ("first_four", "average_four"),
    ("whole_four", "average_four"),
    ("direct", "average_joint"),
    ("late_equal", "average_joint"),
    ("first_joint", "large_average"),
    ("large_whole", "large_average"),
    ("large_direct", "large_average"),
    ("large_late_equal", "large_average"),
    ("large_wsi", "large_average"),
    ("rna", "large_average"),
    ("direct", "large_direct"),
    ("late_equal", "large_late_equal"),
)

# Secondary intervals added after seeing the single large-bag scores. No new predictions.
WHOLE_CONTRASTS = (
    ("first_joint", "whole_joint"),
    ("first_four", "whole_four"),
    ("first_joint", "large_whole"),
    ("large_direct", "large_whole"),
    ("large_late_equal", "large_whole"),
    ("rna", "large_whole"),
)


def stability(head, blocks, mask):
    """No validation outcomes. Freeze the head and the complete direct paths, if present."""
    risks = {
        k: head.predict(blocks[k])[mask, 0] - head.intercept[0]
        for k in ("first", "second", "even", "odd")
    }
    scale = risks["first"].std()
    if scale <= 0:
        raise ValueError("Constant initial risk")
    out = {"initial_sd": float(scale)}
    for prefix, a, b in (("single", "first", "second"), ("pooled", "even", "odd")):
        x, y = risks[a], risks[b]
        value = np.sqrt(np.mean((x - y) ** 2))
        out[prefix + "_rms"] = float(value)
        out[prefix + "_relative"] = float(value / scale)
        out[prefix + "_correlation"] = float(np.corrcoef(x, y)[0, 1])
    return out


def predictions(c, views, stats):
    n = c["train_size"]
    ix = c["indices"]
    t, e = (c[k][:n].numpy() for k in ("time", "event"))
    y = discretize_labels(t, dct_bin_edges(t, e, 4))
    rna = c["rna"].numpy()
    original = (c["mean"].numpy(), c["std"].numpy())
    large = (stats["mean"][ix].numpy(), stats["std"][ix].numpy())
    eligible = stats["count"][ix].numpy() >= 2
    eligible[:n] = False
    if eligible.sum() < 2:
        raise ValueError("Not enough held-out patients with disjoint bags")
    blocks = {
        k: feature_blocks(v.numpy(), rna, *original) for k, v in {**views, "cached": c["four"]}.items()
    }
    extra = {k: feature_blocks(views[k].numpy(), rna, *large) for k in ("whole", "average")}
    z, diagnostic = {}, {}

    def fit(x, w):
        train = {k: a[:n] for k, a in x.items()}
        if w is None:
            return fit_equal_late(train, t, e, y)
        return fit_readout(train, t, e, y, w)

    for name in ("cached", "first", "whole", "average"):
        x = blocks[name]
        for kind, weights in (("four", FOUR), ("joint", COMBINED)):
            head = fit(x, weights)
            z[name + "_" + kind] = head.predict(x)[n:]
            if name == "first":
                diagnostic[kind] = stability(head, blocks, eligible)
    for name, x in extra.items():
        z["large_" + name] = fit(x, COMBINED).predict(x)[n:]
    for prefix, x in (("", blocks["first"]), ("large_", extra["average"])):
        for kind, w in {**MODALITIES, "direct": DIRECT, "late_equal": None}.items():
            if prefix and kind == "rna":
                continue
            z[prefix + kind] = fit(x, w).predict(x)[n:]
    return z, diagnostic


def check_controls(actual, prior):
    for k in ("cached_four", "cached_joint", "rna", "wsi", "direct", "late_equal"):
        ref = prior[k.replace("cached", "geometry")]
        np.testing.assert_allclose(
            [actual[k][s] for s in ("c", "nll")], [ref[s] for s in ("c", "nll")], rtol=0, atol=1e-8
        )


def compare(args, group, fold, order, data, stats, sites, meta, prior):
    tr, va = order
    edges = dct_bin_edges(*(data[k][tr].numpy() for k in ("time", "event")), 4)
    t, e = (data[k][va].numpy() for k in ("time", "event"))
    y = discretize_labels(t, edges)
    scores, risks, losses, diag, z = {}, {}, {}, {}, {}
    ref = None
    for seed in SEEDS:
        tag = f"{group}_{fold}_{seed}"
        src = source_path(args.controls, args.site_root, group, seed, fold)
        p = args.features / (tag + ".pt")
        record = meta["files"][tag]
        if record["baseline"] != checksum(src) or record["features"] != checksum(p):
            raise ValueError("Mismatched derived features")
        c, views = (torch.load(f, map_location="cpu", weights_only=True, mmap=True) for f in (src, p))
        check_source(c, seed, order, data)
        if ref is None:
            ref = c
        check_pair(ref, c)
        if set(views) != set(VIEWS) or any(v.shape != c["four"].shape for v in views.values()):
            raise ValueError("Wrong views")
        if float((views["first"] - c["four"]).square().mean().sqrt()) > 0.005:
            raise ValueError("Wrong first bag")
        z[seed], diag[seed] = predictions(c, views, stats)
        scores[seed], risks[seed] = score(z[seed], (t, e, y))
        check_controls(scores[seed], prior["scores"][str(seed)])
        losses[seed] = patient_losses(z[seed], y, e)
        for k in ("direct", "late_equal", "rna", "wsi", "large_wsi", "large_direct", "large_late_equal"):
            np.testing.assert_array_equal(z[seed][k], z[SEEDS[0]][k])
    ens = {k: ensemble_logits([z[s][k] for s in SEEDS]) for k in z[SEEDS[0]]}
    scores["ensemble"], risks["ensemble"] = score(ens, (t, e, y))
    row = dict(
        fold=fold,
        val_size=len(va),
        val_events=int(e.sum()),
        scores=scores,
        validation_stability=diag,
        stability_n=int((stats["count"][va] >= 2).sum()),
    )
    return row, dict(time=t, event=e, sites=sites[va.numpy()], risks=risks, losses=losses)


def run(args):
    archive = args.archive / "sampled_cohort.pt"
    meta = json.loads((args.features / "manifest.json").read_text())
    path = args.features / "stats.pt"
    if (
        checksum(archive) != CACHE_HASH
        or meta["cache"] != CACHE_HASH
        or checksum(path) != meta["stats"]
        or not matches_text(Path(__file__).with_name("miib_subbags.py"), meta["source"])
        or meta["length"] != LENGTH
        or meta["limit"] != LIMIT
        or len(meta["files"]) != 20
    ):
        raise ValueError("Unverified data or patch selection")
    stats, data = (
        torch.load(f, map_location="cpu", weights_only=True, mmap=True) for f in (path, archive)
    )
    if meta["manifest"] != data["source_hashes"]["manifest"] or not torch.all(
        (stats["count"] >= 1) & (stats["count"] <= LIMIT)
    ):
        raise ValueError("Unexpected bags")
    orders, sites = background(data, args.splits, args.site_root)
    output = dict(
        n_patients=len(sites),
        n_sites=len(set(sites)),
        n_events=int(data["event"].sum()),
        seeds=SEEDS,
        bootstrap_repeats=2000,
        bag_histogram=meta["bag_histogram"],
    )
    for group in COHORTS:
        p = GUIDANCE / ("summary.json" if group == "original" else "site_summary.json")
        prior = json.loads(p.read_text())["folds"]
        rows, preds = [], []
        for fold, order in enumerate(orders[group]):
            row, pred = compare(args, group, fold, order, data, stats, sites, meta, prior[fold])
            print(group, fold, "controls verified", flush=True)
            rows.append(row)
            preds.append(pred)
        if args.whole_intervals:
            output[group] = paired_summaries(rows, preds, WHOLE_CONTRASTS)["mean"]["paired"]
        else:
            summaries = paired_summaries(rows, preds, CONTRASTS)
            output[group] = dict(summaries=summaries, folds=rows)
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    inputs(p)
    p.add_argument("--features", type=Path, required=True)
    p.add_argument(
        "--whole-intervals", action="store_true", help="Only the post hoc whole-bag contrasts"
    )
    args = p.parse_args()
    if args.out.exists():
        p.error("Use a new output path")
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        output = run(args)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(output, f, indent=2, allow_nan=False)
        f.write("\n")
