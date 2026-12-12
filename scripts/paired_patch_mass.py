"""Quantify coverage and key-count effects with the original frozen or refitted Cox coefficients."""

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
from scripts.multiseed_survival import ensemble_logits, score
from scripts.paired_guided_blca import paired_summaries, patient_losses
from scripts.paired_pretraining import check_pair
from scripts.patch_mass_features import ARMS, SOURCE_FILES
from scripts.patch_mass_sites import site_decomposition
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


PATHS = (
    ("first", "neutral"),
    ("neutral", "whole"),
    ("first", "repeat"),
    ("repeat", "whole"),
    ("first", "whole"),
)
CONTRASTS = (
    *((a + "_" + kind, b + "_" + kind) for a, b in PATHS for kind in ("joint", "four")),
    *(
        (a + "_joint", "fixed_" + b + "_joint")
        if a == "first"
        else ("fixed_" + a + "_joint", "fixed_" + b + "_joint")
        for a, b in PATHS
    ),
    ("direct", "neutral_joint"),
    ("late_equal", "neutral_joint"),
    ("rna", "neutral_joint"),
    ("wsi", "neutral_joint"),
    ("large_direct", "large_neutral"),
    ("large_late_equal", "large_neutral"),
    ("large_neutral", "large_whole"),
)
BAG_REPORT = GUIDANCE.parent / "blca_bagging_20261213" / "summary.json"


def risk_shifts(values):
    """Unaltered training head, validation inputs only. Log hazards share one risk across time bins."""
    sd = np.std(values["first"])
    if not sd > 0:
        raise ValueError("Initial risk must vary")
    out = {}
    for a, b in PATHS:
        shift = values[b] - values[a]
        rms = np.sqrt(np.mean(shift**2))
        out[b + "_minus_" + a] = dict(
            mean=float(shift.mean()),
            sd=float(shift.std()),
            rms=float(rms),
            relative_rms=float(rms / sd),
            correlation=float(np.corrcoef(values[a], values[b])[0, 1]),
        )
    return out


def predictions(c, views, stats):
    n = c["train_size"]
    ix = c["indices"]
    t, e = (c[k][:n].numpy() for k in ("time", "event"))
    y = discretize_labels(t, dct_bin_edges(t, e, 4))
    if set(views) != set(ARMS) or any(v.shape != c["four"].shape for v in views.values()):
        raise ValueError("Incomplete count-by-coverage design")
    if any(not torch.equal(v.chunk(4, 1)[2], c["four"].chunk(4, 1)[2]) for v in views.values()):
        raise ValueError("RNA-only branch changed")
    rna = c["rna"].numpy()
    small = (c["mean"].numpy(), c["std"].numpy())
    large = (stats["mean"][ix].numpy(), stats["std"][ix].numpy())
    blocks = {k: feature_blocks(v.numpy(), rna, *small) for k, v in views.items()}
    z, diagnostic = {}, {}

    def fit(x, w):
        train = {k: v[:n] for k, v in x.items()}
        if w is None:
            return fit_equal_late(train, t, e, y)
        return fit_readout(train, t, e, y, w)

    def predict(head, x):
        return head.predict({k: v[n:] for k, v in x.items()})

    for kind, weights in (("joint", COMBINED), ("four", FOUR)):
        base = fit(blocks["first"], weights)
        frozen = {}
        for arm in ARMS:
            x = blocks[arm]
            title = arm + "_" + kind
            fixed = predict(base, x)
            frozen[arm] = fixed[:, 0] - base.intercept[0]
            if arm == "first":
                z[title] = fixed
            else:
                z["fixed_" + title] = fixed
                z[title] = predict(fit(x, weights), x)
        for name, values in risk_shifts(frozen).items():
            diagnostic[kind + "_" + name] = values
    for arm in ("neutral", "whole"):
        x = feature_blocks(views[arm].numpy(), rna, *large)
        z["large_" + arm] = predict(fit(x, COMBINED), x)
    for prefix, x in (
        ("", blocks["first"]),
        ("large_", feature_blocks(views["whole"].numpy(), rna, *large)),
    ):
        for name, w in {**MODALITIES, "direct": DIRECT, "late_equal": None}.items():
            if prefix and name == "rna":
                continue
            z[prefix + name] = predict(fit(x, w), x)
    return z, diagnostic


def check_prior(current, prior):
    for k in (
        "direct",
        "late_equal",
        "wsi",
        "rna",
        "large_wsi",
        "large_direct",
        "large_late_equal",
        "first_four",
        "first_joint",
        "whole_four",
        "whole_joint",
        "large_whole",
    ):
        # A uses single-bag execution, like the original cached CLS. The earlier
        # "first" was batched with up to 15 other bags and differs in BF16 rounding.
        key = k.replace("first_", "cached_")
        np.testing.assert_allclose(
            [current[k][s] for s in ("c", "nll")],
            [prior[key][s] for s in ("c", "nll")],
            atol=1e-8,
            rtol=0,
            err_msg="Prior control mismatch for " + k,
        )


def fold_result(args, group, fold, order, data, sites, meta, stats, prior):
    tr, va = order
    edges = dct_bin_edges(*(data[k][tr].numpy() for k in ("time", "event")), 4)
    t, e = (data[k][va].numpy() for k in ("time", "event"))
    y = discretize_labels(t, edges)
    z, risks, losses, scores, diagnostics = {}, {}, {}, {}, {}
    reference = None
    for seed in SEEDS:
        tag = f"{group}_{fold}_{seed}"
        path = args.features / (tag + ".pt")
        src = source_path(args.controls, args.site_root, group, seed, fold)
        rec = meta["files"][tag]
        if checksum(src) != rec["baseline"] or checksum(path) != rec["features"]:
            raise ValueError("Mismatched representation or checkpoint")
        c, views = (torch.load(f, map_location="cpu", mmap=True, weights_only=True) for f in (src, path))
        check_source(c, seed, order, data)
        if reference is None:
            reference = c
        check_pair(reference, c)
        z[seed], diagnostics[seed] = predictions(c, views, stats)
        scores[seed], risks[seed] = score(z[seed], (t, e, y))
        losses[seed] = patient_losses(z[seed], y, e)
        check_prior(scores[seed], prior["scores"][str(seed)])
        for k in ("wsi", "rna", "direct", "late_equal", "large_direct", "large_late_equal", "large_wsi"):
            np.testing.assert_array_equal(z[seed][k], z[SEEDS[0]][k])
    ensemble = {k: ensemble_logits([z[s][k] for s in SEEDS]) for k in z[SEEDS[0]]}
    scores["ensemble"], risks["ensemble"] = score(ensemble, (t, e, y))
    row = dict(
        fold=fold,
        val_size=len(va),
        val_events=int(e.sum()),
        scores=scores,
        validation_stability=diagnostics,
    )
    pred = dict(time=t, event=e, sites=sites[va.numpy()], risks=risks, losses=losses)
    return row, pred


def run(args):
    source = args.archive / "sampled_cohort.pt"
    meta = json.loads((args.features / "manifest.json").read_text())
    bags = args.bags / "manifest.json"
    info = json.loads(bags.read_text())
    if (
        checksum(source) != CACHE_HASH
        or meta["cache"] != CACHE_HASH
        or meta["bags"] != checksum(bags)
        or checksum(args.bags / "stats.pt") != info["stats"]
        or info["cache"] != CACHE_HASH
        or len(meta["files"]) != 20
        or not all(matches_text(Path(__file__).with_name(k), meta["source"][k]) for k in SOURCE_FILES)
    ):
        raise ValueError("Mismatched cohort, bag source or feature code")
    data, stats = (
        torch.load(p, map_location="cpu", mmap=True, weights_only=True)
        for p in (source, args.bags / "stats.pt")
    )
    prior = json.loads(BAG_REPORT.read_text())
    orders, sites = background(data, args.splits, args.site_root)
    out = dict(
        n_patients=len(sites),
        n_sites=len(set(sites)),
        n_events=int(data["event"].sum()),
        seeds=SEEDS,
        bag_histogram=info["bag_histogram"],
        bootstrap_repeats=2000,
    )
    for group in COHORTS:
        rows, preds = [], []
        for fold, order in enumerate(orders[group]):
            row, pred = fold_result(
                args, group, fold, order, data, sites, meta, stats, prior[group]["folds"][fold]
            )
            rows.append(row)
            preds.append(pred)
            print(group, fold, "controls verified", flush=True)
        if args.site_diagnostic:
            contrasts = [(a + "_joint", b + "_joint") for a, b in PATHS]
            contrasts.extend([("large_direct", "large_neutral"), ("large_late_equal", "large_neutral")])
            out[group] = site_decomposition(preds, rows, contrasts)
            continue
        summaries = paired_summaries(rows, preds, CONTRASTS)
        mass = {}
        records = [m["validation_mass"] for k, m in meta["files"].items() if k.startswith(group + "_")]
        if len(records) != 10:
            raise ValueError("Expected five folds and two seeds")
        for branch in records[0]:
            mass[branch] = {
                arm: {
                    k: np.mean([m[branch][arm][k] for m in records], axis=0).tolist()
                    for k in ("mean", "both_modalities_above_1pct")
                }
                for arm in ARMS
            }
        out[group] = dict(summaries=summaries, folds=rows, validation_mass=mass)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    inputs(p)
    p.add_argument("--bags", type=Path, required=True)
    p.add_argument("--features", type=Path, required=True)
    p.add_argument("--site-diagnostic", action="store_true", help="Only the post hoc site diagnostics")
    args = p.parse_args()
    if args.out.exists():
        p.error("Use a new output path")
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        output = run(args)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(output, f, indent=2, allow_nan=False)
        f.write("\n")
