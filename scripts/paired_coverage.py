"""Train-region diversity by inference coverage: an aligned 2x2 experiment on frozen encoders."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from threadpoolctl import threadpool_limits
import torch

from cancer_parity import dct_bin_edges, discretize_labels
from scripts.coverage_features import BROAD, SOURCES, arguments, check_views, references
from scripts.coverage_intervals import coverage_intervals
from scripts.interaction_features import CACHE_HASH, COHORTS, GUIDANCE, SEEDS, checksum
from scripts.multiseed_survival import ensemble_logits, score
from scripts.paired_guided_blca import paired_summaries, patient_losses
from scripts.paired_region_views import read, read_pairs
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

# For each configuration list A / B / C / D, in that order.
CELLS = {
    "joint": ("old_small", "old_large", "new_small", "new_large"),
    "four": ("old_small_four", "old_large_four", "new_small_four", "new_large_four"),
    "uncorrected": ("old_small", "old_whole", "new_small", "new_whole"),
}
COMPARISONS = (
    ("new_small", "new_large"),
    ("old_large", "new_large"),
    ("old_small", "new_large"),
    ("old_small", "new_small"),
    ("old_small", "old_large"),
    ("new_small_four", "new_large_four"),
    ("old_large_four", "new_large_four"),
    ("old_small_four", "new_large_four"),
    ("new_small", "new_whole"),
    ("old_whole", "new_whole"),
    ("new_large", "new_whole"),
    ("matched_old", "matched_new"),
    ("matched_direct", "matched_new"),
    ("matched_late", "matched_new"),
    ("matched_wsi", "matched_new"),
    ("rna", "matched_new"),
    ("matched_old_whole", "matched_new_whole"),
    ("matched_late", "matched_new_whole"),
)
SITE_PAIRS = (
    ("new_small", "new_large"),
    ("old_large", "new_large"),
    ("old_small", "new_large"),
    ("matched_old", "matched_new"),
    ("matched_direct", "matched_new"),
    ("matched_late", "matched_new"),
)
REFERENCES = {
    "old_small": "first_joint",
    "old_small_four": "first_four",
    "old_large": "neutral_joint",
    "old_large_four": "neutral_four",
    "old_whole": "whole_joint",
    "matched_old": "large_neutral",
    "matched_old_whole": "large_whole",
    "rna": "rna",
    "wsi": "wsi",
    "direct": "direct",
    "late": "late_equal",
    "matched_wsi": "large_wsi",
    "matched_direct": "large_direct",
    "matched_late": "large_late_equal",
}
REGION = {"new_small": "region_joint", "new_small_four": "region_four"}


def predictions(c, q, old, new, stats):
    """Fit once per arm on that fold's training patients. Use the same RNA and raw WSI per comparison."""
    n = c["train_size"]
    t, e = (c[k][:n].numpy() for k in ("time", "event"))
    y = discretize_labels(t, dct_bin_edges(t, e, 4))
    ix = c["indices"]
    small = c["mean"].numpy(), c["std"].numpy()
    large = stats["mean"][ix].numpy(), stats["std"][ix].numpy()
    rna = c["rna"].numpy()
    z = {}

    def predict(x, weights):
        tr = {k: v[:n] for k, v in x.items()}
        va = {k: v[n:] for k, v in x.items()}
        head = fit_equal_late(tr, t, e, y) if weights is None else fit_readout(tr, t, e, y, weights)
        return head.predict(va)

    for arm, primary, wide in (("old", c["four"], old), ("new", q["four"], new)):
        if not set(BROAD).issubset(wide):
            raise ValueError("Missing coverage condition")
        # The old archive includes a replayed first bag. The new one checks it during extraction.
        check_views({"first": primary, **wide}, primary, stats["count"][ix])
        for tag, features in (("small", primary), ("large", wide["neutral"]), ("whole", wide["whole"])):
            x = feature_blocks(features.numpy(), rna, *small)
            key = arm + "_" + tag
            z[key] = predict(x, COMBINED)
            if tag != "whole":
                z[key + "_four"] = predict(x, FOUR)
            if tag != "small":
                matched = feature_blocks(features.numpy(), rna, *large)
                z["matched_" + arm + ("_whole" if tag == "whole" else "")] = predict(matched, COMBINED)

    for prefix, pair in (("", small), ("matched_", large)):
        x = feature_blocks(c["four"].numpy(), rna, *pair)
        for key, w in {**MODALITIES, "direct": DIRECT, "late": None}.items():
            if prefix and key == "rna":
                continue
            z[prefix + key] = predict(x, w)
    return z


def check_scores(current, prior, region):
    for mapping, source in ((REFERENCES, prior), (REGION, region)):
        for k, ref in mapping.items():
            np.testing.assert_allclose(
                [current[k][s] for s in ("c", "nll")],
                [source[ref][s] for s in ("c", "nll")],
                atol=1e-8,
                rtol=0,
                err_msg="Control mismatch for " + k,
            )


def get_wide(args, tag, saved, old, meta):
    op = args.mass / (tag + ".pt")
    npth = args.features / (tag + ".pt")
    stage = saved["files"][tag]
    m = meta["files"][tag]
    o = old["files"][tag]
    if (
        m["baseline"] != stage["baseline"]
        or o["baseline"] != m["baseline"]
        or m["candidate"] != stage["result"]
        or checksum(op) != o["features"]
        or checksum(npth) != m["derived"]
    ):
        raise ValueError("Unpaired representations or encoder")
    return read(op), read(npth)


def evaluate_fold(args, group, fold, order, data, sites, saved, count, old, stats, meta, prior, region):
    tr, va = order
    edges = dct_bin_edges(*(data[k][tr].numpy() for k in ("time", "event")), 4)
    t, e = (data[k][va].numpy() for k in ("time", "event"))
    y = discretize_labels(t, edges)
    pairs = read_pairs(args, group, fold, order, saved, data, count)
    scores, risks, losses, z = {}, {}, {}, {}
    for seed in SEEDS:
        key = f"{group}_{fold}_{seed}"
        a, b = get_wide(args, key, saved, old, meta)
        c, q = pairs[seed]
        rec = meta["files"][key]
        if rec["heldout_checks"] != len(va) or not 0 <= rec["max_whole_error"] <= 1e-5:
            raise ValueError("Incomplete held-out whole-bag validation")
        z[seed] = predictions(c, q, a, b, stats)
        scores[seed], risks[seed] = score(z[seed], (t, e, y))
        losses[seed] = patient_losses(z[seed], y, e)
        check_scores(scores[seed], prior["scores"][str(seed)], region["scores"][str(seed)])
        for k in ("direct", "wsi", "rna", "late", "matched_wsi", "matched_direct", "matched_late"):
            np.testing.assert_array_equal(z[seed][k], z[SEEDS[0]][k])
    ensemble = {k: ensemble_logits([z[s][k] for s in SEEDS]) for k in z[SEEDS[0]]}
    scores["ensemble"], risks["ensemble"] = score(ensemble, (t, e, y))
    row = dict(fold=fold, val_size=len(va), val_events=int(e.sum()), scores=scores)
    pred = dict(time=t, event=e, sites=sites[va.numpy()], risks=risks, losses=losses)
    return row, pred


def coverage_effect(preds, summaries, cells):
    a, b, c, d = cells
    folds = []
    for p in preds:
        fold = {k: p[k] for k in ("time", "event", "sites")}
        for key in ("risks", "losses"):
            fold[key] = np.stack([[p[key][s][name] for name in cells] for s in SEEDS])
        folds.append(fold)
    interaction = coverage_intervals(folds)
    for metric, estimate in interaction.items():
        for s, delta in zip(
            ("mean", *map(str, SEEDS)), (estimate["delta"], *estimate["per_seed_delta"]), strict=True
        ):
            m = summaries[s]["macro"]
            expected = (m[d][metric] - m[c][metric]) - (m[b][metric] - m[a][metric])
            np.testing.assert_allclose(delta, expected, rtol=0, atol=1e-11)
    return interaction


def run(args):
    data, sites, orders, saved, count, old, stats = references(args)
    meta = json.loads((args.features / "manifest.json").read_text())
    if (
        meta["cache"] != CACHE_HASH
        or len(meta["files"]) != 20
        or meta["training"] != checksum(args.experiment / "training.json")
        or meta["previous"] != checksum(args.mass / "manifest.json")
        or not all(matches_text(Path(__file__).with_name(k), meta["source"][k]) for k in SOURCES)
    ):
        raise ValueError("Coverage cache identity mismatch")
    mass, regions = (
        json.loads((GUIDANCE.parent / name / "summary.json").read_text())
        for name in ("blca_patch_mass_20261213", "blca_region_views_20261213")
    )
    results = dict(
        n_patients=len(count),
        n_events=int(data["event"].sum()),
        n_sites=len(set(sites)),
        seeds=SEEDS,
        bootstrap_repeats=2000,
        arms=CELLS,
    )
    for group in COHORTS:
        rows, preds = [], []
        for fold, order in enumerate(orders[group]):
            row, pred = evaluate_fold(
                args,
                group,
                fold,
                order,
                data,
                sites,
                saved,
                count,
                old,
                stats,
                meta,
                mass[group]["folds"][fold],
                regions[group]["folds"][fold],
            )
            print(group, fold, "controls verified", flush=True)
            rows.append(row)
            preds.append(pred)
        summaries = paired_summaries(rows, preds, COMPARISONS)
        effects = {k: coverage_effect(preds, summaries, cells) for k, cells in CELLS.items()}
        sensitivity = site_decomposition(preds, rows, SITE_PAIRS)
        results[group] = dict(summaries=summaries, interaction=effects, sites=sensitivity, folds=rows)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    parser.add_argument("--features", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a new output path")
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        output = run(args)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(output, f, indent=2, allow_nan=False)
        f.write("\n")
