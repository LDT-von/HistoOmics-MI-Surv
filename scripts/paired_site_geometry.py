"""Evaluate freshly trained MIIB encoders across held-out BLCA tissue source sites."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from cancer_parity import dct_bin_edges, discretize_labels
from scripts.multiseed_survival import check_cache, ensemble_logits, readout_set, score
from scripts.paired_guided_blca import SEEDS, patient_losses, paired_summaries
from scripts.paired_pretraining import check_pair
from scripts.site_geometry_queue import patient_sites, site_reference, verify_splits
from scripts.site_projection import remove_means
from scripts.site_survival import CACHE_HASH
from scripts.train_guided_blca import REFERENCE, check_inputs, checksum, matches_text
from survival_readout import COMBINED, DIRECT, feature_blocks, fit_readout

CONTRASTS = (
    ("direct", "geometry_joint"),
    ("late_equal", "geometry_joint"),
    ("rna", "geometry_joint"),
    ("wsi", "geometry_joint"),
    ("direct", "geometry_four"),
    ("direct", "geometry_residual"),
    ("projected_direct", "geometry_joint"),
    ("projected_direct", "projected_joint"),
    ("geometry_joint", "projected_joint"),
    ("direct", "projected_direct"),
    ("direct", "projected_joint"),
    ("late_equal", "projected_joint"),
)


def projected_models(c, t, e, sites):
    n = len(t)
    if len(e) != n or len(sites) != n or c["train_size"] != n:
        raise ValueError("Expected outer training sites and outcomes")
    blocks = feature_blocks(*(c[k].numpy() for k in ("four", "rna", "mean", "std")))
    for k in ("mean", "std"):
        blocks[k], _ = remove_means(blocks[k], sites)
    train = {k: x[:n] for k, x in blocks.items()}
    y = discretize_labels(t, dct_bin_edges(t, e, 4))
    out = {}
    for name, weights in [("direct", DIRECT), ("joint", COMBINED)]:
        model = fit_readout(train, t, e, y, weights)
        out["projected_" + name] = model.predict(blocks)[n:]
    return out


def check_baselines(scores, ordinary, projected):
    for name in ("direct", "late_equal", "wsi", "rna", "projected_direct"):
        ref = (
            projected["scores"]["direct_projected"]
            if name == "projected_direct"
            else ordinary["scores"][name]
        )
        np.testing.assert_allclose(
            [scores[name][k] for k in ("c", "nll")], [ref[k] for k in ("c", "nll")], rtol=0, atol=1e-8
        )


def fold_results(root, data, sites, order, i, ordinary, projected):
    tr, va = order
    train_sites = sites[tr.numpy()]
    held = sites[va.numpy()]
    if np.intersect1d(train_sites, held).size:
        raise ValueError("Not a disjoint fold")
    tt, et = (data[k][tr].numpy() for k in ("time", "event"))
    t, e = (data[k][va].numpy() for k in ("time", "event"))
    if any(
        row["fold"] != i or row["val_size"] != len(va) or row["val_events"] != e.sum()
        for row in (ordinary, projected)
    ):
        raise ValueError("Different site partition")
    y = discretize_labels(t, dct_bin_edges(tt, et, 4))
    z, stats, scores, risks, losses = {}, {}, {}, {}, {}
    reference = None
    for seed in SEEDS:
        path = root / "runs" / f"geometry20_s{seed}" / f"fold_{i}.pt"
        c = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
        check_cache(c, seed, 1.0, order, data)
        if (
            "prognosis_guidance" in c["ssl"]
            or c["ssl"]["geometry_weight"] != 1.0
            or len(c["ssl"]["history"]) != 20
        ):
            raise ValueError("Wrong site-held encoder protocol")
        if reference is None:
            reference = c
        check_pair(reference, c)
        z[seed], stats[seed] = readout_set(c, {"geometry": c["four"]}, {"geometry": c["logits"]})
        z[seed].update(projected_models(c, tt, et, train_sites))
        scores[seed], risks[seed] = score(z[seed], (t, e, y))
        losses[seed] = patient_losses(z[seed], y, e)
        check_baselines(scores[seed], ordinary, projected)
        for key in ("direct", "wsi", "rna", "late_equal", "projected_direct"):
            np.testing.assert_array_equal(z[seed][key], z[SEEDS[0]][key])
    ensemble = {k: ensemble_logits([z[s][k] for s in SEEDS]) for k in z[SEEDS[0]]}
    scores["ensemble"], risks["ensemble"] = score(ensemble, (t, e, y))
    return dict(
        fold=i,
        val_size=len(va),
        val_events=int(e.sum()),
        n_train_sites=len(set(train_sites)),
        n_validation_sites=len(set(held)),
        overlap=0,
        geometry=stats,
        scores=scores,
    ), dict(time=t, event=e, sites=held, risks=risks, losses=losses)


def run(root, archive):
    source = archive / "sampled_cohort.pt"
    splits = root / "splits"
    saved = json.loads((root / "runs" / "training.json").read_text())
    if (
        checksum(source) != CACHE_HASH
        or saved["cache_sha256"] != CACHE_HASH
        or not matches_text(REFERENCE, saved["reference_sha256"])
        or saved["input_sha256"] != site_reference(splits)["sha256"]
        or saved["supervised"]
        or saved["ssl_epochs"] != 20
        or saved["probe_epochs"] != 15
        or tuple(saved["seeds"]) != SEEDS
        or saved["schedule_seed"] != 3
        or saved["geometry_weight"] != 1
        or saved["guidance_weight"] != 0
    ):
        raise ValueError("Unexpected input or site training protocol")
    check_inputs(splits, saved["input_sha256"])
    data = torch.load(source, weights_only=True, map_location="cpu", mmap=True)
    ids, sites = patient_sites(data)
    orders = verify_splits(data, splits)
    ordinary, projected = [
        json.loads((REFERENCE.parent / file).read_text())["disjoint"]["folds"]
        for file in ("site.json", "site_projection.json")
    ]
    rows, preds = [], []
    for i, order in enumerate(orders):
        row, pred = fold_results(root, data, sites, order, i, ordinary[i], projected[i])
        rows.append(row)
        preds.append(pred)
        print("Checked site-disjoint fold", i, flush=True)
    return dict(
        n_patients=len(ids),
        n_events=int(data["event"].sum()),
        n_sites=len(set(sites)),
        seeds=SEEDS,
        bootstrap_repeats=2000,
        folds=rows,
        summaries=paired_summaries(rows, preds, CONTRASTS),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("../dss_crossfold_20261206"))
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a new output path")
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        result = run(args.experiment, args.archive)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(result["summaries"]["mean"]["macro"])
