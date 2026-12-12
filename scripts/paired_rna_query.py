"""Evaluate matched MIIB models with and without RNA-conditioned patch selection."""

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
from scripts.multiseed_survival import ensemble_logits, readout_set, score
from scripts.paired_guided_blca import paired_summaries, patient_losses
from scripts.paired_pretraining import check_pair
from scripts.train_guided_blca import matches_text
from scripts.train_rna_query import VARIANT
from survival_readout import fit_readout

CONTRASTS = (
    ("geometry_joint", "query_joint"),
    ("direct", "query_joint"),
    ("late_equal", "query_joint"),
    ("wsi", "query_joint"),
    ("rna", "query_joint"),
    ("geometry_four", "query_four"),
    ("geometry_head", "query_head"),
    ("geometry_residual", "query_residual"),
    ("geometry_synergy", "query_synergy"),
    ("off_joint", "query_joint"),
    ("off_four", "query_four"),
    ("off_synergy", "query_synergy"),
)


def check_candidate(c, q):
    n = c["train_size"]
    ssl = q["ssl"]
    if (
        q["variant"] != VARIANT
        or q["seed"] != c["seed"]
        or q["model_kwargs"] != c["model_kwargs"]
        or not torch.equal(q["indices"], c["indices"])
        or q["train_size"] != n
        or q["four"].shape != c["four"].shape
        or q["unconditioned_synergy"].shape != c["four"].chunk(4, 1)[3].shape
        or ssl["epochs"] != 20
        or ssl["geometry_weight"] != 1.0
        or "prognosis_guidance" in ssl
        or ssl["optimizer_steps"] != c["ssl"]["optimizer_steps"]
    ):
        raise ValueError("Wrong model, schedule or patient order")
    for old, new, epochs in (
        (c["history"], q["history"], 15),
        (c["ssl"]["history"], ssl["history"], 20),
    ):
        if [a["epoch"] for a in new] != list(range(1, epochs + 1)) or [a["batches"] for a in new] != [
            b["batches"] for b in old
        ]:
            raise ValueError("Unmatched training schedule")
    for k in ("four", "unconditioned_synergy", "logits"):
        if not torch.isfinite(q[k]).all():
            raise ValueError("Nonfinite features")
    probe = torch.nn.functional.linear(q["four"][n:], **q["probe_state"])
    torch.testing.assert_close(probe, q["logits"], atol=1e-5, rtol=1e-5)


def load_inputs(args):
    path = args.archive / "sampled_cohort.pt"
    meta = json.loads((args.experiment / "training.json").read_text())
    files = ("train_rna_query.py", "rna_query.py")
    if (
        checksum(path) != CACHE_HASH
        or meta["cache_sha256"] != CACHE_HASH
        or meta["variant"] != VARIANT
        or tuple(meta["seed_order"]) != SEEDS
        or len(meta["files"]) != 20
        or not all(matches_text(Path(__file__).with_name(k), meta["source_sha256"][k]) for k in files)
    ):
        raise ValueError("Wrong data, training code or experiment")
    data = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
    orders, sites = background(data, args.splits, args.site_root)
    return data, orders, sites, meta


def load_pair(args, group, fold, seed, meta, data, order):
    name = f"{group}_{fold}_{seed}"
    record = meta["files"][name]
    src = source_path(args.controls, args.site_root, group, seed, fold)
    result = args.experiment / (name + ".pt")
    if (
        checksum(src) != record["baseline"]
        or checksum(result) != record["result"]
        or record["source"] != meta["source_sha256"]
    ):
        raise ValueError("Unverified source or candidate")
    c, q = (torch.load(p, map_location="cpu", weights_only=True, mmap=True) for p in (src, result))
    check_source(c, seed, order, data)
    check_candidate(c, q)
    return c, q


def evaluate_pair(c, q):
    n = c["train_size"]
    t, e = (c[k].numpy()[:n] for k in ("time", "event"))
    y = discretize_labels(t, dct_bin_edges(t, e, 4))
    off = torch.cat((*q["four"].chunk(4, dim=1)[:3], q["unconditioned_synergy"]), dim=1)
    four = dict(geometry=c["four"], query=q["four"], off=off)
    z, diagnostics = readout_set(c, four, dict(geometry=c["logits"], query=q["logits"]))
    for k, x in four.items():
        synergy = x.chunk(4, dim=1)[3].numpy()
        h = fit_readout({"synergy": synergy[:n]}, t, e, y, {"synergy": 1.0})
        z[k + "_synergy"] = h.predict({"synergy": synergy[n:]})
    return z, diagnostics


def check_scores(scores, reference):
    for k in (
        "wsi",
        "rna",
        "direct",
        "late_equal",
        "geometry_four",
        "geometry_joint",
        "geometry_residual",
        "geometry_head",
        "geometry_synergy",
    ):
        name = "branch_geometry_synergy" if k == "geometry_synergy" else k
        if name == "branch_geometry_synergy" and name not in reference:
            continue
        np.testing.assert_allclose(
            [scores[k][s] for s in ("c", "nll")],
            [reference[name][s] for s in ("c", "nll")],
            atol=1e-8,
            rtol=0,
        )


def compare(args, group, fold, order, data, sites, meta, prior):
    tr, va = order
    edges = dct_bin_edges(*(data[k][tr].numpy() for k in ("time", "event")), 4)
    t, e = (data[k][va].numpy() for k in ("time", "event"))
    y = discretize_labels(t, edges)
    scores, risks, losses, z, geom = {}, {}, {}, {}, {}
    reference = None
    for seed in SEEDS:
        c, q = load_pair(args, group, fold, seed, meta, data, order)
        if reference is None:
            reference = c
        check_pair(reference, c)
        z[seed], geom[seed] = evaluate_pair(c, q)
        scores[seed], risks[seed] = score(z[seed], (t, e, y))
        check_scores(scores[seed], prior["scores"][str(seed)])
        for key in ("wsi", "rna", "direct", "late_equal"):
            np.testing.assert_array_equal(z[seed][key], z[SEEDS[0]][key])
        losses[seed] = patient_losses(z[seed], y, e)
    ens = {k: ensemble_logits([z[s][k] for s in SEEDS]) for k in z[SEEDS[0]]}
    scores["ensemble"], risks["ensemble"] = score(ens, (t, e, y))
    summary = dict(fold=fold, val_size=len(va), val_events=int(e.sum()), scores=scores, geometry=geom)
    pred = dict(time=t, event=e, sites=sites[va.numpy()], risks=risks, losses=losses)
    return summary, pred


def run(args):
    data, orders, sites, meta = load_inputs(args)
    results = dict(
        n_patients=len(sites),
        n_events=int(data["event"].sum()),
        n_sites=len(set(sites)),
        seeds=SEEDS,
        variant=VARIANT,
        bootstrap_repeats=2000,
    )
    for group in COHORTS:
        p = GUIDANCE / ("summary.json" if group == "original" else "site_summary.json")
        prior = json.loads(p.read_text())["folds"]
        rows, preds = [], []
        for fold, order in enumerate(orders[group]):
            row, pred = compare(args, group, fold, order, data, sites, meta, prior[fold])
            print(group, fold, "controls verified", flush=True)
            rows.append(row)
            preds.append(pred)
        results[group] = dict(summaries=paired_summaries(rows, preds, CONTRASTS), folds=rows)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    inputs(p)
    p.add_argument("--experiment", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        p.error("Use a new output path")
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        output = run(args)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(output, f, indent=2, allow_nan=False)
        f.write("\n")
