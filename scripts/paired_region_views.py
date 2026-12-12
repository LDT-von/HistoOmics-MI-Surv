"""Separate additional-region stability from prespecified primary-bag survival evaluation."""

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
from scripts.region_stability import audit, means
from scripts.region_intervals import region_intervals
from scripts.patch_mass_sites import site_decomposition
from scripts.train_guided_blca import matches_text
from scripts.train_region_views import SOURCES, VARIANT


CONTRASTS = (
    ("geometry_joint", "region_joint"),
    ("direct", "region_joint"),
    ("late_equal", "region_joint"),
    ("rna", "region_joint"),
    ("wsi", "region_joint"),
    ("geometry_four", "region_four"),
    ("geometry_head", "region_head"),
    ("geometry_residual", "region_residual"),
    ("direct", "region_four"),
    ("direct", "region_residual"),
)


def verify_candidate(c, q, count):
    n = c["train_size"]
    counts = count[c["indices"]]
    expected = counts[n:] >= 4
    ssl = q["ssl"]
    checks = q["audit"]
    if (
        q["variant"] != VARIANT
        or q["seed"] != c["seed"]
        or q["train_size"] != n
        or not torch.equal(c["indices"], q["indices"])
        or not torch.equal(q["eligible"], expected)
        or q["model_kwargs"] != c["model_kwargs"]
        or q["four"].shape != c["four"].shape
        or ssl["epochs"] != 20
        or ssl["geometry_weight"] != 1.0
        or "prognosis_guidance" in ssl
        or ssl["optimizer_steps"] != c["ssl"]["optimizer_steps"]
        or checks["ssl_batches"] != ssl["optimizer_steps"]
        or checks["geometry_batches"] != checks["ssl_batches"]
        or checks["paired_patients"] != 20 * n
        or checks["train_disjoint"] != int((counts[:n] >= 2).sum())
        or checks["val_audit"] != int(expected.sum())
    ):
        raise ValueError("Mismatched region training or validation cohort")
    for old, new, k in ((c["ssl"]["history"], ssl["history"], 20), (c["history"], q["history"], 15)):
        if [a["epoch"] for a in new] != list(range(1, k + 1)) or [a["batches"] for a in new] != [
            a["batches"] for a in old
        ]:
            raise ValueError("Unmatched training histories")
    for key, ref in (("extra", q), ("reference", c)):
        x = q[key]
        if x.shape != (int(expected.sum()), 2, c["four"].shape[1]) or not torch.isfinite(x).all():
            raise ValueError("Invalid extra views")
        # RNA-only output must agree exactly with the original patient (and both extra views).
        gene = ref["four"][n:][expected].chunk(4, 1)[2]
        torch.testing.assert_close(x.chunk(4, 2)[2], gene[:, None].expand(-1, 2, -1), atol=0, rtol=0)
    if not torch.isfinite(q["four"]).all():
        raise ValueError("Invalid primary features")
    predicted = torch.nn.functional.linear(q["four"][n:], **q["probe_state"])
    torch.testing.assert_close(predicted, q["logits"], atol=1e-5, rtol=1e-5)


def read(path):
    return torch.load(path, map_location="cpu", mmap=True, weights_only=True)


def load_inputs(args):
    archive = args.archive / "sampled_cohort.pt"
    saved = json.loads((args.experiment / "training.json").read_text())
    region = args.experiment / "regions.pt"
    if (
        saved["variant"] != VARIANT
        or saved["schedule_seed"] != 3
        or tuple(saved["seed_order"]) != SEEDS
        or saved["cache_sha256"] != CACHE_HASH
        or checksum(archive) != CACHE_HASH
        or saved["regions"]["result"] != checksum(region)
        or len(saved["files"]) != 20
        or saved["regions"]["key"]["sources"] != saved["source_sha256"]
        or not all(matches_text(Path(__file__).with_name(k), saved["source_sha256"][k]) for k in SOURCES)
    ):
        raise ValueError("Incomplete or mismatched inputs")
    count = read(region)["count"]
    data = read(archive)
    if (
        len(count) != len(data["patients"])
        or not torch.all((count >= 1) & (count <= 16))
        or int((count >= 4).sum()) != saved["regions"]["n_audit"]
        or int((count >= 2).sum()) != saved["regions"]["n_disjoint"]
        or data["source_hashes"]["manifest"] != saved["regions"]["key"]["selection"]
    ):
        raise ValueError("Unexpected patch budget")
    orders, sites = background(data, args.splits, args.site_root)
    return data, sites, orders, saved, count


def read_pairs(args, group, fold, order, saved, data, count):
    pairs = {}
    for seed in SEEDS:
        tag = f"{group}_{fold}_{seed}"
        src = source_path(args.controls, args.site_root, group, seed, fold)
        path = args.experiment / (tag + ".pt")
        rec = saved["files"][tag]
        if (
            rec["baseline"] != checksum(src)
            or rec["result"] != checksum(path)
            or rec["regions"] != saved["regions"]["result"]
            or rec["source"] != saved["source_sha256"]
        ):
            raise ValueError("Wrong baseline, training inputs or saved state")
        c, q = read(src), read(path)
        check_source(c, seed, order, data)
        verify_candidate(c, q, count)
        pairs[seed] = c, q
        check_pair(pairs[SEEDS[0]][0], c)
    return pairs


def stability_fold(pairs, fold, va_sites):
    stats, risks = {}, {}
    for s, (c, q) in pairs.items():
        risks[s], stats[s] = audit(c, q)
    active = pairs[SEEDS[0]][1]["eligible"].numpy()
    output = dict(fold=fold, n=int(active.sum()), measurements=stats)
    arrays = {}
    for kind in ("four", "joint"):
        arrays[kind] = dict(
            sites=va_sites[active],
            baseline=np.stack([risks[s]["geometry"][kind] for s in SEEDS]),
            candidate=np.stack([risks[s]["region"][kind] for s in SEEDS]),
        )
    return output, arrays


def stability_summary(rows, preds):
    out = {str(s): means([r["measurements"][s] for r in rows]) for s in SEEDS}
    out["mean"] = means([r["measurements"][s] for r in rows for s in SEEDS])
    intervals = {}
    for k in ("four", "joint"):
        result = region_intervals([p[k] for p in preds])
        for src, label in (("baseline", "geometry"), ("candidate", "region")):
            np.testing.assert_allclose(
                result[src], out["mean"][label][k]["relative_rms"], rtol=0, atol=1e-10
            )
        intervals[k] = result
    return dict(folds=rows, summaries=out, intervals=intervals, n_audit=sum(r["n"] for r in rows))


def survival_fold(pairs, fold, order, data, va_sites, prior):
    tr, va = order
    edges = dct_bin_edges(*(data[k][tr].numpy() for k in ("time", "event")), 4)
    t, e = (data[k][va].numpy() for k in ("time", "event"))
    y = discretize_labels(t, edges)
    z, geom, scores, risks, losses, checks = {}, {}, {}, {}, {}, {}
    for s, (c, q) in pairs.items():
        z[s], geom[s] = readout_set(
            c, dict(geometry=c["four"], region=q["four"]), dict(geometry=c["logits"], region=q["logits"])
        )
        scores[s], risks[s] = score(z[s], (t, e, y))
        losses[s] = patient_losses(z[s], y, e)
        checks[s] = q["audit"]
        for k in (
            "direct",
            "wsi",
            "rna",
            "late_equal",
            "geometry_four",
            "geometry_joint",
            "geometry_head",
            "geometry_residual",
        ):
            ref = prior["scores"][str(s)][k]
            np.testing.assert_allclose(
                [scores[s][k][v] for v in ("c", "nll")],
                [ref[v] for v in ("c", "nll")],
                atol=1e-8,
                rtol=0,
            )
        for k in ("direct", "rna", "wsi", "late_equal"):
            np.testing.assert_array_equal(z[s][k], z[SEEDS[0]][k])
    ensemble = {k: ensemble_logits([z[s][k] for s in SEEDS]) for k in z[SEEDS[0]]}
    scores["ensemble"], risks["ensemble"] = score(ensemble, (t, e, y))
    return (
        dict(
            fold=fold,
            val_size=len(va),
            val_events=int(e.sum()),
            scores=scores,
            geometry=geom,
            checks=checks,
        ),
        dict(time=t, event=e, sites=va_sites, risks=risks, losses=losses),
    )


def ranking_changes(z):
    """How often do two held-out patients exchange order across two input bags?"""
    if z.ndim != 2 or len(z) < 2 or z.shape[1] != 2 or not np.isfinite(z).all():
        raise ValueError("Expected two risk scores per patient")
    i, j = np.triu_indices(len(z), k=1)
    diff = z[i] - z[j]
    tie = (np.abs(diff) <= 1e-8).any(axis=1)
    flip = (np.signbit(diff[:, 0]) != np.signbit(diff[:, 1])) & ~tie
    return dict(pairs=len(i), flips=int(flip.sum()), ties=int(tie.sum()), fraction=float(flip.mean()))


def paired_order_changes(pairs):
    result = {}
    for s, (c, q) in pairs.items():
        pred, _ = audit(c, q)
        result[s] = {label: {k: ranking_changes(x) for k, x in p.items()} for label, p in pred.items()}
    return result


def run(args):
    data, sites, orders, saved, count = load_inputs(args)
    out = dict(
        n_patients=len(count),
        n_sites=len(set(sites)),
        analysis=args.analysis,
        seeds=SEEDS,
        bootstrap_repeats=2000,
        variant=VARIANT,
    )
    for group in COHORTS:
        rows, preds, changes = [], [], []
        if args.analysis != "stability":
            p = GUIDANCE / ("summary.json" if group == "original" else "site_summary.json")
            prior = json.loads(p.read_text())["folds"]
            out["n_events"] = int(data["event"].sum())
        for fold, order in enumerate(orders[group]):
            pairs = read_pairs(args, group, fold, order, saved, data, count)
            va_sites = sites[order[1].numpy()]
            if args.analysis == "stability":
                row, pred = stability_fold(pairs, fold, va_sites)
            else:
                row, pred = survival_fold(pairs, fold, order, data, va_sites, prior[fold])
                if args.analysis == "sensitivity":
                    changes.append(paired_order_changes(pairs))
            rows.append(row)
            preds.append(pred)
            print(args.analysis, group, fold, "verified", flush=True)
        if args.analysis == "stability":
            out[group] = stability_summary(rows, preds)
            if out[group]["n_audit"] != saved["regions"]["n_audit"]:
                raise ValueError("Incorrect extra-view coverage")
        elif args.analysis == "sensitivity":
            out.pop("bootstrap_repeats", None)
            contrasts = [
                ("geometry_joint", "region_joint"),
                ("geometry_four", "region_four"),
                ("direct", "region_joint"),
                ("late_equal", "region_joint"),
            ]
            out[group] = dict(
                sites=site_decomposition(preds, rows, contrasts),
                changes=changes,
                macro={
                    label: {
                        kind: float(
                            np.mean([r[s][label][kind]["fraction"] for s in SEEDS for r in changes])
                        )
                        for kind in ("joint", "four")
                    }
                    for label in ("geometry", "region")
                },
            )
        else:
            out[group] = dict(folds=rows, summaries=paired_summaries(rows, preds, CONTRASTS))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    inputs(p)
    p.add_argument("--experiment", required=True, type=Path)
    p.add_argument("--analysis", choices=["stability", "survival", "sensitivity"], required=True)
    args = p.parse_args()
    if args.out.exists():
        p.error("Use a new output file")
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        results = run(args)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(results, f, indent=2, allow_nan=False)
        f.write("\n")
