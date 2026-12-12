"""Paired DSS guidance experiment on original BLCA folds. Export only aggregate diagnostics."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from threadpoolctl import threadpool_limits
import torch

from cancer_parity import dct_bin_edges, discrete_nll, discretize_labels
from comparison_miib import PROBE_FEATURES
from scripts.local_dss_cache import indices
from scripts.multiseed_survival import (
    check_cache,
    ensemble_logits,
    readout_set,
    score,
    summarize,
)
from scripts.paired_pretraining import check_pair
from scripts.site_survival import CACHE_HASH, clustered_summary, pair_matrices
from scripts.train_guided_blca import REFERENCE, check_inputs, checksum, matches_text
from survival_readout import CLS, COMBINED, feature_blocks, fit_readout

SEEDS = (13, 29)
SETTINGS = {
    "original": ("dss", 0.0, False),
    "geometry": ("geometry", 1.0, False),
    "guided": ("guided", 1.0, True),
}
CONTRASTS = (
    ("geometry_joint", "guided_joint"),
    ("direct", "guided_joint"),
    ("late_equal", "guided_joint"),
    ("rna", "guided_joint"),
    ("wsi", "guided_joint"),
    ("original_joint", "guided_joint"),
    ("geometry_four", "guided_four"),
    ("geometry_head", "guided_head"),
    ("geometry_residual", "guided_residual"),
    ("direct", "guided_residual"),
    ("direct", "guided_four"),
    ("geometry_joint", "swap_synergy"),
    ("geometry_joint", "swap_other"),
    ("swap_synergy", "guided_joint"),
    ("swap_other", "guided_joint"),
    *((f"branch_geometry_{k}", f"branch_guided_{k}") for k in CLS),
)


def gradient_diagnostics(ssl):
    """Check the weighting and route, including the first nonzero encoder update."""
    info = ssl["prognosis_guidance"]
    if (
        info["weight"] != 0.1
        or tuple(info["feature_order"]) != tuple(PROBE_FEATURES)
        or ssl["geometry_weight"] != 1.0
        or ssl["epochs"] != 20
    ):
        raise ValueError("Incorrect auxiliary or representation settings")
    history = ssl["history"]
    if [x["epoch"] for x in history] != list(range(1, 21)):
        raise ValueError("Incomplete training history")
    steps = np.cumsum([x["batches"] for x in history])
    if np.any(np.diff(np.r_[0, steps]) < 2) or ssl["optimizer_steps"] != steps[-1]:
        raise ValueError("Invalid optimizer steps")
    for r in history:
        expected = r["loss"] + r["geometry_loss"] + 0.1 * r["auxiliary_dss_nll"]
        if (
            not np.isfinite(expected)
            or abs(expected - r["combined_loss"]) > 1e-10
            or not np.isfinite(r["combined_loss"])
        ):
            raise ValueError("Inconsistent training objective")
    checks = info["gradient_checks"]
    if [(r["epoch"], r["optimizer_step"]) for r in checks] != [
        (1, 2),
        (10, steps[8] + 1),
        (20, steps[18] + 1),
    ]:
        raise ValueError("Missing gradient checkpoint")
    for r in checks:
        for k in ("fusion_cls", "synergy_cls"):
            a, b = [r["norms"][loss][k] for loss in ("weighted_dss", "miib")]
            ratio = r["weighted_dss_over_miib"][k]
            if not (
                a > 0
                and b > 0
                and np.isfinite([a, b]).all()
                and ratio is not None
                and np.isclose(a / b, ratio)
            ):
                raise ValueError("Invalid gradient or ratio")
    return dict(
        auxiliary_train_nll=[r["auxiliary_dss_nll"] for r in history],
        geometry_loss=[r["geometry_loss"] for r in history],
        gradients=checks,
    )


def load_conditions(root, experiment, raw, order, fold, seed, reference):
    caches = {}
    for key, (prefix, weight, guided) in SETTINGS.items():
        path = (experiment if guided else root) / f"{prefix}20_s{seed}" / f"fold_{fold}.pt"
        c = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
        check_cache(c, seed, weight, order, raw, guided=guided)
        if ("prognosis_guidance" in c["ssl"]) != guided or c["ssl"].get(
            "geometry_weight", 0.0
        ) != weight:
            raise ValueError("Metadata does not match the reported arm")
        check_pair(c if reference is None else reference, c)
        if reference is None:
            reference = c
        if c["model_kwargs"] != reference["model_kwargs"]:
            raise ValueError("Model shapes differ")
        caches[key] = c
    if [x["batches"] for x in caches["geometry"]["ssl"]["history"]] != [
        x["batches"] for x in caches["guided"]["ssl"]["history"]
    ]:
        raise ValueError("Different update schedule")
    return caches, reference


def confirm_prior(scores, prior):
    """Cross-check regenerated controls against the previous committed per-fold scores."""
    for key, item in scores.items():
        if key.startswith("guided_"):
            continue
        old = key.replace("original_", "old_").replace("geometry_", "new_")
        np.testing.assert_allclose(
            [item["c"], item["nll"]], [prior[old]["c"], prior[old]["nll"]], rtol=0, atol=1e-8
        )


def branch_diagnostics(caches, t, e, y):
    """Ablate matched block sets, without using any held-out outcome."""
    n = len(t)
    blocks, training, val = {}, {}, {}
    for key in ("geometry", "guided"):
        c = caches[key]
        blocks[key] = feature_blocks(*(c[k].numpy() for k in ("four", "rna", "mean", "std")))
        training[key] = {}
        for name in CLS:
            b = blocks[key][name]
            model = fit_readout({name: b[:n]}, t, e, y, {name: 1.0})
            z = model.predict({name: b})
            val[f"branch_{key}_{name}"] = z[n:]
            train = score({"head": z[:n]}, (t, e, y))[0]["head"]
            training[key][f"{name}_train_c"] = train["c"]
            training[key][f"{name}_train_nll"] = train["nll"]
    for name, changed in [("swap_synergy", {"synergy"}), ("swap_other", set(CLS) - {"synergy"})]:
        mixed = {k: blocks["guided" if k in changed else "geometry"][k] for k in COMBINED}
        model = fit_readout({k: a[:n] for k, a in mixed.items()}, t, e, y, COMBINED)
        val[name] = model.predict(mixed)[n:]
    return val, training


def patient_losses(logits, y, e):
    return {
        k: discrete_nll(
            torch.as_tensor(a),
            torch.as_tensor(y),
            torch.as_tensor(1 - e),
            alpha=0.5,
            reduction="none",
        ).numpy()
        for k, a in logits.items()
    }


def fold_results(root, experiment, raw, sites, order, fold, prior):
    tr, va = order
    tt, et = (raw[k][tr].numpy() for k in ("time", "event"))
    t, e = (raw[k][va].numpy() for k in ("time", "event"))
    edges = dct_bin_edges(tt, et, 4)
    yt = discretize_labels(tt, edges)
    y = discretize_labels(t, edges)
    outcomes = t, e, y
    z, stats, diagnostics, scores, risks, losses = {}, {}, {}, {}, {}, {}
    reference = None
    for seed in SEEDS:
        caches, reference = load_conditions(root, experiment, raw, order, fold, seed, reference)
        diagnostics[seed] = gradient_diagnostics(caches["guided"]["ssl"])
        z[seed], stats[seed] = readout_set(
            reference,
            {k: c["four"] for k, c in caches.items()},
            {k: c["logits"] for k, c in caches.items()},
        )
        confirm_prior(score(z[seed], outcomes)[0], prior["scores"][str(seed)])
        branch_z, training = branch_diagnostics(caches, tt, et, yt)
        z[seed].update(branch_z)
        for name, measures in training.items():
            stats[seed][name].update(measures)
        scores[seed], risks[seed] = score(z[seed], outcomes)
        for key, c in caches.items():
            head = score({"head": c["train_logits"]}, (tt, et, yt))[0]["head"]
            stats[seed][key].update(head_train_c=head["c"], head_train_nll=head["nll"])
        for k in ["direct", "late_equal", "wsi", "rna"]:
            np.testing.assert_array_equal(z[seed][k], z[SEEDS[0]][k])
        losses[seed] = patient_losses(z[seed], y, e)
    ensemble = {k: ensemble_logits([z[s][k] for s in SEEDS]) for k in z[SEEDS[0]]}
    scores["ensemble"], risks["ensemble"] = score(ensemble, outcomes)
    return dict(
        fold=fold,
        val_size=len(va),
        val_events=int(e.sum()),
        scores=scores,
        geometry=stats,
        training_diagnostics=diagnostics,
    ), dict(time=t, event=e, sites=sites[va.numpy()], risks=risks, losses=losses)


def site_comparisons(predictions, group, contrasts=CONTRASTS):
    """Share site multiplicities across training seeds, folds and all prediction arms."""
    matrices = []
    for p in predictions:
        per_seed = [pair_matrices(p["time"], p["event"], p["sites"], p["risks"][s]) for s in group]
        matrices.append({k: np.mean([m[k] for m in per_seed], axis=0) for k in per_seed[0]})
    n_sites = int(max(p["sites"].max() for p in predictions)) + 1
    results = {}
    for a, b in contrasts:
        folds = [{k: m[k] for k in ("count", a, b)} for m in matrices]
        results[b + "_minus_" + a] = clustered_summary(folds, n_sites, baseline=a)[b]
    return results


def nll_interval(predictions, a, b, *, repeats=2000):
    """Averaging matched losses before resampling preserves each patient's seed replicates."""
    rng = np.random.default_rng(3)
    differences = []
    for p in predictions:
        vals = np.mean([p["losses"][s][b].astype(float) - p["losses"][s][a] for s in SEEDS], axis=0)
        if not np.isfinite(vals).all():
            raise ValueError("Nonfinite validation NLL")
        differences.append(vals)
    boot = [
        rng.multinomial(len(v), np.full(len(v), 1 / len(v)), size=repeats) @ v / len(v)
        for v in differences
    ]
    return dict(
        delta=float(np.mean([np.mean(v) for v in differences])),
        interval=np.quantile(np.mean(boot, axis=0), [0.025, 0.975]).tolist(),
    )


def training_summary(rows):
    records = [r["training_diagnostics"][s] for r in rows for s in SEEDS]
    stats = dict(
        mean_auxiliary_train_nll=np.mean([r["auxiliary_train_nll"] for r in records], axis=0).tolist(),
        mean_geometry_loss=np.mean([r["geometry_loss"] for r in records], axis=0).tolist(),
    )
    stats["median_weighted_dss_over_miib"] = {
        branch: np.median(
            [[c["weighted_dss_over_miib"][branch] for c in r["gradients"]] for r in records], axis=0
        ).tolist()
        for branch in ("fusion_cls", "synergy_cls")
    }
    return stats


def paired_summaries(rows, preds, contrasts):
    summaries = {str(s): summarize(rows, preds, (s,), contrasts=contrasts) for s in (*SEEDS, "ensemble")}
    mean = summaries["mean"] = summarize(rows, preds, SEEDS, contrasts=contrasts)
    site = site_comparisons(preds, SEEDS, contrasts=contrasts)
    for a, b in contrasts:
        key = b + "_minus_" + a
        pair = mean["paired"][key]
        pair["site_bootstrap"] = site[key]
        pair["patient_nll_bootstrap"] = nll_interval(preds, a, b)
        np.testing.assert_allclose(pair["delta"], site[key]["delta"], atol=1e-12)
        np.testing.assert_allclose(pair["delta_nll"], pair["patient_nll_bootstrap"]["delta"], atol=2e-7)
    return summaries


def run(root, experiment, archive, splits):
    saved = json.loads((experiment / "training.json").read_text())
    source = archive / "sampled_cohort.pt"
    if (
        checksum(source) != CACHE_HASH
        or saved["cache_sha256"] != CACHE_HASH
        or not matches_text(REFERENCE, saved["reference_sha256"])
        or saved["input_sha256"] != json.loads(REFERENCE.read_text())["sha256"]
        or not saved["supervised"]
        or saved["ssl_epochs"] != 20
        or saved["probe_epochs"] != 15
        or tuple(saved["seeds"]) != SEEDS
        or saved["schedule_seed"] != 3
        or saved["geometry_weight"] != 1
        or saved["guidance_weight"] != 0.1
    ):
        raise ValueError("Unexpected development data or experiment")
    check_inputs(splits, json.loads(REFERENCE.read_text())["sha256"])
    previous = json.loads((REFERENCE.parent / "multiseed.json").read_text())
    data = torch.load(source, map_location="cpu", mmap=True, weights_only=True)
    ids = sorted(data["patients"], key=data["patients"].get)
    _, sites = np.unique([x.split("-")[1] for x in ids], return_inverse=True)
    orders = indices(data, splits)
    rows, preds = [], []
    for i, order in enumerate(orders):
        row, pred = fold_results(root, experiment, data, sites, order, i, previous["folds"][i])
        rows.append(row)
        preds.append(pred)
        print("Checked paired fold", i, flush=True)
    summaries = paired_summaries(rows, preds, CONTRASTS)
    return dict(
        n_patients=len(ids),
        n_events=int(data["event"].sum()),
        n_sites=int(len(set(sites))),
        bootstrap_repeats=2000,
        seeds=SEEDS,
        training=training_summary(rows),
        summaries=summaries,
        folds=rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs"))
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--archive", type=Path, default=Path("../dss_crossfold_20261206"))
    parser.add_argument("--splits", type=Path, default=Path("E:/SlotSPE/dataset_csv/splits/5fold/blca"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Output already exists")
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        result = run(args.root, args.experiment, args.archive, args.splits)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(result["summaries"]["mean"]["macro"], flush=True)
