"""Frozen BLCA model comparison and within-site pairing diagnostic, with separate prediction paths."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from threadpoolctl import threadpool_limits
import torch

from cancer_parity import dct_bin_edges, dct_risk, discrete_survival, discretize_labels
from scripts.branch_late import BRANCH_JOINT, fit_branch_late
from scripts.interaction_features import COHORTS, GUIDANCE, SEEDS, checksum
from scripts.multiseed_survival import ensemble_logits, score
from scripts.paired_guided_blca import paired_summaries, patient_losses
from scripts.paired_region_views import read, read_pairs
from scripts.pairing_features import SOURCES_PAIR, add_inputs, checked_wide, inputs, validate_grid
from scripts.pairing_randomization import pairing_randomization
from scripts.pairing_expectation import exact_expectation
from scripts.patch_mass_sites import site_decomposition
from scripts.train_guided_blca import matches_text
from survival_readout import COMBINED, DIRECT, MODALITIES, feature_blocks, fit_equal_late, fit_readout

WEIGHTS = dict(**MODALITIES, direct=DIRECT, joint=COMBINED, branch_joint=BRANCH_JOINT)
PAIRS = (
    ("late", "branch_late"),
    ("joint", "branch_late"),
    ("branch_joint", "branch_late"),
    ("joint", "branch_joint"),
    ("late", "joint"),
    ("direct", "branch_late"),
    ("wsi", "branch_late"),
    ("rna", "branch_late"),
)
CONTROLS = dict(
    wsi="matched_wsi", rna="rna", direct="matched_direct", late="matched_late", joint="matched_new"
)
WSI_KEYS = ("mean", "std", "wsi_cls")
RNA_KEYS = ("rna", "rna_cls")


def fit_models(c, wide, stats):
    """No access to source sites or crossed pairs. All outcome rows are sliced before fitting."""
    n, ix = c["train_size"], c["indices"]
    time, event = (c[k][:n].numpy() for k in ("time", "event"))
    labels = discretize_labels(time, dct_bin_edges(time, event, 4))
    x = feature_blocks(
        wide.numpy(), c["rna"].numpy(), stats["mean"][ix].numpy(), stats["std"][ix].numpy()
    )
    tr = {k: v[:n] for k, v in x.items()}
    va = {k: v[n:] for k, v in x.items()}
    heads = {k: fit_readout(tr, time, event, labels, w) for k, w in WEIGHTS.items()}
    heads["late"] = fit_equal_late(tr, time, event, labels)
    heads["branch_late"] = fit_branch_late(tr, time, event, labels)
    predictions = {k: h.predict(va) for k, h in heads.items()}
    return predictions, heads, va


def check_controls(scores, reference):
    for k, old in CONTROLS.items():
        np.testing.assert_allclose(
            [scores[k][metric] for metric in ("c", "nll")],
            [reference[old][metric] for metric in ("c", "nll")],
            rtol=0,
            atol=1e-8,
            err_msg="Reference mismatch for " + k,
        )


def crossed_logits(head, va, grid):
    """One vector of four hazard logits per admissible (RNA recipient, WSI donor) pair."""
    i, j = grid["pairs"].numpy().T
    mixed = dict(zip(("fusion", "synergy"), np.split(grid["joint"].numpy(), 2, axis=1)))
    # Project once per patient for additive pathways. Never combine features across different sites.
    log_risk = np.zeros((len(i), 1))
    for key, coef in head.coefficients.items():

        def project(block):
            return (np.asarray(block, dtype=float) - head.centers[key]) @ coef

        if key in WSI_KEYS:
            log_risk += project(va[key])[j]
        elif key in RNA_KEYS:
            log_risk += project(va[key])[i]
        else:
            log_risk += project(mixed[key])
    return log_risk + head.intercept


def site_additive(pairs, logits, sites):
    """Diagnostic only. Each within-site product measure assigns equal weight to every pair."""
    i, j = pairs
    a = np.full((len(sites), len(sites), 4), np.nan)
    a[i, j] = logits
    out = np.full_like(a, np.nan)
    for s in np.unique(sites):
        pos = np.flatnonzero(sites == s)
        cell = np.ix_(pos, pos)
        x = a[cell]
        if not np.isfinite(x).all():
            raise ValueError("Incomplete site grid")
        out[cell] = x.mean(1, keepdims=True) + x.mean(0, keepdims=True) - x.mean((0, 1))
    return out[i, j]


def diagnostics(heads, va, real, grid, sites, y, e):
    i, j = grid["pairs"].numpy().T
    diag = i == j
    z = {k: crossed_logits(head, va, grid) for k, head in heads.items()}
    for k, a in z.items():
        np.testing.assert_allclose(a[diag], real[k], rtol=0, atol=1e-11)
        if k != "joint":
            np.testing.assert_allclose(site_additive((i, j), a, sites), a, atol=1e-11, rtol=0)
    np.testing.assert_array_equal(z["rna"], real["rna"][i])
    np.testing.assert_array_equal(z["wsi"], real["wsi"][j])
    z["site_additive"] = site_additive((i, j), z["joint"], sites)
    residual = z["joint"][diag, 0] - z["site_additive"][diag, 0]
    scale = np.std(z["joint"][diag, 0])
    audit = dict(observed_rms=float(np.sqrt(np.mean(residual**2))), log_risk_sd=float(scale))

    def place(x):
        matrix = np.full((len(sites), len(sites)), np.nan)
        matrix[i, j] = np.asarray(x).reshape(-1)
        return matrix

    risks = {k: place(dct_risk(discrete_survival(torch.as_tensor(a)).numpy())) for k, a in z.items()}
    losses = {k: place(v) for k, v in patient_losses(z, y[i], e[i]).items()}
    return dict(risks=risks, losses=losses), audit


def load_grid(args, key, record, features, sites, primary):
    path = args.grids / (key + ".pt")
    if (
        record["features"] != features["derived"]
        or record["grid"] != checksum(path)
        or record["diagonal"] != len(sites)
    ):
        raise ValueError("Unmatched grid file")
    grid = read(path)
    if record["pairs"] != len(grid["pairs"]):
        raise ValueError("Unexpected pair count")
    validate_grid(grid, sites, primary)
    return grid


def fold_results(args, source, group, fold, order, info, reference):
    data, sites, _, saved, count, old, stats, meta = source
    tr, va = order
    edges = dct_bin_edges(*(data[k][tr].numpy() for k in ("time", "event")), 4)
    t, e = (data[k][va].numpy() for k in ("time", "event"))
    local = sites[va.numpy()]
    y = discretize_labels(t, edges)
    pairs = read_pairs(args, group, fold, order, saved, data, count)
    z, scores, risks, losses, shuffle, audit = {}, {}, {}, {}, {}, {}
    for seed in SEEDS:
        key = f"{group}_{fold}_{seed}"
        c, _ = pairs[seed]
        wide = checked_wide(args, key, saved, old, meta, len(va))
        z[seed], heads, blocks = fit_models(c, wide, stats)
        scores[seed], risks[seed] = score(z[seed], (t, e, y))
        losses[seed] = patient_losses(z[seed], y, e)
        check_controls(scores[seed], reference["scores"][str(seed)])
        for k in ("direct", "wsi", "rna", "late"):
            np.testing.assert_array_equal(z[seed][k], z[SEEDS[0]][k])
        # Only diagnostics receive reassigned features, after real predictions have been evaluated.
        grid = load_grid(args, key, info["files"][key], meta["files"][key], local, wide[len(tr) :])
        shuffle[seed], audit[seed] = diagnostics(heads, blocks, z[seed], grid, local, y, e)
    ensemble = {k: ensemble_logits([z[s][k] for s in SEEDS]) for k in z[SEEDS[0]]}
    scores["ensemble"], risks["ensemble"] = score(ensemble, (t, e, y))
    row = dict(fold=fold, val_size=len(va), val_events=int(e.sum()), scores=scores, nonadditive=audit)
    common = dict(time=t, event=e, sites=local)
    pred = dict(**common, risks=risks, losses=losses)
    shuffled = common.copy()
    for kind in ("risks", "losses"):
        shuffled[kind] = {
            k: np.stack([shuffle[s][kind][k] for s in SEEDS]) for k in shuffle[SEEDS[0]][kind]
        }
    return row, pred, shuffled


def summarize(rows, preds, shuffled):
    summaries = paired_summaries(rows, preds, PAIRS)
    sites = site_decomposition(preds, rows, PAIRS)
    randomization = pairing_randomization(shuffled)
    methods = randomization["methods"]
    # Synchronous draws give the diagnostic excess sensitivity due to nonadditivity.
    subset = [
        dict(
            time=f["time"],
            event=f["event"],
            sites=f["sites"],
            **{
                k: {name: f[k][name] for name in ("joint", "site_additive")} for k in ("risks", "losses")
            },
        )
        for f in shuffled
    ]
    second = pairing_randomization(subset, reference="site_additive")
    excess = {}
    for metric in ("c", "nll"):
        for k, result in summaries["mean"]["macro"].items():
            np.testing.assert_allclose(
                methods[k][metric]["original"]["mean"], result[metric], atol=1e-10, rtol=0
            )
        np.testing.assert_allclose(methods["rna"][metric]["degradation"]["mean"], 0, atol=1e-14)
        joint = second["methods"]["joint"][metric]
        np.testing.assert_allclose(
            joint["permuted"]["per_seed"], methods["joint"][metric]["permuted"]["per_seed"]
        )
        excess[metric] = joint["excess_vs_reference"]
    return dict(
        summaries=summaries,
        sites=sites,
        randomization=randomization,
        exact=exact_expectation(shuffled, randomization),
        excess_over_site_additive=excess,
        folds=rows,
    )


def run(args):
    source = inputs(args)
    data, sites, orders = source[:3]
    info = json.loads((args.grids / "manifest.json").read_text())
    if (
        info["coverage"] != checksum(args.features / "manifest.json")
        or len(info["files"]) != 20
        or not all(matches_text(Path(__file__).with_name(k), info["source"][k]) for k in SOURCES_PAIR)
    ):
        raise ValueError("Grid source mismatch")
    prior = json.loads((GUIDANCE.parent / "blca_coverage_20261213" / "summary.json").read_text())
    result = dict(
        n_patients=len(sites),
        n_sites=len(set(sites)),
        n_events=int(data["event"].sum()),
        seeds=SEEDS,
        bootstrap_repeats=2000,
        grids=checksum(args.grids / "manifest.json"),
    )
    for group in COHORTS:
        folds = []
        for fold, order in enumerate(orders[group]):
            folds.append(
                fold_results(args, source, group, fold, order, info, prior[group]["folds"][fold])
            )
            print(group, fold, "verified", flush=True)
        result[group] = summarize(*zip(*folds))
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    add_inputs(p)
    p.add_argument("--grids", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        p.error("Use a fresh summary path")
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        result = run(args)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
