"""Paired survival and outcome-free held-out matching diagnostics for a training-only RNA intervention."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from cancer_parity import dct_bin_edges, discretize_labels
from scripts.interaction_features import COHORTS, SEEDS, GUIDANCE, checksum
from scripts.local_dss_cache import BatchedMIIB
from scripts.multiseed_survival import ensemble_logits, score
from scripts.paired_guided_blca import paired_summaries, patient_losses
from scripts.paired_modalities import check_controls, fit_models
from scripts.paired_region_views import read
from scripts.patch_mass_sites import site_decomposition
from scripts.ssl_control_features import (
    EXTRA,
    arguments,
    check_neutral,
    checked_inputs,
    fold_models,
)
from scripts.ssl_matching import matching_summary
from scripts.train_guided_blca import matches_text
from survival_readout import FOUR, fit_readout

CONTROL_NAMES = ("wsi", "rna", "direct", "late")
CHANGED = ("joint", "branch_late", "branch_joint", "four")
ARMS = ("matched", "control")
BUDGETS = ("large", "small")
PAIRINGS = tuple(("control_" + k, "matched_" + k) for k in CHANGED) + tuple(
    (base, arm + "_" + method)
    for base in ("direct", "late", "rna", "wsi")
    for arm in ARMS
    for method in ("joint", "branch_late")
)


def read_views(args, info, tag, rec, primary, counts, size):
    path = args.control_features / (tag + ".pt")
    item = info["files"][tag]
    if (
        item["checkpoint"] != rec["result"]
        or item["heldout_checks"] != size
        or item["max_whole_error"] != 0
        or item["derived"] != checksum(path)
    ):
        raise ValueError("Mismatched control activations")
    z = read(path)["neutral"]
    check_neutral(z, primary, counts)
    return z


def predict(c, x, stats):
    z = fit_models(c, x, stats)[0]
    n = c["train_size"]
    t, e = (c[k][:n].numpy() for k in ("time", "event"))
    y = discretize_labels(t, dct_bin_edges(t, e, 4))
    blocks = dict(zip(FOUR, np.split(x.numpy(), 4, axis=1)))
    head = fit_readout({k: v[:n] for k, v in blocks.items()}, t, e, y, FOUR)
    z["four"] = head.predict({k: v[n:] for k, v in blocks.items()})
    return z


def compare(c, matched, control, stats):
    a, b = (predict(c, x, stats) for x in (matched, control))
    for k in CONTROL_NAMES:
        np.testing.assert_array_equal(a[k], b[k])
    z = {k: a[k] for k in CONTROL_NAMES}
    for name, values in zip(ARMS, (a, b), strict=True):
        z.update({name + "_" + k: values[k] for k in CHANGED})
    return z


def verify_scores(scores, previous, large):
    true = {k: scores[k] for k in CONTROL_NAMES}
    true.update({k: scores["matched_" + k] for k in CHANGED})
    if large:
        check_controls(true, previous)
        checks = {"branch_joint": "branch_joint", "branch_late": "branch_late"}
    else:
        checks = {**{k: k for k in CONTROL_NAMES}, "joint": "new_small", "four": "new_small_four"}
    for new, old in checks.items():
        np.testing.assert_allclose(
            [true[new][k] for k in ("c", "nll")],
            [previous[old][k] for k in ("c", "nll")],
            atol=1e-8,
            rtol=0,
            err_msg="Matched control changed: " + new,
        )


@torch.no_grad()
def projector(q):
    """Load this fold's shared SSL projection, keeping its training BatchNorm statistics fixed."""
    with torch.random.fork_rng(devices=[]):
        model = BatchedMIIB(**q["model_kwargs"])
    model.load_state_dict(q["model_state"], strict=True)
    return model.project.cpu().eval().requires_grad_(False)


@torch.no_grad()
def matching_views(project, four, n):
    if project.training or any(m.training for m in project.modules()):
        raise ValueError("Projection head must have frozen normalization")
    if four.ndim != 2 or four.shape[1] % 4 or not 0 < n < len(four):
        raise ValueError("Inconsistent branch dimensions or training size")
    ws, rna = four[n:].float().chunk(4, dim=1)[1:3]
    pre = torch.stack((ws, rna))
    post = torch.stack((project(ws), project(rna)))
    return dict(pre=pre.numpy(), post=post.numpy())


def small_stats(c):
    # fit_models expects global patient order for direct-path statistics.
    order = torch.argsort(c["indices"])
    return {k: c[k][order] for k in ("mean", "std")}


def fold_summary(z, t, e, y, local, fold, previous, large):
    scores, risks, losses = {}, {}, {}
    for s in SEEDS:
        scores[s], risks[s] = score(z[s], (t, e, y))
        losses[s] = patient_losses(z[s], y, e)
        verify_scores(scores[s], previous["scores"][str(s)], large)
        for name in CONTROL_NAMES:
            np.testing.assert_array_equal(z[s][name], z[SEEDS[0]][name])
    ensemble = {k: ensemble_logits([z[s][k] for s in SEEDS]) for k in z[SEEDS[0]]}
    scores["ensemble"], risks["ensemble"] = score(ensemble, (t, e, y))
    row = dict(fold=fold, val_size=len(e), val_events=int(e.sum()), scores=scores)
    pred = dict(time=t, event=e, sites=local, risks=risks, losses=losses)
    return row, pred


def evaluate(args, source, training, info, group, fold, prior):
    data, sites, orders, _, count, _, stats, _ = source
    tr, va = orders[group][fold]
    n = len(tr)
    local = sites[va.numpy()]
    t, e = (data[k][va].numpy() for k in ("time", "event"))
    edges = dct_bin_edges(*(data[k][tr].numpy() for k in ("time", "event")), 4)
    y = discretize_labels(t, edges)
    z, values = {budget: {} for budget in BUDGETS}, {budget: {} for budget in BUDGETS}
    bindings = []
    for tag, seed, c, a, b, wide, rec in fold_models(args, source, training, group, fold):
        other = read_views(args, info, tag, rec, b["four"], count[c["indices"]], len(va))
        bindings.append(rec["pairing"])
        heads = [projector(q) for q in (a, b)]
        for budget, x, raw in (
            ("large", (wide, other), stats),
            ("small", (a["four"], b["four"]), small_stats(c)),
        ):
            z[budget][seed] = compare(c, *x, raw)
            values[budget][seed] = {
                name: matching_views(h, view, n) for name, h, view in zip(ARMS, heads, x, strict=True)
            }
    link = bindings[0]
    if not all(v["mapping_sha256"] == link["mapping_sha256"] for v in bindings):
        raise ValueError("Different pairing across seeds")
    result = {}
    for budget in BUDGETS:
        row, pred = fold_summary(
            z[budget], t, e, y, local, fold, prior[budget][group]["folds"][fold], budget == "large"
        )
        row.update(train_size=link["train_size"], train_changed=link["changed"])
        match = {}
        for stage in ("pre", "post"):
            match[stage] = {
                arm: np.stack([values[budget][s][arm][stage] for s in SEEDS]) for arm in ARMS
            }
            match[stage]["sites"] = local
        result[budget] = row, pred, match
    return result


def aggregate(folds, budget):
    rows, preds, match = zip(*(f[budget] for f in folds))
    report = paired_summaries(rows, preds, PAIRINGS)
    site = site_decomposition(preds, rows, PAIRINGS[: len(CHANGED)])
    diagnostic = {
        stage: matching_summary([entry[stage] for entry in match]) for stage in ("pre", "post")
    }
    return dict(summaries=report, sites=site, matching=diagnostic, folds=rows)


def run(args):
    source, training = checked_inputs(args)
    data, sites = source[:2]
    path = args.control_features / "manifest.json"
    info = json.loads(path.read_text())
    key = info["key"]
    if (
        len(info["files"]) != 20
        or key["training"] != checksum(args.trained / "training.json")
        or key["reference"] != checksum(args.features / "manifest.json")
        or not all(matches_text(Path(__file__).with_name(k), key["source"][k]) for k in EXTRA)
    ):
        raise ValueError("Unverified control feature directory")
    prior = {
        k: json.loads((GUIDANCE.parent / f"blca_{tag}_20261213" / "summary.json").read_text())
        for k, tag in (("large", "pairing"), ("small", "coverage"))
    }
    output = dict(
        n_patients=len(sites),
        n_events=int(data["event"].sum()),
        n_sites=len(set(sites)),
        seeds=SEEDS,
        features=checksum(path),
        bootstrap_repeats=2000,
    )
    for group in COHORTS:
        folds = []
        for fold in range(5):
            folds.append(evaluate(args, source, training, info, group, fold, prior))
            print(group, fold, "verified", flush=True)
        output[group] = {k: aggregate(folds, k) for k in BUDGETS}
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    arguments(parser)
    parser.add_argument("--control-features", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a new summary path")
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        summary = run(args)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, allow_nan=False)
        f.write("\n")
