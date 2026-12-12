"""Decompose the frozen MIIB Cox readout, then test explicit product-centred interactions."""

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
    BRANCHES,
    CACHE_HASH,
    COHORTS,
    GUIDANCE,
    RANDOM_BASE,
    REPEATS,
    SEEDS,
    background,
    check_source,
    checksum,
    inputs,
    source_path,
)
from scripts.multiseed_survival import ensemble_logits, score
from scripts.paired_guided_blca import nll_interval, paired_summaries, patient_losses, site_comparisons
from scripts.paired_pretraining import check_pair
from scripts.residual_gain import fit_residual, linear_gram
from scripts.seed_bootstrap import paired_seed_interval
from survival_readout import (
    COMBINED,
    DIRECT,
    MODALITIES,
    _offsets,
    _weighted_targets,
    feature_blocks,
    fit_equal_late,
    fit_readout,
)

TWO = {key: 0.5 for key in BRANCHES}
CONTRASTS = (
    ("additive", "full"),
    ("direct", "interaction"),
    ("late_equal", "interaction"),
    ("raw_pair", "interaction"),
    ("cached", "interaction"),
    ("rna", "interaction"),
    ("wsi", "interaction"),
    ("mixed_additive", "mixed_full"),
    ("cached", "full"),
    ("cached", "mixed_full"),
)


def frozen_components(head, blocks, vectors, n):
    """Preserve the original training intercepts and all single-modality contributions."""
    cached = head.predict(blocks).astype(float)
    logits = dict(cached=cached[n:])
    stats = {}
    for mode, prefix in [("fp32", ""), ("mixed", "mixed_")]:
        full = dict(blocks)
        additive = dict(blocks)
        components = {}
        for name in BRANCHES:
            x = np.asarray(vectors[name][mode + "_full"], dtype=float)
            residual = np.asarray(vectors[name][mode + "_interaction"], dtype=float)
            if x.shape != blocks[name].shape or residual.shape != x.shape:
                raise ValueError("Inconsistent branch features")
            full[name] = x
            additive[name] = x - residual
            components[name] = (residual @ head.coefficients[name])[:, 0]
        z = head.predict(full)[n:]
        a = head.predict(additive)[n:]
        delta = (z - a)[:, 0]
        np.testing.assert_allclose(delta, sum(components.values())[n:], rtol=0, atol=1e-10)
        logits[prefix + "full"] = z
        logits[prefix + "additive"] = a
        sd = float(z[:, 0].std())
        stats[mode] = dict(
            risk_sd=sd,
            interaction_sd=float(delta.std()),
            interaction_mean=float(delta.mean()),
            ratio_sd=float(delta.std() / sd) if sd else None,
            interaction_rms=float(np.sqrt(np.mean(delta**2))),
            cache_change_rms=float(np.sqrt(np.mean((z[:, 0] - cached[n:, 0]) ** 2))),
            fusion_sd=float(components["fusion"][n:].std()),
            synergy_sd=float(components["synergy"][n:].std()),
        )
    return logits, stats


def additional_logits(parts, t, e, y, offset):
    """Fit only the extra Cox coefficients at a fixed direct linear predictor."""
    n = len(t)
    gram = linear_gram(parts, TWO, n)
    risk = offset + fit_residual(gram, t, e, offset)
    return risk[n:, None] + _offsets(risk[:n], *_weighted_targets(y, e))


def all_logits(cache, vectors, t, e):
    n = len(t)
    if n != cache["train_size"] or len(e) != n:
        raise ValueError("Expected only the training outcomes")
    blocks = feature_blocks(*(cache[k].numpy() for k in ("four", "rna", "mean", "std")))
    train = {k: x[:n] for k, x in blocks.items()}
    y = discretize_labels(t, dct_bin_edges(t, e, 4))
    joint = fit_readout(train, t, e, y, COMBINED)
    z, stats = frozen_components(joint, blocks, vectors, n)
    direct = fit_readout(train, t, e, y, DIRECT)
    base = direct.predict(blocks)
    offset = base[:, 0] - direct.intercept[0]
    z["direct"] = base[n:]
    z["late_equal"] = fit_equal_late(train, t, e, y).predict(blocks)[n:]
    for key, w in MODALITIES.items():
        z[key] = fit_readout(train, t, e, y, w).predict(blocks)[n:]
    for label, feature in [("raw_pair", "fp32_full"), ("interaction", "fp32_interaction")]:
        parts = {k: np.asarray(vectors[k][feature]) for k in TWO}
        z[label] = additional_logits(parts, t, e, y, offset)
    controls = []
    for i in range(REPEATS):
        parts = {
            k: np.concatenate(
                (vectors[k]["shuffled"][i].numpy(), vectors[k]["fp32_interaction"][n:].numpy())
            )
            for k in TWO
        }
        controls.append(additional_logits(parts, t, e, y, offset))
    return z, controls, stats


def check_reference(current, prior):
    for k in ("direct", "rna", "wsi", "late_equal", "cached"):
        ref = prior["geometry_joint" if k == "cached" else k]
        np.testing.assert_allclose(
            [current[k][s] for s in ("c", "nll")], [ref[s] for s in ("c", "nll")], rtol=0, atol=1e-8
        )


def order_changes(t, e, risks):
    comparable = (e[:, None] == 1) & (
        (t[:, None] < t[None, :]) | ((t[:, None] == t[None, :]) & (e[None, :] == 0))
    )
    i, j = np.where(comparable)

    def credit(key):
        v = risks[key][i] - risks[key][j]
        return np.where(np.abs(v) <= 1e-8, 0.5, v > 0)

    diff = credit("full") - credit("additive")
    return dict(
        pairs=len(i),
        improved=int((diff > 0).sum()),
        worsened=int((diff < 0).sum()),
        changed_fraction=float((diff != 0).mean()),
    )


def fold_analysis(args, data, order, sites, meta, prior, group, fold):
    tr, va = order
    tt, et = (data[k][tr].numpy() for k in ("time", "event"))
    t, e = (data[k][va].numpy() for k in ("time", "event"))
    y = discretize_labels(t, dct_bin_edges(tt, et, 4))
    outcomes = t, e, y
    reference = None
    z, stats, risks, scores, losses, controls, neg = {}, {}, {}, {}, {}, {}, {}
    for seed in SEEDS:
        name = f"{group}_{fold}_{seed}"
        src = source_path(args.controls, args.site_root, group, seed, fold)
        path = args.features / (name + ".pt")
        m = meta["files"][name]
        if checksum(src) != m["encoder_sha256"] or checksum(path) != m["derived_sha256"]:
            raise ValueError("Features and encoder do not match")
        c = torch.load(src, map_location="cpu", weights_only=True, mmap=True)
        check_source(c, seed, order, data)
        if reference is None:
            reference = c
        check_pair(reference, c)
        derived = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        z[seed], control, stats[seed] = all_logits(c, derived, tt, et)
        scores[seed], risks[seed] = score(z[seed], outcomes)
        check_reference(scores[seed], prior["scores"][str(seed)])
        stats[seed]["pair_changes"] = order_changes(t, e, risks[seed])
        losses[seed] = patient_losses(z[seed], y, e)
        for key in ["direct", "wsi", "rna", "late_equal"]:
            np.testing.assert_array_equal(z[seed][key], z[SEEDS[0]][key])
        control_z = {i: v for i, v in enumerate(control)}
        control_scores, control_risk = score(control_z, outcomes)
        controls[seed] = {
            stat: [control_scores[i][stat] for i in range(REPEATS)] for stat in ("c", "nll")
        }
        neg[seed] = dict(risks=control_risk, losses=patient_losses(control_z, y, e))
    ensemble = {k: ensemble_logits([z[s][k] for s in SEEDS]) for k in z[SEEDS[0]]}
    scores["ensemble"], risks["ensemble"] = score(ensemble, outcomes)
    row = dict(
        fold=fold,
        val_size=len(va),
        val_events=int(e.sum()),
        scores=scores,
        controls=controls,
        diagnostics=stats,
    )
    pred = dict(time=t, event=e, sites=sites[va.numpy()], risks=risks, losses=losses, negatives=neg)
    return row, pred


def shuffle_comparison(rows, predictions):
    """Pool paired differences in pair credits across matched runs, never the risks."""
    keys = [(s, i) for s in SEEDS for i in range(REPEATS)]
    comparisons, expanded = [], []
    for p in predictions:
        a = {(s, i): p["negatives"][s]["risks"][i] for s, i in keys}
        b = {(s, i): p["risks"][s]["interaction"] for s, i in keys}
        comparisons.append(
            dict(
                time=p["time"],
                event=p["event"],
                baseline=np.stack(list(a.values())),
                candidate=np.stack(list(b.values())),
            )
        )
        per_seed = {
            s: dict(
                shuffle=np.mean([p["negatives"][s]["losses"][i] for i in range(REPEATS)], axis=0),
                interaction=p["losses"][s]["interaction"],
            )
            for s in SEEDS
        }
        expanded.append(
            dict(
                time=p["time"],
                event=p["event"],
                sites=p["sites"],
                risks={k: dict(shuffle=a[k], interaction=b[k]) for k in keys},
                losses=per_seed,
            )
        )
    d = paired_seed_interval(comparisons)
    d["seed_by_shuffle_delta"] = (
        np.asarray(d.pop("per_seed_delta")).reshape(len(SEEDS), REPEATS).tolist()
    )
    site = site_comparisons(expanded, keys, contrasts=[("shuffle", "interaction")])[
        "interaction_minus_shuffle"
    ]
    nll = nll_interval(expanded, "shuffle", "interaction")
    controls = {
        stat: np.mean([r["controls"][s][stat] for r in rows for s in SEEDS], axis=0)
        for stat in ("c", "nll")
    }
    paired = {
        stat: float(np.mean([r["scores"][s]["interaction"][stat] for r in rows for s in SEEDS]))
        for stat in ("c", "nll")
    }
    np.testing.assert_allclose(d["delta"], paired["c"] - controls["c"].mean(), atol=1e-12)
    np.testing.assert_allclose(site["delta"], d["delta"], atol=1e-12)
    np.testing.assert_allclose(nll["delta"], paired["nll"] - controls["nll"].mean(), atol=1e-12)
    return dict(
        paired=paired,
        shuffled={k: float(v.mean()) for k, v in controls.items()},
        individual_shuffle_macro={k: v.tolist() for k, v in controls.items()},
        at_least_as_high=int((controls["c"] >= paired["c"]).sum()),
        patient_c=d,
        site_c=site,
        patient_nll=nll,
    )


def group_report(args, data, sites, orders, meta, group):
    file = "summary.json" if group == "original" else "site_summary.json"
    prior = json.loads((GUIDANCE / file).read_text())["folds"]
    rows, predictions = [], []
    for fold, order in enumerate(orders):
        row, pred = fold_analysis(args, data, order, sites, meta, prior[fold], group, fold)
        rows.append(row)
        predictions.append(pred)
        print(group, fold, "controls verified", flush=True)
    summaries = paired_summaries(rows, predictions, CONTRASTS)
    return dict(summaries=summaries, shuffle=shuffle_comparison(rows, predictions), folds=rows)


def run(args):
    source = args.archive / "sampled_cohort.pt"
    meta = json.loads((args.features / "manifest.json").read_text())
    if (
        checksum(source) != CACHE_HASH
        or meta["cache_sha256"] != CACHE_HASH
        or meta["shuffles"] != REPEATS
        or tuple(meta["seeds"]) != SEEDS
        or meta["shuffle_seed_base"] != RANDOM_BASE
        or len(meta["files"]) != 20
    ):
        raise ValueError("Unexpected cohort or controls")
    raw = torch.load(source, weights_only=True, mmap=True, map_location="cpu")
    orders, sites = background(raw, args.splits, args.site_root)
    results = {g: group_report(args, raw, sites, orders[g], meta, g) for g in COHORTS}
    return dict(
        n_patients=len(sites),
        events=int(raw["event"].sum()),
        n_sites=len(set(sites)),
        seeds=SEEDS,
        bootstrap_repeats=2000,
        shuffles=REPEATS,
        **results,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    inputs(p)
    p.add_argument("--features", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        p.error("Use a new output path")
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        output = run(args)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(output, f, indent=2, allow_nan=False)
        f.write("\n")
