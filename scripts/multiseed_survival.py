"""Fixed BLCA replication protocol. Only fold-level summaries leave the process."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy.special import logit
import torch
from threadpoolctl import threadpool_limits

from cancer_parity import dct_bin_edges, discretize_labels, discrete_survival
from scripts.compare_survival_readouts import geometry, metrics
from scripts.local_dss_cache import BatchedMIIB, indices
from scripts.paired_pretraining import check_pair, config
from scripts.residual_gain import linear_gram, fit_residual
from scripts.seed_bootstrap import paired_seed_interval
from scripts.site_survival import BASES, CACHE_HASH
from survival_readout import (
    COMBINED,
    DIRECT,
    FOUR,
    _offsets,
    _weighted_targets,
    feature_blocks,
    fit_readout,
)

SEEDS = (3, 13, 29)
CONTRASTS = (
    ("old_four", "new_four"),
    ("direct", "new_joint"),
    ("old_head", "new_head"),
    ("initial_four", "old_four"),
    ("initial_four", "new_four"),
    ("direct", "new_four"),
    ("direct", "new_residual"),
    ("old_joint", "new_joint"),
    ("late_equal", "new_joint"),
    ("old_head", "direct"),
    ("old_head", "late_equal"),
    ("old_head", "new_four"),
    ("initial_joint", "new_joint"),
    ("initial_residual", "new_residual"),
)


def ensemble_logits(logits):
    """Average the survival functions, then recover conditional hazard logits."""
    a = np.asarray(logits, dtype=np.float64)
    if a.ndim != 3 or not a.shape[0] or a.shape[2] != 4 or not np.isfinite(a).all():
        raise ValueError("Expected finite logits [seeds, patients, 4]")
    survival = discrete_survival(torch.from_numpy(a.reshape(-1, 4))).numpy().reshape(a.shape)
    s = survival.mean(0)
    previous = np.column_stack((np.ones(len(s)), s[:, :-1]))
    conditional = np.divide(s, previous, out=np.ones_like(s), where=previous > 0)
    return -logit(conditional.clip(1e-14, 1.0 - 1e-14))


@torch.no_grad()
def initial_features(cache, patches):
    """Recreate the upper encoder before any local training. UNI is already pretrained."""
    torch.manual_seed(cache["seed"])
    model = BatchedMIIB(**cache["model_kwargs"]).cuda().eval().requires_grad_(False)
    out = []
    for ix in torch.arange(len(patches)).split(8):
        p = patches[cache["indices"][ix]].cuda()
        rna = cache["rna"][ix].cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for x, r in zip(p.split(1), rna.split(1)):
                out.append(model.four_cls([x], r).float().cpu())
    return torch.cat(out)


def readouts(before, after, initial):
    representations = {"initial": initial, "old": before["four"], "new": after["four"]}
    heads = {"old": before["logits"], "new": after["logits"]}
    return readout_set(before, representations, heads)


def readout_set(before, representations, heads):
    """Identical train-only fit for each named representation, plus shared direct baselines."""
    n = before["train_size"]
    t, e = (before[k].numpy()[:n] for k in ("time", "event"))
    y = discretize_labels(t, dct_bin_edges(t, e, 4))
    target = _weighted_targets(y, e)
    other = [before[k].numpy() for k in ("rna", "mean", "std")]
    z, stats = {}, {}

    def with_offsets(risk):
        return risk[n:, None] + _offsets(risk[:n], *target)

    offset = None
    for key, four in representations.items():
        blocks = feature_blocks(four.numpy(), *other)
        train = {k: a[:n] for k, a in blocks.items()}
        stats[key] = geometry(train)

        def fit(w):
            return fit_readout(train, t, e, y, w)

        four_logits = fit(FOUR).predict(blocks)
        z[key + "_four"] = four_logits[n:]
        train_score = metrics(four_logits[:n], t, e, y)[0]
        stats[key]["four_train_c"] = train_score["c"]
        stats[key]["four_train_nll"] = train_score["nll"]
        if offset is None:
            branch = []
            for k, weights in {**BASES, "direct": DIRECT}.items():
                model = fit(weights)
                pred = model.predict(blocks)
                z[k] = pred[n:]
                raw = pred[:, 0] - model.intercept[0]
                if k == "direct":
                    offset = raw
                else:
                    branch.append(raw)
            z["late_equal"] = with_offsets(np.mean(branch, axis=0))
        joint_logits = fit(COMBINED).predict(blocks)
        z[key + "_joint"] = joint_logits[n:]
        joint_score = metrics(joint_logits[:n], t, e, y)[0]
        stats[key]["joint_train_c"] = joint_score["c"]
        stats[key]["joint_train_nll"] = joint_score["nll"]
        extra = fit_residual(linear_gram(blocks, FOUR, n), t, e, offset)
        z[key + "_residual"] = with_offsets(offset + extra)
    for key, logits in heads.items():
        z[key + "_head"] = logits.numpy()
    if any(a.shape != (len(before["time"]) - n, 4) or not np.isfinite(a).all() for a in z.values()):
        raise ValueError("Invalid validation logits")
    return z, stats


def check_cache(c, seed, weight, order, raw, *, guided=False):
    train, val = order
    ix = torch.cat(order)
    if config(c) != (seed, weight, guided) or c["train_size"] != len(train):
        raise ValueError("Inconsistent protocol")
    if not torch.equal(c["indices"], ix):
        raise ValueError("Inconsistent patient order")
    for k in ("time", "event"):
        if not torch.equal(c[k], raw[k][ix]):
            raise ValueError(f"Inconsistent {k}")


def score(z, outcomes):
    scores, risks = {}, {}
    for key, val in z.items():
        scores[key], risks[key] = metrics(val, *outcomes)
    return scores, risks


def fold_results(root, raw, order, fold):
    train, val = order
    edges = dct_bin_edges(*(raw[k][train].numpy() for k in ("time", "event")), 4)
    t, e = (raw[k][val].numpy() for k in ("time", "event"))
    outcomes = (t, e, discretize_labels(t, edges))
    pred, results, stats = {}, {}, {}
    reference = None
    for seed in SEEDS:
        caches = []
        for w, name in enumerate(("dss", "geometry")):
            path = root / f"{name}20_s{seed}" / f"fold_{fold}.pt"
            c = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
            check_cache(c, seed, w, order, raw)
            if reference is None:
                reference = c
            check_pair(reference, c)
            caches.append(c)
        initial = initial_features(caches[0], raw["patches"])
        pred[seed], stats[seed] = readouts(*caches, initial)
        results[seed] = score(pred[seed], outcomes)
        np.testing.assert_array_equal(pred[seed]["direct"], pred[3]["direct"])
        print(f"Fold {fold}, seed {seed} complete", flush=True)
    for label, group in [("replication", SEEDS[1:]), ("all", SEEDS)]:
        z = {k: ensemble_logits([pred[s][k] for s in group]) for k in pred[3]}
        results[label] = score(z, outcomes)
    return dict(
        fold=fold,
        val_size=len(t),
        val_events=int(e.sum()),
        scores={s: a for s, (a, _) in results.items()},
        geometry=stats,
    ), dict(time=t, event=e, risks={s: b for s, (_, b) in results.items()})


def summarize(rows, predictions, group, *, contrasts=CONTRASTS):
    keys = rows[0]["scores"][group[0]].keys()

    def fold_mean(row, key, stat):
        return float(np.mean([row["scores"][s][key][stat] for s in group]))

    macro = {
        key: {stat: float(np.mean([fold_mean(r, key, stat) for r in rows])) for stat in ("c", "nll")}
        for key in keys
    }
    paired = {}
    for a, b in contrasts:
        folds = [
            dict(
                time=d["time"],
                event=d["event"],
                baseline=np.stack([d["risks"][s][a] for s in group]),
                candidate=np.stack([d["risks"][s][b] for s in group]),
            )
            for d in predictions
        ]
        result = paired_seed_interval(folds)
        np.testing.assert_allclose(result["delta"], macro[b]["c"] - macro[a]["c"], atol=1e-12)
        deltas = [fold_mean(r, b, "c") - fold_mean(r, a, "c") for r in rows]
        result.update(
            fold_deltas=deltas,
            fold_wins=sum(v > 0 for v in deltas),
            delta_nll=macro[b]["nll"] - macro[a]["nll"],
        )
        paired[b + "_minus_" + a] = result
    out = dict(macro=macro, paired=paired)
    for field, destination in (
        ("geometry", "training_geometry"),
        ("validation_stability", "validation_stability"),
    ):
        if group[0] not in SEEDS or field not in rows[0]:
            continue
        out[destination] = {
            key: {
                stat: float(np.mean([r[field][s][key][stat] for s in group for r in rows])) for stat in g
            }
            for key, g in rows[0][field][group[0]].items()
        }
    return out


def run(root, archive, splits):
    source = archive / "sampled_cohort.pt"
    sha = hashlib.sha256()
    with source.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            sha.update(chunk)
    if sha.hexdigest() != CACHE_HASH:
        raise ValueError("Unexpected patient archive")
    data = torch.load(source, weights_only=True, map_location="cpu", mmap=True)
    orders = indices(data, splits)
    rows, preds = zip(*(fold_results(root, data, order, i) for i, order in enumerate(orders)))
    groups = {
        **{str(s): (s,) for s in SEEDS},
        "replication_mean": SEEDS[1:],
        "all_mean": SEEDS,
        "replication_ensemble": ("replication",),
        "all_ensemble": ("all",),
    }
    return dict(
        n_patients=len(data["event"]),
        n_events=int(data["event"].sum()),
        cache_sha256=CACHE_HASH,
        seeds=SEEDS,
        replication_seeds=SEEDS[1:],
        bootstrap_repeats=2000,
        summaries={k: summarize(rows, preds, g) for k, g in groups.items()},
        folds=rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs"))
    parser.add_argument("--archive", type=Path, default=Path("../dss_crossfold_20261206"))
    parser.add_argument("--splits", type=Path, default=Path("E:/SlotSPE/dataset_csv/splits/5fold/blca"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Use a new output file")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    with threadpool_limits(limits=1):
        report = run(args.root, args.archive, args.splits)
    with args.out.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print(report["summaries"]["replication_mean"]["macro"])
