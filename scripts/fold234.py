"""Four-only training and evaluation on the fixed BLCA validation splits."""
import argparse
import json
import time
from pathlib import Path
from unittest.mock import patch

from scripts import blca_two_heads as v
import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold

base = v.base
FOLDS = [2, 3, 4]


def fit(x, t, e, y, train, test, weights, factor):
    blocks = np.split(x, len(weights), axis=1)
    center = x[train].mean(0)
    energy = np.array([np.var(b[train], axis=0).sum() for b in blocks])
    if not np.all(energy > 1e-12):
        raise ValueError("Collapsed block")
    scale = np.repeat(np.sqrt(np.array(weights) / sum(weights) / energy / factor), blocks[0].shape[1])
    design = (x - center) * scale
    trace, _ = v.optimize(design[train], e[train], y[train])
    theta = trace[-1][0]
    z = design[test] @ theta[:-1] + theta[-1]
    score, _ = v.metrics(z, t[test], e[test], y[test])
    return score, dict(center=center, scale=scale, coef=theta[:-1], bias=theta[-1])


EQUAL = (1, 1, 1, 1)
PROFILES = (EQUAL, (1, 1, 4, 1), (4, 1, 1, 1), (1, 1, 1, 4), (1, 4, 1, 1))
FACTORS = (1, .5, .25, 4)
ROUND1 = Path("/data1/HistoOmics-234.CYmG5mUY/results234")


def cv_scores(x, t, e, y, profiles=PROFILES, factors=FACTORS):
    """Fit in the row space of each inner train matrix. Never rotate using holdout rows."""
    if x.ndim != 2 or x.shape[1] % 4 or len(x) != len(t):
        raise ValueError("Expected training rows with four CLS blocks")
    scores = {(w, f): [] for w in profiles for f in factors}
    for a, b in StratifiedKFold(4, shuffle=True, random_state=13).split(x, e):
        grams = []
        for block in np.split(x, 4, axis=1):
            z = block - block[a].mean(0)
            gram = z @ z[a].T
            energy = np.trace(gram[a]) / len(a)
            if not np.isfinite(energy) or energy <= 1e-12:
                raise ValueError("Collapsed training block")
            grams.append(gram / energy)
        for w in profiles:
            gram = sum(weight * g for weight, g in zip(w, grams)) / sum(w)
            values, vectors = np.linalg.eigh(gram[a])
            keep = values > values[-1] * len(a) * np.finfo(float).eps
            root = np.sqrt(values[keep])
            # X_train = U S V.T.  Optimize on U S; X_holdout V = K_holdout U / S.
            xa = vectors[:, keep] * root
            xb = (gram[b] @ vectors[:, keep]) / root
            for f in factors:
                trace, _ = v.optimize(xa / np.sqrt(f), e[a], y[a])
                theta = trace[-1][0]
                z = (xb / np.sqrt(f)) @ theta[:-1] + theta[-1]
                score, _ = v.metrics(z, t[b], e[b], y[b])
                scores[w, f].append(score)
    grid = []
    for (weights, factor), rows in scores.items():
        grid.append(dict(weights=weights, factor=factor,
                         c=float(np.average([s["c"] for s in rows], weights=[s["pairs"] for s in rows])),
                         nll=float(np.mean([s["nll"] for s in rows]))))
    return sorted(grid, key=lambda r: (-r["c"], r["nll"]))


def evaluate(features, ref, edges, folder, fold, old, verify=True):
    x = features.astype(float)
    t, e = ref["train"]
    n = len(t)
    grid = cv_scores(x[:n], t, e, base.discretize_labels(t, edges))
    best = grid[0]
    base.publish(folder / "four_cv.json", grid)
    t, e = [np.concatenate(pair) for pair in zip(ref["train"], ref["val"])]
    y = base.discretize_labels(t, edges)
    tr, va = np.arange(n), np.arange(n, len(t))
    baseline = old["scores"]["four"]
    if verify:
        check = fit(x, t, e, y, tr, va, EQUAL, 1)[0]
        if any(abs(check[k] - baseline[k]) > 1e-6 for k in ("c", "nll")):
            raise ValueError((fold, check, baseline))
    score, params = fit(x, t, e, y, tr, va, best["weights"], best["factor"])
    np.savez(folder / "four.npz", keys=v.sr.CLS, **params)
    result = dict(scores=dict(four=score), selected=best, baseline=dict(four=baseline),
                  change=dict(four={k: score[k]-baseline[k] for k in ("c", "nll")}),
                  gap=.68-score["c"])
    previous = ROUND1 / f"fold{fold}" / "report.json"
    if previous.is_file():
        row = json.loads(previous.read_text())
        if row["fold"] != fold or row["baseline"]["four"] != baseline:
            raise ValueError("First-round baseline mismatch")
        prior = row["scores"]["four"]
        result.update(round1=prior, change_from_round1={k: score[k]-prior[k] for k in ("c", "nll")})
    print(fold, "four", best, score, flush=True)
    return result


def replay(task, folder, device, old):
    cancer, fold, manifest, reference, report = task
    dest = v.OUT / f"fold{fold}"

    def load(*args):
        tag = "last" if old["ssl"]["stop"] == "stable" else "best"
        state = torch.load(dest / f"encoder_{tag}.pt", map_location="cpu", weights_only=True)
        if state["epoch"] != old["ssl"]["selected_epoch"]:
            raise ValueError("Wrong epoch")
        model = base.FlexibleMIIB(**state["model_kwargs"])
        model.load_state_dict(state["model_state"])
        return model.to(device).eval().requires_grad_(False), old["ssl"]

    # Keep V2 source and its protocol digest unchanged.
    with patch.object(v, "train_encoder", load), patch.object(v, "compare", lambda *a: evaluate(*a, old)):
        return v.run_fold(manifest, reference, report, fold, device, folder)


def main(runner=replay, output="results234"):
    start = time.monotonic()
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    tasks = list(base.discover(argparse.Namespace(runs=base.QUEUE, inputs=None, encoder="uni",
                                                   cancers=["blca"], folds=FOLDS)))
    if [(c, f) for c, f, *_ in tasks] != [("blca", f) for f in FOLDS]:
        raise ValueError("Unexpected tasks")
    rows = []
    for c, f, _, _, report in tasks:
        key = dict(cancer=c, fold=f, endpoint="DSS", encoder="uni", seed=13,
                   protocol=v.signature(), data_hash=base.fingerprint(report["input_sha256"]))
        old, _ = v.read_fold(v.OUT / f"fold{f}", key)
        rows.append(old)
        print(f, "V2 four", old["scores"]["four"], flush=True)
    if not args.run:
        return
    device = torch.device("cuda:0")
    if "5090" not in torch.cuda.get_device_name(device):
        raise RuntimeError("5090 only")
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(2)
    root = Path(output)
    root.mkdir()
    results = []
    with v.threadpool_limits(1):
        for task, old in zip(tasks, rows):
            folder = root / f"fold{task[1]}"
            folder.mkdir()
            result = dict(fold=task[1], **runner(task, folder, device, old))
            base.publish(folder / "report.json", result)
            results.append(result)
            print(json.dumps(result), flush=True)
    macro = {name: {k: float(np.mean([r["scores"][name][k] for r in results]))
                    for k in ("c", "nll")} for name in ("four",)}
    summary = dict(macro=macro, gap=.68-macro["four"]["c"], seconds=time.monotonic()-start, folds=results)
    base.publish(root / "summary.json", summary)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
