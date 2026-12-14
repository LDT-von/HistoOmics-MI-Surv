"""Isolated V2 checkpoint replay. Run from archive root with python -m scripts.fold234."""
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


def choose(x, t, e, y, size):
    splits = list(StratifiedKFold(4, shuffle=True, random_state=13).split(x, e))
    profiles = [(1,) * size]
    if size == 4:
        profiles += [(1, 1, 4, 1), (4, 1, 1, 1), (1, 1, 1, 4), (1, 4, 1, 1)]
    grid = []
    for weights in profiles:
        for factor in (1, 4, 16, 64):
            scores = [fit(x, t, e, y, a, b, weights, factor)[0] for a, b in splits]
            grid.append(dict(weights=weights, factor=factor,
                             c=float(np.average([s["c"] for s in scores], weights=[s["pairs"] for s in scores])),
                             nll=float(np.mean([s["nll"] for s in scores]))))
    return sorted(grid, key=lambda r: (-r["c"], r["nll"]))


def evaluate(features, ref, edges, folder, fold, old, verify=True):
    blocks = v.four_blocks(features.astype(float))
    t, e = [np.concatenate(pair) for pair in zip(ref["train"], ref["val"])]
    y = np.asarray(base.discretize_labels(t, edges))
    n = len(ref["train"][0])
    tr, va = np.arange(n), np.arange(n, len(t))
    scores, delta = {}, {}
    for name, keys in v.HEADS.items():
        x = np.hstack([blocks[k] for k in keys])
        baseline = old["scores"][name] if not verify else fit(x, t, e, y, tr, va, (1,) * len(keys), 1)[0]
        if any(abs(baseline[k] - old["scores"][name][k]) > 1e-6 for k in ("c", "nll")):
            raise ValueError((fold, name, baseline, old["scores"][name]))
        grid = choose(x[:n], t[:n], e[:n], y[:n], len(keys))
        base.publish(folder / (name + "_cv.json"), grid)
        best = grid[0]
        scores[name], params = fit(x, t, e, y, tr, va, best["weights"], best["factor"])
        np.savez(folder / (name + ".npz"), keys=keys, **params)
        delta[name] = {k: scores[name][k] - baseline[k] for k in ("c", "nll")}
        print(fold, name, best, scores[name], flush=True)
    return dict(scores=scores, baseline=old["scores"], change=delta, gap=.68-scores["four"]["c"],
                paired={k: scores["four"][k]-scores["single_fusion"][k] for k in ("c", "nll")})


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
        print(f, old["scores"], flush=True)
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
                    for k in ("c", "nll")} for name in v.HEADS}
    summary = dict(macro=macro, seconds=time.monotonic()-start, folds=results)
    base.publish(root / "summary.json", summary)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
