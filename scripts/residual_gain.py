"""BLCA fixed-offset ablation. Fit a residual on the training fold only.

The baseline is the fixed direct Cox readout. Each residual uses four times
the baseline ridge penalty and unit training trace per patient. No validation
outcome participates in either fit. Both fits use the same training patients.
"""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy.optimize import minimize
from sksurv.metrics import concordance_index_censored
from threadpoolctl import threadpool_limits
import torch

from cancer_parity import dct_bin_edges, discretize_labels
from survival_readout import DIRECT, FOUR, _cox_risk_sets, feature_blocks, fit_readout
from scripts.paired_c_bootstrap import paired_interval

MAIN = 0.03
RESIDUAL = 4 * MAIN


def linear_gram(blocks, weights, n):
    """Return all-to-training Gram matrix, using training-only means and scales."""
    gram = np.zeros((len(next(iter(blocks.values()))), n), dtype=np.float64)
    for key, weight in weights.items():
        x = np.asarray(blocks[key], dtype=np.float64)
        z = x - x[:n].mean(axis=0)
        scale2 = np.square(z[:n]).sum() / n
        gram += (z @ z[:n].T) * (weight / max(scale2, 1e-12))
    return gram


def product_gram(blocks, n):
    """Tensor-product features via the Hadamard product of two linear kernels."""
    path = linear_gram(blocks, {"mean": 0.5, "std": 0.5}, n)
    rna = linear_gram(blocks, {"rna": 1.0}, n)
    product = path * rna
    centered = product - product[:n].mean(axis=0)
    centered -= centered.mean(axis=1, keepdims=True)
    return centered / max(np.trace(centered[:n]) / n, 1e-12)


def fit_residual(gram, train_time, train_event, offset, ridge=RESIDUAL):
    """Compute an additive predictor with the direct log-risk constrained to coefficient one."""
    n = len(train_time)
    if (
        gram.shape != (len(offset), n)
        or len(train_event) != n
        or n == 0
        or len(offset) < n
        or not np.isfinite(gram).all()
        or not np.isfinite(offset).all()
        or not np.isfinite(ridge)
        or ridge <= 0
        or not np.isin(train_event, [0, 1]).all()
        or not np.any(train_event)
        or not np.isfinite(train_time).all()
    ):
        raise ValueError("Invalid training fold, ridge or features")
    eig, vec = np.linalg.eigh(gram[:n])
    keep = eig > max(1e-12, eig[-1] * 1e-12)
    if not keep.any():
        return np.zeros_like(offset)
    # Coordinates in the training span, equivalent to L2 in the original feature space.
    design = gram @ (vec[:, keep] / np.sqrt(eig[keep]))
    train = design[:n]
    loss = _cox_risk_sets(np.asarray(train_time), np.asarray(train_event, dtype=np.float64))

    def objective(beta):
        value, grad = loss(offset[:n] + train @ beta)
        return value + 0.5 * ridge * (beta @ beta), train.T @ grad + ridge * beta

    result = minimize(
        objective,
        np.zeros(train.shape[1]),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 180, "gtol": 1e-8, "ftol": 1e-12},
    )
    if not result.success or not np.isfinite(result.fun):
        raise RuntimeError(f"Residual failed to converge: {result.message}")
    return design @ result.x


def predict(blocks, train_time, train_event):
    """Use raw log risks. Constants such as the first-bin logit bias cancel."""
    n = len(train_time)
    train = {k: v[:n] for k, v in blocks.items()}
    edges = dct_bin_edges(train_time, train_event, 4)
    labels = discretize_labels(train_time, edges)
    main = fit_readout(train, train_time, train_event, labels, DIRECT, ridge=MAIN)
    offset = main.predict(blocks)[:, 0]
    offset = offset - offset[:n].mean()
    scores = {"direct": offset}
    for key, gram in (
        ("plus_cls", linear_gram(blocks, FOUR, n)),
        ("plus_product", product_gram(blocks, n)),
    ):
        scores[key] = offset + fit_residual(gram, train_time, train_event, offset)
    return scores


def concordance(t, e, risk):
    return float(concordance_index_censored(e.astype(bool), t, risk)[0])


def run(cache):
    seen, folds, predictions = set(), [], []
    configs = set()
    for i in range(5):
        data = torch.load(cache / f"fold_{i}.pt", mmap=True, weights_only=True, map_location="cpu")
        n = data["train_size"]
        configs.add(
            (data["seed"], data.get("geometry_weight", 0.0), data.get("prognosis_guided", False))
        )
        order = data["indices"].tolist()
        if (
            sorted(order) != list(range(379))
            or seen.intersection(order[n:])
            or len(configs) != 1
            or data["ssl_epochs"] != 20
        ):
            raise ValueError(
                "Expected mutually exclusive development folds and consistent 20-epoch settings"
            )
        seen.update(order[n:])
        t, e = data["time"].numpy(), data["event"].numpy()
        blocks = feature_blocks(*(data[k].numpy() for k in ("four", "rna", "mean", "std")))
        scores = predict(blocks, t[:n], e[:n])
        row = dict(fold=i, n_val=len(t) - n, n_events=int(e[n:].sum()))
        for key, r in scores.items():
            row[key] = dict(
                c=concordance(t[n:], e[n:], r[n:]),
                train_c=concordance(t[:n], e[:n], r[:n]),
                residual_sd=float((r[n:] - scores["direct"][n:]).std()),
            )
        folds.append(row)
        predictions.append(dict(time=t[n:], event=e[n:], **{k: r[n:] for k, r in scores.items()}))
    if len(seen) != 379:
        raise ValueError("Validation folds must cover all patients")
    macro = {
        key: float(np.mean([row[key]["c"] for row in folds]))
        for key in ("direct", "plus_cls", "plus_product")
    }
    intervals = {}
    for key in ("plus_cls", "plus_product"):
        intervals[key] = paired_interval(
            [
                dict(time=p["time"], event=p["event"], baseline=p["direct"], candidate=p[key])
                for p in predictions
            ],
            seed=3,
            repeats=2000,
        )
        intervals[key]["wins"] = sum(row[key]["c"] > row["direct"]["c"] for row in folds)
    seed, geometry_weight, guided = configs.pop()
    return dict(
        protocol=dict(
            main_ridge=MAIN,
            residual_ridge=RESIDUAL,
            ssl_epochs=20,
            seed=seed,
            geometry_weight=geometry_weight,
            prognosis_guided=guided,
            baseline="Fixed in-sample direct Cox offset with coefficient 1",
            plus_cls="Add ridge Cox on four frozen pre-projection CLS blocks",
            plus_product="Add ridge Cox on centered WSI times RNA tensor product",
            inference="Within-fold, fixed-prediction paired patient bootstrap",
        ),
        macro_c=macro,
        paired_vs_direct=intervals,
        folds=folds,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=Path("outputs/dss20_s3"))
    parser.add_argument("--out", type=Path, default=Path("outputs/residual_gain"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        report = run(args.cache)
    args.out.mkdir(parents=True, exist_ok=False)
    text = json.dumps(report, indent=2, allow_nan=False)
    (args.out / "summary.json").write_text(text + "\n", encoding="utf-8")
    print(text)
