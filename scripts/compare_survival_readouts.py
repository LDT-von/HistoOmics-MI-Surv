"""Paired head ablations. Both local and server caches put all training rows first."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from sksurv.metrics import concordance_index_censored
from threadpoolctl import threadpool_limits
import torch

from cancer_parity import dct_bin_edges, discretize_labels, discrete_nll, discrete_survival, dct_risk
from scripts.paired_c_bootstrap import paired_interval
from survival_readout import CLS, FOUR, COMBINED, DIRECT, RIDGE, feature_blocks, fit_readout

ARMS = {
    "discrete_four": (FOUR, "discrete"),
    "shared_four": (FOUR, "shared"),
    "cox_four": (FOUR, "cox"),
    "cox_four_without_pc1": ({k + "_residual": 0.25 for k in CLS}, "cox"),
    "cox_fusion": ({"fusion": 1.0}, "cox"),
    "cox_wsi_cls": ({"wsi_cls": 1.0}, "cox"),
    "cox_rna_cls": ({"rna_cls": 1.0}, "cox"),
    "cox_synergy": ({"synergy": 1.0}, "cox"),
    "cox_wsi": ({"mean": 0.5, "std": 0.5}, "cox"),
    "cox_rna": ({"rna": 1.0}, "cox"),
    "discrete_direct": (DIRECT, "discrete"),
    "cox_direct": (DIRECT, "cox"),
    "cox_combined": (COMBINED, "cox"),
}


def metrics(z, t, e, labels):
    logits = torch.as_tensor(z)
    nll = discrete_nll(logits, torch.as_tensor(labels), torch.as_tensor(1 - e), alpha=0.5)
    risk = dct_risk(discrete_survival(logits).numpy())
    c, yes, no, tied, _ = concordance_index_censored(e.astype(bool), t, risk)
    return dict(c=float(c), nll=float(nll), pairs=int(yes + no + tied), risk_sd=float(risk.std())), risk


def geometry(train):
    centered = {k: train[k].astype(float) - train[k].astype(float).mean(0) for k in CLS}
    kernels = {k: x @ x.T for k, x in centered.items()}

    def cka(a, b):
        a, b = kernels[a], kernels[b]
        return float((a * b).sum() / max(1e-16, np.linalg.norm(a) * np.linalg.norm(b)))

    return dict(
        fusion_wsi_cka=cka("fusion", "wsi_cls"),
        fusion_rna_cka=cka("fusion", "rna_cls"),
        fusion_synergy_cka=cka("fusion", "synergy"),
        **{
            f"{k}_pc1_fraction": float(np.linalg.eigvalsh(x)[-1] / max(1e-16, np.trace(x)))
            for k, x in kernels.items()
        },
        **{
            f"{k}_effective_rank": float(np.trace(x) ** 2 / max(1e-16, (x * x).sum()))
            for k, x in kernels.items()
        },
    )


def remove_first_pc(x, n):
    """Subtract each patient's projection onto the first training component."""
    z = np.asarray(x, dtype=float) - np.mean(x[:n], axis=0, dtype=float)
    values, vectors = np.linalg.eigh(z[:n] @ z[:n].T)
    if values[-1] <= 1e-12:
        return z
    pc = (z[:n].T @ vectors[:, -1]) / np.sqrt(values[-1])
    return z - (z @ pc)[:, None] * pc


def compare(cache, save_dir=None):
    n = cache["train_size"]
    t, e, four, rna, mean, std = [
        np.asarray(cache[k]) for k in ("time", "event", "four", "rna", "mean", "std")
    ]
    edges = dct_bin_edges(t[:n], e[:n], 4)
    labels = discretize_labels(t, edges)
    blocks = feature_blocks(four, rna, mean, std)
    blocks.update({k + "_residual": remove_first_pc(blocks[k], n) for k in CLS})
    train = {k: x[:n] for k, x in blocks.items()}
    val = {k: x[n:] for k, x in blocks.items()}
    base = np.asarray(cache["logits"])
    if base.shape != (len(t) - n, 4):
        raise ValueError("Expected validation-only baseline logits")
    scores, risks = {}, dict(time=t[n:], event=e[n:])
    scores["original"], risks["original"] = metrics(base, t[n:], e[n:], labels[n:])
    if "train_logits" in cache:
        scores["original"]["train_c"] = metrics(cache["train_logits"], t[:n], e[:n], labels[:n])[0]["c"]
    for arm, (weights, objective) in ARMS.items():
        readout = fit_readout(train, t[:n], e[:n], labels[:n], weights, objective=objective)
        scores[arm], risks[arm] = metrics(readout.predict(val), t[n:], e[n:], labels[n:])
        scores[arm]["train_c"] = metrics(readout.predict(train), t[:n], e[:n], labels[:n])[0]["c"]
        if save_dir is not None and arm in ("cox_combined", "cox_four", "cox_direct"):
            np.savez(
                save_dir / f"{arm}.npz",
                intercept=readout.intercept,
                edges=edges,
                **{f"center_{k}": x for k, x in readout.centers.items()},
                **{f"coef_{k}": x for k, x in readout.coefficients.items()},
            )
    if save_dir is not None:
        np.savez(save_dir / "validation.npz", **risks)
    return dict(
        train_size=n,
        val_size=len(t) - n,
        val_events=int(e[n:].sum()),
        ssl_epochs=cache["ssl_epochs"],
        geometry_weight=cache.get("geometry_weight", 0.),
        prognosis_guided=cache.get("prognosis_guided", False),
        seed=cache["seed"],
        train_geometry=geometry(train),
        scores=scores,
    ), risks


def summarize(results, predictions):
    mean = {}
    for name in results[0]["scores"]:
        rows = [r["scores"][name] for r in results]
        c = np.array([r["c"] for r in rows])
        ref = np.array([r["scores"]["original"]["c"] for r in results])
        mean[name] = dict(
            c=float(c.mean()),
            sd=float(c.std(ddof=1)) if len(c) > 1 else None,
            nll=float(np.mean([r["nll"] for r in rows])),
            delta_c=float((c - ref).mean()),
            wins=int((c > ref).sum()),
        )
        if all("train_c" in row for row in rows):
            mean[name]["train_c"] = float(np.mean([r["train_c"] for r in rows]))
    cis = {}
    for a, b in [
        ("original", "cox_combined"),
        ("original", "cox_four"),
        ("original", "cox_direct"),
        ("cox_four", "cox_four_without_pc1"),
        ("discrete_direct", "cox_direct"),
        ("cox_rna", "cox_direct"),
        ("cox_wsi", "cox_direct"),
        ("cox_four", "cox_combined"),
        ("cox_direct", "cox_combined"),
    ]:
        cis[f"{b}_minus_{a}"] = paired_interval(
            [dict(time=p["time"], event=p["event"], baseline=p[a], candidate=p[b]) for p in predictions]
        )
    return dict(ridge=RIDGE, folds=results, macro=mean, paired_c=cis)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    torch.set_num_threads(2)
    args.out.mkdir(parents=True, exist_ok=False)
    records, predictions, seen = [], [], set()
    with threadpool_limits(limits=1):
        for fold in range(5):
            cache = torch.load(
                args.cache / f"fold_{fold}.pt", map_location="cpu", weights_only=True, mmap=True
            )
            if cache["ssl_epochs"] != 20 or len(cache["history"]) != 15:
                raise ValueError("Primary local comparison requires 20+15 four-CLS runs")
            n = cache["train_size"]
            val = set(cache["indices"][n:].tolist())
            if seen & val or sorted(cache["indices"].tolist()) != list(range(379)):
                raise ValueError("Invalid local validation partition")
            seen.update(val)
            dest = args.out / f"fold_{fold}"
            dest.mkdir()
            record, risks = compare(cache, dest)
            records.append(record)
            predictions.append(risks)
            print(fold, {k: round(v["c"], 4) for k, v in record["scores"].items()}, flush=True)
        settings = {(r["seed"], r["ssl_epochs"], r["geometry_weight"], r["prognosis_guided"]) for r in records}
        if len(seen) != 379 or len(settings) != 1:
            raise ValueError("Incomplete or mixed experiment")
        summary = summarize(records, predictions)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary["macro"], indent=2))


if __name__ == "__main__":
    main()
