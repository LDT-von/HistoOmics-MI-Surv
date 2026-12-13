"""Compare CPU-only Cox models to archived epoch-15 MIIB predictions on exact DSS folds."""

import argparse
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from sksurv.metrics import concordance_index_censored
from threadpoolctl import threadpool_limits
import torch

from cancer_parity import dct_risk, discretize_labels
from comparison_fold0 import digest
from comparison_miib import PROBE_FEATURES
from scripts.compare_survival_readouts import metrics
from scripts.paired_c_bootstrap import paired_interval
from scripts.replay_survival_queue import identify_inputs, jobs
from scripts.train_direct_cox import input_blocks
from survival_readout import DIRECT, MODALITIES, RIDGE, fit_equal_late, fit_readout


def archived_risks(path, ids, time, event, result, epoch):
    """Use the saved final curves. No early-epoch scores enter fitting or ranking."""
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    by_id = {row["patient_id"]: row for row in rows}
    if len(rows) != len(by_id) or len(set(ids)) != len(ids) or set(ids) != set(by_id):
        raise ValueError("Unexpected validation roster")
    s = np.array([[float(by_id[i][f"survival_bin_{j}"]) for j in range(4)] for i in ids])
    if not np.isfinite(s).all() or np.any(np.diff(s, axis=1) > 0) or s.min() < 0 or s.max() > 1:
        raise ValueError("Invalid survival probabilities")
    risk = dct_risk(s)
    np.testing.assert_allclose([float(by_id[i]["risk"]) for i in ids], risk, atol=1e-6, rtol=0)
    c, yes, no, tied, _ = concordance_index_censored(event.astype(bool), time, risk)
    np.testing.assert_allclose(c, result["Harrell_C"], atol=1e-8, rtol=0)
    nll = float(result["NLL"])
    if not np.isfinite(nll) or nll < 0:
        raise ValueError("Invalid reported NLL")
    if "validation_history" in result:
        final = result["validation_history"][-1]
        if final["epoch"] != epoch:
            raise ValueError("Expected the last epoch")
        np.testing.assert_allclose([c, nll], [final["c_index"], final["nll"]], atol=1e-6, rtol=0)
    return dict(c=float(c), nll=nll, pairs=int(yes + no + tied)), risk


def evaluate_fold(folder, report, inputs):
    result = report["results"]["four"]
    if (
        report["endpoint"] != "DSS"
        or report["rna_scaling"] != "clamp"
        or tuple(result["feature_order"]) != PROBE_FEATURES
        or "prognosis_guidance" in report["ssl"]
    ):
        raise ValueError("Unexpected original MIIB settings")
    h = report["input_sha256"]
    source = folder / "four_val_predictions.csv"
    csv_sha = digest(source)
    with input_blocks(
        inputs[h["manifest"]], inputs[h["survival_reference"]], report["patch_budget"]
    ) as data:
        cohort, ref, edges, _, blocks, hashes = data
        if any(h[k] != v for k, v in hashes.items()):
            raise ValueError("Original input fingerprints differ")
        train, val = (list(cohort[split]["ids"]) for split in ("train", "val"))
        if (
            len(train) != report["train_patients"]
            or len(val) != report["validation_patients"]
            or int(ref["val"][1].sum()) != report["validation_events"]
            or blocks["train"]["mean"].shape[1] != report["pathology_width"]
        ):
            raise ValueError("Fold size, WSI width or event count inconsistent with report")
        np.testing.assert_array_equal(edges, np.asarray(report["bin_edges"], dtype=float))
        time, event = ref["val"]
        scores, pred = {}, dict(time=time, event=event)
        scores["original"], pred["original"] = archived_risks(
            source, val, time, event, result, report["probe_epochs"]
        )
        if csv_sha != digest(source):
            raise ValueError("Validation file changed")
        target = discretize_labels(ref["train"][0], edges)
        labels = discretize_labels(time, edges)
        for k, w in {**MODALITIES, "direct": DIRECT, "late_equal": None}.items():
            args = (blocks["train"], *ref["train"], target)
            model = fit_equal_late(*args) if w is None else fit_readout(*args, w)
            scores[k], pred[k] = metrics(model.predict(blocks["val"]), time, event, labels)
        record = dict(
            fold=report["fold"],
            input_sha256=hashes,
            original_curve_sha256=csv_sha,
            val_size=len(val),
            val_events=int(event.sum()),
            scores=scores,
        )
        roster = {}
        for key, ids in [("train", train), ("val", val)]:
            for patient, t, e in zip(ids, *ref[key]):
                if patient in roster:
                    raise ValueError("Duplicate patient")
                roster[patient] = (float(t), float(e))
        return record, pred, roster, val


def summarize_group(rows, predictions):
    arms = list(rows[0]["scores"])
    macro = {
        a: {k: float(np.mean([r["scores"][a][k] for r in rows])) for k in ("c", "nll")} for a in arms
    }
    paired = {}
    for a, b in [
        ("original", "direct"),
        ("original", "late_equal"),
        ("direct", "late_equal"),
        ("rna", "direct"),
        ("wsi", "direct"),
        ("rna", "late_equal"),
        ("wsi", "late_equal"),
    ]:
        delta = paired_interval(
            [dict(time=p["time"], event=p["event"], baseline=p[a], candidate=p[b]) for p in predictions]
        )
        np.testing.assert_allclose(delta["delta"], macro[b]["c"] - macro[a]["c"], atol=1e-12)
        delta["wins"] = sum(r["scores"][b]["c"] > r["scores"][a]["c"] for r in rows)
        paired[f"{b}_minus_{a}"] = delta
    return dict(macro=macro, paired=paired, folds=rows)


def compare(groups, inputs, out):
    out.mkdir(parents=True, exist_ok=False)
    results = {}
    for cancer, group in sorted(groups.items()):
        if set(group) != set(range(5)):
            raise ValueError("Expected five folds")
        patients, held_out, rows, preds = None, set(), [], []
        for i, (folder, report) in sorted(group.items()):
            row, pred, roster, val = evaluate_fold(folder, report, inputs)
            if patients is None:
                patients = roster
            if patients != roster or held_out.intersection(val):
                raise ValueError("Overlapping validation or inconsistent patient outcomes")
            held_out.update(val)
            rows.append(row)
            preds.append(pred)
            print(cancer, i, {k: round(s["c"], 4) for k, s in row["scores"].items()}, flush=True)
        if held_out != set(patients):
            raise ValueError("Missing validation patients")
        results[cancer] = summarize_group(rows, preds)
        (out / f"{cancer}.json").write_text(
            json.dumps(results[cancer], indent=2, allow_nan=False) + "\n"
        )
    macro_c = {
        key: float(np.mean([d["macro"][key]["c"] for d in results.values()]))
        for key in next(iter(results.values()))["macro"]
    }
    summary = dict(ridge=RIDGE, original_nll_source="report", macro_c=macro_c, cancers=results)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, required=True)
    p.add_argument("--inputs", type=Path, required=True, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--features", choices=("uni", "uni2-h"), default="uni")
    p.add_argument("--cancers", nargs="+")
    args = p.parse_args()
    torch.set_num_threads(2)
    groups = jobs(args.runs, args.features, args.cancers)
    inputs = identify_inputs(args.inputs, [p for group in groups.values() for p in group.values()])
    with threadpool_limits(limits=1):
        print(compare(groups, inputs, args.out)["macro_c"])
