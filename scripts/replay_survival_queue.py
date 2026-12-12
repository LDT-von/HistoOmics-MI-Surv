"""Read-only replay of last MIIB checkpoints, then fit paired training-only survival heads."""

import argparse
import csv
import json
import os
from pathlib import Path
import re
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from scripts.audit_four_cls_head import verify_last
from scripts.compare_survival_readouts import compare, summarize, metrics
from cancer_parity import dct_bin_edges, discretize_labels
from cancer_parity_bag import BudgetedPatientBag
from cancer_rna import transform_rna
from cancer_stream_data import load_stream_manifest, stream_cohort_fingerprint
from comparison_fold0 import close, digest, read_reference
from comparison_miib import FullQueryMIIB, PROBE_FEATURES, load_patches
from cancer_parity import discrete_survival


def identify_inputs(roots, reports):
    needed = {r["input_sha256"][k] for _, r in reports for k in ("manifest", "survival_reference")}
    found = {}
    for root in roots:
        if not root.is_dir():
            raise FileNotFoundError(root)
        for path in root.rglob("*.csv"):
            if not any(s in path.name.lower() for s in ("manifest", "reference")):
                continue
            key = digest(path)
            if key in needed:
                found.setdefault(key, path)
    if needed - found.keys():
        raise ValueError(
            f"Missing {len(needed - found.keys())} input hashes. Include original manifest "
            "and survival_reference directories in --inputs. First missing hash: "
            + sorted(needed - found.keys())[0]
        )
    return found


def jobs(root, features, cancers, geometry_weight=0.0):
    groups = {}
    for path in sorted(root.rglob("report.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        if report.get("pathology_features") != features or "four" not in report.get("results", {}):
            continue
        label = report["fold"].lower()
        match = re.search(r"([a-z]+)[_/ -]fold[_-]?(\d+)(?:$|[_/-])", label)
        if not match:
            raise ValueError(f"Cannot parse cancer and fold from {label} in {path}")
        cancer, index = match[1], int(match[2])
        if cancers and cancer not in cancers:
            continue
        group = groups.setdefault(cancer, {})
        if index in group:
            raise ValueError(f"Duplicate {cancer} fold {index}")
        if (
            report["ssl"]["epochs"] != 20
            or report["probe_epochs"] != 15
            or report["initialization_seed"] != 3
            or report["patch_budget"] != 4096
            or report.get("stage_one_method") != ("miib_geometry" if geometry_weight else None)
            or report["ssl"].get("geometry_weight", 0.) != geometry_weight
            or report["patient_batch_size"] != 8
            or report["schedule_seed"] != 3
        ):
            raise ValueError(f"Unexpected queue protocol at {path}")
        group[index] = path.parent, report
    if not groups or (cancers and set(groups) != set(cancers)):
        raise ValueError("No matching complete reports for one or more requested cancers")
    for cancer, group in groups.items():
        if set(group) != set(range(5)):
            raise ValueError(f"Incomplete {cancer} folds. Select complete cohorts with --cancers")
    return groups


@torch.no_grad()
def extract(run, report, manifest, reference_path, device):
    result = report["results"]["four"]
    hashes = report["input_sha256"]
    ck = run / "checkpoint_last.pt"
    if (
        report["endpoint"] != "DSS"
        or report["rna_scaling"] != "clamp"
        or tuple(result["feature_order"]) != PROBE_FEATURES
        or digest(ck) != report["checkpoint_sha256"]
        or digest(manifest) != hashes["manifest"]
        or digest(reference_path) != hashes["survival_reference"]
    ):
        raise ValueError("Unexpected protocol, checkpoint or input identity")
    with manifest.open(encoding="utf-8-sig", newline="") as f:
        if any(r["split"].strip().lower() not in ("train", "val") for r in csv.DictReader(f)):
            raise ValueError("Only train and val rows allowed")
    state = torch.load(ck, map_location="cpu", weights_only=True)
    if (
        state["epoch"] != report["probe_epochs"]
        or state.get("geometry_weight", 0.) != report["ssl"].get("geometry_weight", 0.)
        or state["num_patches"] != report["patch_budget"]
        or state["model_kwargs"]["width"] != report["pathology_width"]
    ):
        raise ValueError("Unexpected checkpoint settings")
    model = FullQueryMIIB(**state["model_kwargs"])
    model.load_state_dict(state.pop("model_state"), strict=True)
    model.to(device).eval().requires_grad_(False)
    cohort = load_stream_manifest(manifest, "single_view", include_test=False)
    try:
        if stream_cohort_fingerprint(cohort, "single_view") != hashes["cohort_input"]:
            raise ValueError("Cohort contents differ from the training report")
        ref = read_reference(reference_path, cohort)
        edges = dct_bin_edges(*ref["train"], 4)
        np.testing.assert_array_equal(edges, state["bin_edges"])
        ids = {s: list(cohort[s]["ids"]) for s in ("train", "val")}
        features, means, stds, omics = [], [], [], []
        for s in ("train", "val"):
            rna = transform_rna(cohort[s]["rna"], state["rna_scaler"])
            omics.append(rna)
            for i, src in enumerate(cohort[s]["bags"]):
                bag = BudgetedPatientBag(src, report["patch_budget"], "eval", 3)
                p = load_patches([bag], torch.tensor([0]), report["patch_budget"], device)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    features.append(model.four_cls(p, rna[i : i + 1].to(device)).float().cpu())
                means.append(p[0][0].mean(0).cpu())
                stds.append(p[0][0].std(0, unbiased=False).cpu())
                src.close()  # Keep only pooled features when replaying large cohorts.
        for group in cohort.values():
            for bag in group["bags"]:
                bag.assert_unchanged()
    finally:
        close(cohort)
    four = torch.cat(features)
    head = state["four_probe_state"] if "four_probe_state" in state else state["probe_state"]
    n = len(ids["train"])
    train_z, z = [
        torch.nn.functional.linear(
            x.to(device), head["weight"].to(device), head["bias"].to(device)
        ).cpu()
        for x in (four[:n], four[n:])
    ]
    scores, _ = metrics(z, *ref["val"], discretize_labels(ref["val"][0], edges))
    verify_last(
        run,
        ids["val"],
        result,
        dict(c_index=scores["c"], nll=scores["nll"]),
        discrete_survival(z).numpy(),
    )
    return dict(
        train_size=n,
        time=np.concatenate([ref[s][0] for s in ids]),
        event=np.concatenate([ref[s][1] for s in ids]),
        four=four,
        rna=torch.cat(omics),
        mean=torch.stack(means),
        std=torch.stack(stds),
        logits=z,
        train_logits=train_z,
        seed=report["initialization_seed"],
        ssl_epochs=report["ssl"]["epochs"],
    ), ids


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", required=True, type=Path, help="A queue root or one fold directory")
    parser.add_argument("--inputs", required=True, type=Path, nargs="+")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--features", choices=["uni", "uni2-h"], default="uni")
    parser.add_argument("--cancers", nargs="+")
    parser.add_argument("--geometry-weight", type=float, default=0.,
                        help="Require this exact geometry weight throughout the replay queue")
    parser.add_argument("--single", action="store_true", help="One report only, for a replay check")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    if args.single:
        report = json.loads((args.runs / "report.json").read_text(encoding="utf-8"))
        groups = {"single": {0: (args.runs, report)}}
    else:
        groups = jobs(args.runs, args.features, args.cancers, args.geometry_weight)
    inputs = identify_inputs(args.inputs, [pair for group in groups.values() for pair in group.values()])
    args.out.mkdir(parents=True, exist_ok=False)
    summary = {}
    with threadpool_limits(limits=1):
        for cancer, group in sorted(groups.items()):
            records, predictions, seen, universe = [], [], set(), None
            for i, (run, r) in sorted(group.items()):
                print(f"Replaying {cancer} {i} at {run}", flush=True)
                h = r["input_sha256"]
                cache, ids = extract(
                    run,
                    r,
                    inputs[h["manifest"]],
                    inputs[h["survival_reference"]],
                    torch.device(args.device),
                )
                roster = set(ids["train"] + ids["val"])
                if universe is None:
                    universe = roster
                if (
                    len(roster) != len(cache["time"])
                    or universe != roster
                    or seen.intersection(ids["val"])
                ):
                    raise ValueError("Fold rosters differ or validation sets overlap")
                seen.update(ids["val"])
                dest = args.out / cancer / f"fold_{i}"
                dest.mkdir(parents=True)
                record, preds = compare(cache, dest)
                record.update(
                    geometry_weight=r["ssl"].get("geometry_weight", 0.),
                    stage_one_method=r.get("stage_one_method", "miib"),
                    prognosis_guided="prognosis_guidance" in r["ssl"],
                    fold=r["fold"],
                    features=r["pathology_features"],
                    input_sha256=h,
                    checkpoint_sha256=r["checkpoint_sha256"],
                )
                (dest / "scores.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
                records.append(record)
                predictions.append(preds)
                print({k: round(v["c"], 4) for k, v in record["scores"].items()}, flush=True)
            if not args.single and seen != universe:
                raise ValueError("Incomplete validation coverage")
            summary[cancer] = summarize(records, predictions)
            (args.out / cancer / "summary.json").write_text(
                json.dumps(summary[cancer], indent=2, allow_nan=False) + "\n"
            )
    overall = {
        arm: float(np.mean([s["macro"][arm]["c"] for s in summary.values()]))
        for arm in next(iter(summary.values()))["macro"]
    }
    report = dict(cancers=list(summary), macro_c=overall, results=summary)
    (args.out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(overall)


if __name__ == "__main__":
    main()
