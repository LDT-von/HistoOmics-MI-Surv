"""Fit a deterministic direct WSI-RNA survival model on a DSS manifest, without SSL."""

import argparse
from contextlib import contextmanager
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from threadpoolctl import threadpool_limits

from cancer_parity import dct_bin_edges, discretize_labels, discrete_survival
from cancer_parity_bag import BudgetedPatientBag
from cancer_rna import fit_rna_scaler, transform_rna
from cancer_stream_data import load_stream_manifest, stream_cohort_fingerprint
from comparison_fold0 import close, digest, read_reference, save_predictions
from comparison_miib import load_patches
from scripts.compare_survival_readouts import metrics
from survival_readout import DIRECT, MODALITIES, RIDGE, fit_equal_late, fit_readout, Readout


def predict_saved(path, raw_rna, mean, std):
    """Inputs use the training gene order and the same real-patch UNI statistics."""
    with np.load(path, allow_pickle=False) as data:
        if raw_rna.ndim != 2 or raw_rna.shape[1:] != data["rna_mean"].shape:
            raise ValueError("Unexpected RNA width")
        if mean.shape != std.shape or mean.shape != (len(raw_rna), len(data["center_mean"])):
            raise ValueError("Inconsistent WSI shapes")
        rna = (np.asarray(raw_rna, dtype=np.float32) - data["rna_mean"]) / data["rna_scale"]
        model = Readout(
            {k: data[f"center_{k}"] for k in DIRECT},
            {k: data[f"coef_{k}"] for k in DIRECT},
            data["intercept"],
        )
        return model.predict(dict(rna=rna.clip(-5, 5), mean=mean, std=std))


@contextmanager
def input_blocks(manifest, reference_path, patches):
    """Share the same verified raw-feature path between training and queue comparisons."""
    with manifest.open(encoding="utf-8-sig", newline="") as f:
        if any(row["split"].strip().lower() not in ("train", "val") for row in csv.DictReader(f)):
            raise ValueError("Expected train and validation inputs only")
    hashes = dict(manifest=digest(manifest), survival_reference=digest(reference_path))
    cohort = load_stream_manifest(manifest, "single_view", include_test=False)
    try:
        hashes["cohort_input"] = stream_cohort_fingerprint(cohort, "single_view")
        ref = read_reference(reference_path, cohort)
        edges = dct_bin_edges(*ref["train"], 4)
        scaler = fit_rna_scaler(cohort["train"]["rna"], "clamp")
        blocks = {}
        for split in ("train", "val"):
            group = cohort[split]
            rna = transform_rna(group["rna"], scaler).clamp(-5.0, 5.0)
            means, stds = [], []
            for src in group["bags"]:
                bag = BudgetedPatientBag(src, patches, "eval", 3)
                x = load_patches([bag], torch.tensor([0]), patches, torch.device("cpu"))[0][0]
                std, mean = torch.std_mean(x, dim=0, unbiased=False)
                means.append(mean)
                stds.append(std)
                src.close()  # No later read needs this patient's memory-mapped slides.
            blocks[split] = dict(
                mean=torch.stack(means).numpy(), std=torch.stack(stds).numpy(), rna=rna.numpy()
            )
        for group in cohort.values():
            for bag in group["bags"]:
                bag.assert_unchanged()
        if (
            digest(manifest) != hashes["manifest"]
            or digest(reference_path) != hashes["survival_reference"]
        ):
            raise ValueError("Input files changed during extraction")
        yield cohort, ref, edges, scaler, blocks, hashes
    finally:
        close(cohort)


def run(manifest, reference_path, patches, dest, fusion="joint"):
    if fusion not in ("joint", "late_equal"):
        raise ValueError("Unexpected fusion setting")
    with input_blocks(manifest, reference_path, patches) as data:
        cohort, ref, edges, scaler, blocks, hashes = data
        y = {k: discretize_labels(t, edges) for k, (t, _) in ref.items()}
        if fusion == "joint":
            model = fit_readout(blocks["train"], *ref["train"], y["train"], DIRECT)
        else:
            model = fit_equal_late(blocks["train"], *ref["train"], y["train"])
        z = model.predict(blocks["val"])
        val, _ = metrics(z, *ref["val"], y["val"])
        train, _ = metrics(model.predict(blocks["train"]), *ref["train"], y["train"])
        dest.mkdir(parents=True, exist_ok=False)
        ck = dest / "direct_cox.npz"
        np.savez(
            ck,
            intercept=model.intercept,
            fusion=fusion,
            edges=edges,
            patches=patches,
            rna_mean=scaler["rna_mean"].numpy(),
            rna_scale=scaler["rna_scale"].numpy(),
            **{f"center_{k}": v for k, v in model.centers.items()},
            **{f"coef_{k}": v for k, v in model.coefficients.items()},
        )
        pred = predict_saved(
            ck, cohort["val"]["rna"].numpy(), blocks["val"]["mean"], blocks["val"]["std"]
        )
        np.testing.assert_allclose(pred, z, rtol=0, atol=1e-6)
        save_predictions(
            dest / "direct_val_predictions.csv",
            cohort["val"]["ids"],
            discrete_survival(torch.from_numpy(z)).numpy(),
        )
        report = dict(
            endpoint="DSS",
            objective="ridge_cox_breslow",
            ridge=RIDGE,
            patch_budget=patches,
            input_sha256=hashes,
            checkpoint_sha256=digest(ck),
            fusion=fusion,
            block_weights=DIRECT if fusion == "joint" else MODALITIES,
            log_risk_weights=None if fusion == "joint" else {"rna": 0.5, "wsi": 0.5},
            validation=val,
            train=train,
            train_patients=len(y["train"]),
            val_patients=len(y["val"]),
            val_events=int(ref["val"][1].sum()),
        )
        (dest / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--survival-reference", type=Path, required=True)
    parser.add_argument("--patches", type=int, default=4096)
    parser.add_argument("--fusion", choices=("joint", "late_equal"), default="joint")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.patches < 1 or args.out.exists():
        parser.error("Use a positive patch count and a new output directory")
    torch.set_num_threads(2)
    with threadpool_limits(limits=1):
        run(args.manifest, args.survival_reference, args.patches, args.out, args.fusion)
