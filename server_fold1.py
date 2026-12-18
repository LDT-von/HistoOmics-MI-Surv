"""Use the 5090's DSS development inputs with the pinned single-C pilot."""
import hashlib
import json
from pathlib import Path
import sys

import pilot
import numpy as np
import torch

import os

CANCER = os.environ.get("DSS_CANCER", "blca")
if CANCER not in ("blca", "skcm", "hnsc"):
    raise ValueError(CANCER)
ROOT = Path("/data1/decur_runs/MULTICANCER_5FOLD_INPUTS") / (CANCER + "_fold1")
NAME = "SingleC_3C_F1_B32_P256_E20"


def inputs():
    base = pilot.base
    manifest = ROOT / "manifest.csv"
    reference = ROOT / "survival_reference.csv"
    if "DSS" not in json.loads((ROOT / "metadata.json").read_text())["endpoint"]:
        raise ValueError("Expected DSS")
    cohort = base.load_stream_manifest(manifest, "single_view", include_test=False)
    try:
        labels = base.read_reference(reference, cohort)
        train, val = cohort["train"], cohort["val"]
        if set(train["ids"]).intersection(val["ids"]):
            raise ValueError("Patient overlap")
        scaler = base.fit_rna_scaler(train["rna"], "clamp")
        rna = base.transform_rna(torch.cat([train["rna"], val["rna"]]), scaler)
        bags = train["bags"] + val["bags"]
        if any(b.n_patches < 1 or b.feature_dim != 1024 for b in bags):
            raise ValueError("Invalid UNI input")
        print("Short bags sampled with repetition", sum(b.n_patches < 256 for b in bags))
        print("train/val/events/RNA", len(train["ids"]), len(val["ids"]),
              int(labels["val"][1].sum()), rna.size(1), flush=True)
        rows = [pilot.train.s.read_rows(b, np.arange(256) * b.n_patches // 256, "cpu")
                for b in bags]
        patches = torch.stack(rows)
        digest = hashlib.sha256()
        for tensor in (patches, rna):
            digest.update(tensor.contiguous().numpy().tobytes())
        return patches, rna, scaler, [labels["train"], labels["val"]], digest.hexdigest()
    finally:
        base.close(cohort)


def main():
    pilot.NAME = NAME
    pilot.GRID = ((32, 256),)
    pilot.HERE = pilot.HERE / CANCER
    if "--smoke" in sys.argv:
        pilot.main()
        return
    pilot.CACHE_SHA = pilot.base.digest(ROOT / "manifest.csv")
    pilot.inputs = inputs
    pilot.main()
    if "--run" in sys.argv:
        sys.argv[1:] = ["--verify"]
        pilot.main()
        folder = pilot.HERE / "runs" / NAME / pilot.base.digest(Path(sys.argv[0]))[:12] / "b32_p256"
        report = json.loads((folder / "report.json").read_text())
        print("Verified", report["key"], report["seconds"], report["peak_mib"])
        print((folder / "metrics.csv").read_text())
        output = pilot.HERE.parent / "scores"
        output.mkdir(exist_ok=True)
        (output / (CANCER + ".tsv")).write_text((folder / "metrics.csv").read_text().replace(",", "\t"))
