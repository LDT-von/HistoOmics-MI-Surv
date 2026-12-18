"""Use the 5090's DSS development inputs with the pinned single-C pilot."""
import atexit
import json
from pathlib import Path
import sys

import pilot
import torch

import os

CANCER = os.environ.get("DSS_CANCER", "blca")
if CANCER not in ("blca", "skcm", "hnsc"):
    raise ValueError(CANCER)
ROOT = Path("/data1/decur_runs/MULTICANCER_5FOLD_INPUTS") / (CANCER + "_fold1")
NAME = "AddOnly_3C_F1_B16B32_P4096_E60"


class Bags:
    device = torch.device("cuda:0")

    def __init__(self, sources):
        self.sources = sources
        self.shape = (len(sources), 4096, 1024)
        self.fixed = None

    def size(self, axis):
        return self.shape[axis]

    def sample(self, indices, epoch):
        rows = []
        for i in indices:
            src = self.sources[int(i)]
            chosen = pilot.train.s.indices(src.n_patches, int(i), epoch)
            rows.append(pilot.train.s.read_rows(src, chosen, self.device).unsqueeze(0))
        return rows

    def split(self, size):
        if self.fixed is None:
            self.fixed = self.sample(range(len(self.sources)), None)
        for start in range(0, len(self.sources), size):
            yield self.fixed[start:start+size]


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
        print("Short bags retained", sum(b.n_patches < 4096 for b in bags))
        print("train/val/events/RNA", len(train["ids"]), len(val["ids"]),
              int(labels["val"][1].sum()), rna.size(1), flush=True)
        fingerprint = base.stream_cohort_fingerprint(cohort, "single_view")
        atexit.register(base.close, cohort)
        return Bags(bags), rna, scaler, [labels["train"], labels["val"]], fingerprint
    except BaseException:
        base.close(cohort)
        raise


def main():
    pilot.net.READOUTS = {k: pilot.net.READOUTS[k] for k in ("FWRC_add", "WRC_add")}
    pilot.EPOCHS = tuple(range(1, 61))
    pilot.NAME = NAME
    batch = int(os.environ.get("DSS_BATCH", "32"))
    if batch not in (16, 32):
        raise ValueError(batch)
    pilot.GRID = ((batch, 4096),)
    pilot.HERE = pilot.HERE / CANCER
    if "--smoke" in sys.argv:
        pilot.main()
        return
    pilot.CACHE_SHA = pilot.base.digest(ROOT / "manifest.csv")
    data = inputs()
    pilot.inputs = lambda: data
    pilot.main()
    if "--run" in sys.argv:
        sys.argv[1:] = ["--verify"]
        pilot.main()
        folder = pilot.HERE / "runs" / NAME / pilot.base.digest(Path(sys.argv[0]))[:12] / f"b{batch}_p4096"
        report = json.loads((folder / "report.json").read_text())
        print("Verified", report["key"], report["seconds"], report["peak_mib"])
        output = pilot.HERE.parent / "scores60"
        output.mkdir(exist_ok=True)
        (output / f"{CANCER}_b{batch}.tsv").write_text((folder / "metrics.csv").read_text().replace(",", "\t"))
