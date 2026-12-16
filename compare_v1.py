"""Read-only comparison of two completed validation runs. No patient files required."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean


V1 = "BLCA_5Fold_Shared4096_B16_E100_ValPeak5"
NEW = V1 + "_synergy-transfer"
V1_SHA = "170aee38a9533ea7cb5dd4cfe412e45ad098d8c96771d6680bae7d90373edd12"
METRICS = ("c", "nll")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def load_run(root, name, sha):
    folder = root / name
    summary = json.loads((folder / "summary.json").read_text(encoding="utf8"))
    config, rows = summary["config"], summary["folds"]
    require(config["name"] == name and config["test_evaluated"] is False
            and config["selection"] == "exploratory_val_peak_earliest_tie"
            and config["score_interval"] == 5 and config["max_epochs"] == 100
            and [r["fold"] for r in rows] == list(range(5)), "Expected completed ValPeak5 validation")
    fingerprints = []
    for i, row in enumerate(rows):
        fold = folder / f"fold{i}"
        report = json.loads((fold / "report.json").read_text(encoding="utf8"))
        key = report["key"]
        require(key["config"] == config and key["fold"] == i and key["bundle"] == sha
                and report["result"] == row, f"Unexpected package or report in {fold}")
        ssl = row["ssl"]
        require(ssl["epochs"] == 100 and ssl["steps"] == 1900 and ssl["draws"] == row["train"]*100
                and ssl["batch_sizes"] == [16]*18 + [row["train"]-288] and row["train"] in (303, 304, 305),
                f"Bad training schedule in {fold}")
        fingerprints.append((key["data"], key["torch"], row["train"], row["val"], row["events"]))
        curve = fold / "curve.csv"
        require(hashlib.sha256(curve.read_bytes()).hexdigest() == report["files"]["curve.csv"],
                f"Curve hash mismatch in {fold}")
        with curve.open(encoding="utf8", newline="") as fp:
            points = [(int(p["epoch"]), float(p["c_index"]), float(p["nll"])) for p in csv.DictReader(fp)]
        require([p[0] for p in points] == list(range(5, 101, 5))
                and all(0 <= c <= 1 and 0 <= nll < math.inf for _, c, nll in points), f"Bad curve in {fold}")
        peak = max(points, key=lambda p: (p[1], -p[0]))
        require(peak == (ssl["selected_epoch"], row["scores"]["c"], row["scores"]["nll"])
                and points[-1] == (row["final"]["epoch"], row["final"]["scores"]["c"],
                                   row["final"]["scores"]["nll"]), f"Bad peak or final epoch in {fold}")
    for label, selected in (("exploratory_val_peak_macro", rows),
                            ("fixed_epoch100_macro", [r["final"] for r in rows])):
        for k in METRICS:
            mean = fmean(r["scores"][k] for r in selected)
            require(math.isclose(mean, summary[label][k]["mean"], abs_tol=1e-12, rel_tol=1e-12),
                    f"Inconsistent {label} mean for {k}")
    return config, fingerprints, rows


def compare(root):
    package = Path(__file__).with_name(NEW + ".pyz")
    sha = hashlib.sha256(package.read_bytes()).hexdigest()
    old_cfg, old_data, old = load_run(root, V1, V1_SHA)
    new_cfg, new_data, new = load_run(root, NEW, sha)
    extra = new_cfg.get("synergy_transfer", {})
    require(new_cfg == dict(old_cfg, name=NEW, synergy_transfer=extra)
            and extra.get("readout") == ["fusion_cls", "wsi_cls", "rna_cls", "clean_synergy"],
            "Experiment configuration mismatch")
    require(old_data == new_data and all(x[0] and x[1] for x in old_data), "Input or runtime mismatch")
    result = {"validation_only": True, "delta": "new minus v1", "new_bundle": sha}
    for label in ("exploratory_val_peak", "fixed_epoch100"):
        folds = []
        for left, right in zip(old, new, strict=True):
            if label == "fixed_epoch100":
                a, b = left["final"], right["final"]
                epochs = [a["epoch"], b["epoch"]]
            else:
                a, b = left, right
                epochs = [x["ssl"]["selected_epoch"] for x in (a, b)]
            record = dict(fold=left["fold"], v1_epoch=epochs[0], new_epoch=epochs[1])
            for metric in METRICS:
                x, y = a["scores"][metric], b["scores"][metric]
                record.update({f"v1_{metric}": x, f"new_{metric}": y, f"delta_{metric}": y-x})
            folds.append(record)
        macro = {k: fmean(r[k] for r in folds) for k in folds[0] if k.endswith(("_c", "_nll"))}
        result[label] = dict(folds=folds, macro=macro, c_improved_folds=sum(r["delta_c"] > 0 for r in folds))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Directory containing both named run directories")
    print(json.dumps(compare(parser.parse_args().root), indent=2, allow_nan=False))
