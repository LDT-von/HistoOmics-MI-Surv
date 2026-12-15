"""Read only aggregate telemetry and completed reports. No patient records."""
import csv
import json
import sys
from pathlib import Path
from statistics import mean, median


def lines(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s.strip()]


def utilization(samples, windows):
    # The GPU uses its own sampling interval. This is approximate, especially near boundaries.
    rows = [r for r in samples if any(a <= float(r["time"]) < b for a,b in windows)]
    result = dict(samples=len(rows))
    for key in ("gpu_pct", "memory_mib", "power_w"):
        stream = [float(row[key]) for row in rows if row.get(key) not in (None, "")]
        if stream:
            result[key] = dict(mean=round(mean(stream),2), peak=max(stream), valid=len(stream))
    return result


def summarize(root, samples):
    summary = json.loads((root / "summary.json").read_text())
    if [a["fold"] for a in summary["folds"]] != [2,3,4]:
        raise ValueError("Expected all three folds")
    perf = json.loads((root / "fold2" / "benchmark.json").read_text())
    speed = {key: round(value["patients_per_second"]/perf["original8"]["patients_per_second"],3)
             for key,value in perf.items()}
    reports = []
    for row in summary["folds"]:
        folder = root / f"fold{row['fold']}"
        if json.loads((folder/"report.json").read_text()) != row:
            raise ValueError("Fold summary mismatch")
        epochs = lines(folder / "history.jsonl")
        phases = lines(folder / "timing.jsonl")
        if len(epochs) != row["ssl"]["epochs"] or epochs[-1]["steps"] != row["ssl"]["steps"]:
            raise ValueError("Incomplete training history")
        update = [(h["start"], h["updates_end"]) for h in epochs]
        monitoring = [(h["updates_end"], h["end"]) for h in epochs]
        reports.append(dict(fold=row["fold"], epochs=len(epochs), steps=epochs[-1]["steps"],
            seconds=row["seconds"], batch=epochs[-1]["batch"], cache_mib=row["ssl"]["cache_mib"],
            peak_allocated_mib=row["ssl"]["peak_allocated_mib"], median_epoch_s=median(h["seconds"] for h in epochs),
            training_s=sum(h["train_seconds"] for h in epochs),
            monitoring_s=sum(h["monitor_seconds"] for h in epochs),
            checkpoint_and_log_s=sum(h["seconds"]-h["train_seconds"]-h["monitor_seconds"] for h in epochs),
            train_patients_per_s=sum(h["patients"] for h in epochs)/sum(h["train_seconds"] for h in epochs),
            phases_s={p["phase"]: p["seconds"] for p in phases},
            update_gpu=utilization(samples,update), monitoring_and_save_gpu=utilization(samples,monitoring),
            baseline=row["references"]["r100"], scores=row["scores"]["four"],
            change=row["changes"]["r100"], ci=row["paired_vs_r100_ci95"], gap=row["gap"]))
        if "coverage" in row["ssl"]:
            reports[-1]["coverage"] = row["ssl"]["coverage"]
        if "fixed16" in row["references"]:
            reports[-1]["fixed16"] = dict(baseline=row["references"]["fixed16"],
                change=row["changes"]["fixed16"], ci=row["paired_vs_fixed16_ci95"])
    macro = {metric: mean(row["scores"][metric] for row in reports) for metric in ("c","nll")}
    if any(abs(macro[k]-summary["macro"]["four"][k]) > 1e-10 for k in macro):
        raise ValueError("Macro mismatch")
    return dict(folds=reports, macro=macro, seconds=summary["seconds"], benchmark=perf,
                speed_ratio_vs_original8=speed,
                macro_change={k: mean(row["change"][k] for row in reports) for k in macro})


if __name__ == "__main__":
    if sys.argv[1:] not in ([], ["noon234"], ["rotate234"]):
        raise ValueError("Unknown experiment")
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "noon234")
    with Path("gpu234.csv").open(newline="") as handle:
        result = summarize(root, list(csv.DictReader(handle)))
    text = json.dumps(result, allow_nan=False, indent=2)
    with (root/"performance.json").open("x") as out:
        out.write(text+"\n")
    print(text)
