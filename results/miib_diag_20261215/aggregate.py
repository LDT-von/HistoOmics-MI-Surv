"""Read-only aggregation of existing BLCA 2-4 training histories. No model, no data, no GPU."""
import json
from pathlib import Path

RUNS = {
    "r100": Path("/data1/HistoOmics-offdiag234.3LUIVM1X/offdiag234"),
    "r500": Path("/data1/HistoOmics-offdiag500.DYIgsUl7/offdiag234"),
    "rotate": Path("/data1/HistoOmics-rotate234.ir9HRyIJ/rotate234"),
}
KEYS = ["loss", "fixed_train_loss", "miib", "alignment", "synergy_alignment", "entropy",
        "synergy_entropy", "diversity", "geometry", "original_geometry", "offdiag",
        "mean_grad_norm", "lr", "ema", "stale", "trend"]
PROBES = (1, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100)
out = {}


def stats(values):
    return dict(mean=sum(values) / len(values), min=min(values), max=max(values))


for name, root in RUNS.items():
    out[name] = {}
    for fold in (2, 3, 4):
        rows = [json.loads(l) for l in open(root / f"fold{fold}" / "history.jsonl") if json.loads(l).get("stage") == "ssl"]
        report = json.load(open(root / f"fold{fold}" / "report.json"))
        selected = report["ssl"]["selected_epoch"]
        last = rows[-1]["epoch"]
        probe = sorted(set(PROBES) | {last, selected})
        table = {}
        for ep in probe:
            row = next((r for r in rows if r["epoch"] == ep), None)
            if row is not None:
                table[ep] = {k: row.get(k) for k in KEYS if k in row}
        tail = [r["loss"] for r in rows[-10:]]
        mean = sum(tail) / len(tail)
        out[name][fold] = dict(
            epochs_available=len(rows), selected_epoch=selected, stop=report["ssl"]["stop"],
            scores=report["scores"]["four"], probes=table,
            first10_loss=stats([r["loss"] for r in rows[:10]]),
            e41_50_loss=stats([r["loss"] for r in rows if 41 <= r["epoch"] <= 50]),
            last10_loss=stats(tail),
            last10_sd=(sum((x - mean) ** 2 for x in tail) / (len(tail) - 1)) ** 0.5,
        )
Path("/data1/HistoOmics-MI-Surv/results/miib_diag_20261215").mkdir(parents=True, exist_ok=True)
Path("/data1/HistoOmics-MI-Surv/results/miib_diag_20261215/loss_history.json").write_text(json.dumps(out, indent=1))
print("wrote", sum(len(v) for v in out.values()), "fold summaries")
