"""Aggregate-only BLCA tables and figures, also usable offline from one summary.json."""
import argparse
import csv
import json
import math
import os
from pathlib import Path
from statistics import fmean, stdev
import tempfile

LIMIT, FOLDS = 100, (1, 3)
ARCH = ("Baseline", "E11", "E10", "E9", "E5")
MECH = ("E12", "E13", "E14", "E5")
LABELS = ARCH + MECH[:-1]
COLORS = dict(zip(LABELS, ("#242c36", "#377cca", "#14846b", "#7953aa", "#cd3c39",
                          "#3378ba", "#13846c", "#8662a7", "#bf7310")))
STYLES = dict(zip(LABELS, ("--", "-.", "-", ":", "-", "--", "-.", "-", ":")))
DIAGNOSTICS = {"transfer_error": "Reproduction error D", "spread": "Spread V",
               "full_hsic_wsi": "Full-kernel HSIC / WSI", "full_hsic_rna": "Full-kernel HSIC / RNA",
               "transfer_grad_wsi": "WSI gradient norm", "transfer_grad_rna": "RNA gradient norm",
               "miib": "MIIB loss", "synergy_loss": "Transfer loss"}
PAIRS = (("E5","Baseline"), ("E10","E11"), ("E9","E11"), ("E5","E9"),
         ("E5","E12"), ("E5","E13"), ("E14","E5"))


def summarize(points):
    if [r["epoch"] for r in points] != list(range(1, LIMIT+1)):
        raise ValueError("Incomplete or unordered epoch scores")
    if not all(0 <= r["c_index"] <= 1 and 0 <= r["nll"] < math.inf and
               r["factor"] in (.25, 1.) and r["alpha"] in (.5, 2.) for r in points):
        raise ValueError("Invalid Four scores or hyperparameters")

    def peak(rows):
        return max(rows, key=lambda x: (x["c_index"], -x["epoch"]))

    return dict(best=peak(points), peak5=peak(points[4::5]), last=points[-1],
                last10={k: fmean(r[k] for r in points[-10:]) for k in ("c_index", "nll")})


def aggregate(records, histories, config, sha):
    summary, epochs, diagnostics, deltas = [], [], [], []
    for label in LABELS:
        pair = [records.get((label, f)) for f in FOLDS]
        if not all(pair):
            continue
        per_fold = [summarize(points) for points in pair]
        for mode in per_fold[0]:
            left, right = [stats[mode] for stats in per_fold]
            summary.append(dict(arm=label, selection=mode,
                                fold1_epoch=left.get("epoch", "91-100"), fold3_epoch=right.get("epoch", "91-100"),
                                fold1_c=left["c_index"], fold3_c=right["c_index"],
                                mean_c=fmean([left["c_index"], right["c_index"]]),
                                fold1_nll=left["nll"], fold3_nll=right["nll"],
                                mean_nll=fmean([left["nll"], right["nll"]])))
        for i, (left, right) in enumerate(zip(*pair, strict=True), 1):
            row = dict(arm=label, epoch=i)
            for k in ("c_index", "nll", "factor", "alpha"):
                vals = left[k], right[k]
                row["fold1_"+k], row["fold3_"+k] = vals
                if k in ("c_index", "nll"):
                    row["mean_"+k], row["sd_"+k] = fmean(vals), stdev(vals)
            epochs.append(row)
            if label == "Baseline":
                continue
            logs = [histories[label, fold][i-1] for fold in FOLDS]
            stat = dict(arm=label, epoch=i)
            for k in (*DIAGNOSTICS, "hsic_wsi", "hsic_rna", "lr", "loss", "backbone_loss"):
                vals = [r[k] for r in logs]
                stat["fold1_"+k], stat["fold3_"+k] = vals
                stat["mean_"+k] = fmean(vals)
            diagnostics.append(stat)
    if not epochs:
        raise ValueError("Both folds of at least one arm are required for a mean")
    indexed = {(r["arm"], r["epoch"]): r for r in epochs}
    for left, right in PAIRS:
        if (left, 1) in indexed and (right, 1) in indexed:
            for i in range(1, LIMIT+1):
                a, b = indexed[left, i], indexed[right, i]
                deltas.append(dict(left=left, right=right, epoch=i, **{
                    k: a[k]-b[k] for k in ("fold1_c_index", "fold3_c_index", "mean_c_index",
                                          "fold1_nll", "fold3_nll", "mean_nll")}))
    return dict(config=config, bundle=sha, complete=len(epochs) == len(LABELS)*LIMIT,
                warning="Validation only. Peak selection is optimistic. Fold SD is descriptive.",
                summary=summary, epochs=epochs, diagnostics=diagnostics, deltas=deltas)


def decision(data):
    if not data["complete"]:
        return None
    last = [r for r in data["summary"] if r["selection"] == "last"]
    late = {r["arm"]: r["mean_c"] for r in data["summary"] if r["selection"] == "last10"}
    if len(last) != len(LABELS) or set(late) != set(LABELS):
        raise ValueError("Incomplete comparisons")
    ordered = sorted(last, key=lambda r: (-r["mean_c"], -late[r["arm"]], r["mean_nll"], r["arm"]))
    base = next(r for r in last if r["arm"] == "Baseline")
    top = ordered[0]
    return dict(candidate=top["arm"], validation_only=True, primary="mean C at epoch 100",
                tie_break="mean C 91-100, lower mean NLL 100, label",
                wins_both=all(top[f"fold{f}_c"] > base[f"fold{f}_c"] for f in FOLDS),
                ranked=ordered)


def draw(data, folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    folder.mkdir(exist_ok=True, parents=True)
    index = {label: [r for r in data["epochs"] if r["arm"] == label] for label in LABELS}
    specs = data["config"]["arms"]
    labels = {k: f'{k}  {v["label"]}' for k, v in specs.items()}
    labels["Baseline"] = "E5  original S"
    x = list(range(1, LIMIT+1))

    def style(ax):
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#bcc7cd")
        ax.tick_params(length=0, colors="#455665", pad=6)
        ax.grid(axis="y", linewidth=.6, color="#dfe6ea")
        ax.set_axisbelow(True)
        ax.set_xticks([1, 20, 40, 60, 80, 100])
        ax.set_xlim(1, LIMIT)
        ax.yaxis.set_major_locator(MaxNLocator(6))

    def store(fig, name):
        for ext in ("png", "pdf"):
            fig.savefig(folder/f"{name}.{ext}", dpi=200, facecolor="white", bbox_inches="tight", pad_inches=.20)
        plt.close(fig)

    def line(ax, label, values, caption):
        ax.plot(x, values, color=COLORS[label], label=caption, linestyle=STYLES[label],
                linewidth=2.15 if label == "E5" else 1.45, zorder=5 if label == "E5" else 3)

    for family, group in (("Architecture", ARCH), ("Interaction ablations", MECH)):
        active = [label for label in group if index[label]]
        if len(active) < 2:
            continue
        for metric, title in (("c_index", "Validation C-index"), ("nll", "Validation NLL")):
            for view in ("fold1", "fold3", "mean"):
                fig, ax = plt.subplots(figsize=(11, 4.9))
                fig.subplots_adjust(right=.72, left=.08, bottom=.15, top=.86)
                style(ax)
                for label in active:
                    values = [r[view+"_"+metric] for r in index[label]]
                    caption = labels[label]
                    if metric == "c_index":
                        i = LIMIT - 1
                        caption += f"\n{values[i]:.4f}  at epoch {i+1}"
                        ax.scatter(i+1, values[i], color=COLORS[label], s=32, zorder=7, edgecolors="white")
                    if view == "mean":
                        sd = [r["sd_"+metric] for r in index[label]]
                        ax.fill_between(x, [a-b for a, b in zip(values, sd)], [a+b for a, b in zip(values, sd)],
                                        color=COLORS[label], alpha=.066, linewidth=0)
                    line(ax, label, values, caption)
                which = "Mean of folds 1 and 3" if view == "mean" else "Fold "+view[-1]
                ax.set_title(f"{title}   /   {family}   /   {which}", loc="left", pad=16, fontweight="bold")
                ax.set_xlabel("Self-supervised epoch", labelpad=9)
                ax.legend(loc="center left", bbox_to_anchor=(1.02, .5), fontsize=9,
                          frameon=False, labelspacing=1.3, handlelength=3)
                note = "BLCA   /   UNI   /   DSS"
                if view == "mean":
                    note += "     •     Shading shows ±1 fold SD"
                if metric == "c_index":
                    note += "     •     Markers show epoch 100"
                fig.text(.08, .002, note, color="#536372", fontsize=9)
                store(fig, f"{family.split()[0].lower()}_{view}_{metric}")

    delta = [r for r in data["deltas"] if r["right"] == "Baseline"]
    if delta:
        fig, ax = plt.subplots(figsize=(10, 4.4), layout="constrained")
        style(ax)
        ax.axhline(0, color="#526271", linewidth=.9)
        for k, color, ls in (("fold1", "#3177a9", "--"), ("fold3", "#8870b7", "-."), ("mean", "#bf3a37", "-")):
            ax.plot(x, [r[k+"_c_index"] for r in delta], label=k, color=color, linestyle=ls,
                    linewidth=2.1 if k == "mean" else 1.2)
        ax.set_title("Paired validation C-index difference   /   E5 new C minus original S",
                     loc="left", pad=16, fontweight="bold")
        ax.set_xlabel("Self-supervised epoch")
        ax.legend(frameon=False, ncol=3)
        store(fig, "paired_delta")

    fig, axes = plt.subplots(4, 2, figsize=(12, 11))
    for ax, (k, title) in zip(axes.flat, DIAGNOSTICS.items(), strict=True):
        style(ax)
        for label in MECH:
            values = [r["mean_"+k] for r in data["diagnostics"] if r["arm"] == label]
            if values:
                line(ax, label, values, labels[label])
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
    fig.suptitle("Transfer diagnostics   /   Mean of folds 1 and 3", x=.07, ha="left", fontweight="bold")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.5, .956),
               ncol=5, frameon=False, fontsize=9)
    fig.subplots_adjust(left=.08, right=.97, top=.89, bottom=.06, hspace=.48, wspace=.24)
    fig.supxlabel("Self-supervised epoch", fontsize=10)
    store(fig, "mechanisms")


def export(root, records, histories, config, sha):
    data = aggregate(records, histories, config, sha)
    data["phase5"] = decision(data)
    dest = root/"summary"
    dest.mkdir(exist_ok=True)
    figures = root/"figures"
    figures.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        work = Path(tmp)
        for k in ("epochs", "summary", "diagnostics", "deltas"):
            rows = data[k]
            with (work/(k+".csv")).open("w", encoding="utf8", newline="") as fp:
                writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            os.replace(work/(k+".csv"), dest/(k+".csv"))
        (work/"summary.json").write_text(json.dumps(data, indent=2, allow_nan=False), encoding="utf8")
        os.replace(work/"summary.json", dest/"summary.json")
        try:
            draw(data, work/"figures")
        except ImportError as exc:
            print("Figures pending. Use synergy8_reports.py with Matplotlib on the summary.", exc, flush=True)
        else:
            for path in (work/"figures").iterdir():
                os.replace(path, figures/path.name)
    print("Exported", len(data["epochs"])*2, "fold scores. Complete =", data["complete"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    draw(json.loads(args.summary.read_text(encoding="utf8")), args.output)
