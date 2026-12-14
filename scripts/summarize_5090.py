"""Inspect one paired report or summarize complete grids without pooling patients."""

import argparse
import json
import math
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile

_SEEDS = (13, 29)
_CELLS = [(f, s) for f in range(5) for s in _SEEDS]
_PAIRS = {
    "matched_joint": "control_joint",
    "matched_branch_late": "control_branch_late",
}
_REQUIRED = {*_PAIRS, *_PAIRS.values(), "late", "direct", "wsi", "rna"}
_METRICS = ("c", "nll")
_SINGLE_METHODS = _REQUIRED | {
    "matched_four", "control_four", "matched_branch_joint", "control_branch_joint"
}


def _validate(report):
    if not isinstance(report, dict):
        raise ValueError("Each report must be an object")
    for key in ("cancer", "encoder", "protocol", "data_hash"):
        value = report.get(key)
        if not isinstance(value, str) or not value.strip() or "/" in value or "\\" in value:
            raise ValueError(f"Invalid {key}")
    for key in ("fold", "seed", "val_size", "val_events"):
        if type(report.get(key)) is not int:
            raise ValueError(f"Invalid integer {key}")
    if (report["fold"], report["seed"]) not in _CELLS:
        raise ValueError("Expected folds 0 through 4 and seeds 13 or 29")
    if report["val_size"] < 2 or not 1 <= report["val_events"] <= report["val_size"]:
        raise ValueError("Invalid validation counts")
    _validate_scores(report.get("scores"), _REQUIRED)


def _validate_scores(scores, required):
    if not isinstance(scores, dict) or not required.issubset(scores):
        raise ValueError("Missing required scores")
    for name, values in scores.items():
        if (
            not isinstance(name, str)
            or not re.fullmatch(r"[\w.+-]+", name)
            or not isinstance(values, dict)
        ):
            raise ValueError("Invalid score entry")
        for key in _METRICS:
            x = values.get(key)
            if type(x) not in (int, float) or not math.isfinite(x) or (key == "c" and not 0 <= x <= 1):
                raise ValueError(f"Invalid {key} score")


def _metrics(scores, methods):
    return {
        name: {k: scores[name][k] for k in _METRICS}
        for name in sorted(methods.intersection(scores))
    }


def _delta(a, b):
    return {k: a[k] - b[k] for k in _METRICS}


def _single_budget(scores):
    pairs = [(name, base) for name, ctrl in _PAIRS.items() for base in (ctrl, "direct", "late", "rna")]
    pairs.extend([
        ("direct", "rna"), ("late", "rna"), ("matched_four", "control_four"),
        ("matched_branch_joint", "control_branch_joint"),
    ])
    return dict(
        scores=_metrics(scores, _SINGLE_METHODS),
        comparisons={
            f"{a}_vs_{b}": _delta(scores[a], scores[b])
            for a, b in pairs if a in scores and b in scores
        },
    )


def single_report(report):
    """Read aggregate metrics only. A single report never contributes a macro or win count."""
    _validate(report)
    out = {k: report[k] for k in ("encoder", "cancer", "fold", "seed", "val_size", "val_events")}
    if "train_size" in report or "train_changed" in report:
        n, changed = report.get("train_size"), report.get("train_changed")
        if type(n) is not int or type(changed) is not int or not 0 < changed <= n:
            raise ValueError("Invalid training counts")
        out.update(train_size=n, train_changed=changed)
    out["delta_definition"] = "First minus second. Higher C and lower NLL are better. One fold and seed only."
    out.update(_single_budget(report["scores"]))
    if "small_scores" in report:
        small = report["small_scores"]
        _validate_scores(small, _REQUIRED)
        out["first_bag"] = _single_budget(small)
        out["large_minus_first_bag"] = {
            k: _delta(out["scores"][k], out["first_bag"]["scores"][k])
            for k in out["scores"] if k in out["first_bag"]["scores"]
        }
        # The RNA-only readout uses identical inputs at both pathology budgets.
        if any(abs(x) > 1e-8 for x in out["large_minus_first_bag"]["rna"].values()):
            raise ValueError("RNA-only scores changed across pathology budgets")
    if "probe_scores" in report:
        probe = report["probe_scores"]
        _validate_scores(probe, {"matched", "control"})
        out["probe_scores"] = _metrics(probe, {"matched", "control"})
        out["probe_matched_vs_control"] = _delta(probe["matched"], probe["control"])
    return out


def _mean(values):
    values = list(values)
    return math.fsum(values) / len(values)


def _stat(values, metric, paired):
    by_fold = [_mean(values[f, s] for s in _SEEDS) for f in range(5)]
    result = dict(
        mean=_mean(by_fold),
        per_seed={str(s): _mean(values[f, s] for f in range(5)) for s in _SEEDS},
        per_fold=by_fold,
        per_seed_fold={str(s): [values[f, s] for f in range(5)] for s in _SEEDS},
    )
    if paired:
        direction = 1 if metric == "c" else -1
        result["wins"] = sum(direction * x > 0 for x in by_fold)
        result["ties"] = sum(x == 0 for x in by_fold)
        result["wins_per_seed"] = {
            str(s): sum(direction * values[f, s] > 0 for f in range(5)) for s in _SEEDS
        }
    return result


def _cancer(rows):
    methods = sorted(set.intersection(*(set(scores) for scores in rows.values())))

    def evaluate(method, baseline=None):
        result = {}
        for key in _METRICS:
            values = {
                cell: row[method][key] - (row[baseline][key] if baseline else 0)
                for cell, row in rows.items()
            }
            result[key] = _stat(values, key, baseline is not None)
        return result

    comparisons = {
        f"{method}_vs_{baseline}": evaluate(method, baseline)
        for method, control in _PAIRS.items()
        for baseline in (control, "late", "direct")
    }
    return dict(scores={name: evaluate(name) for name in methods}, comparisons=comparisons)


def _macro(cancers):
    if not cancers:
        return None
    result = {"cancer_count": len(cancers)}
    for section in ("scores", "comparisons"):
        names = sorted(set.intersection(*(set(c[section]) for c in cancers.values())))
        result[section] = {}
        for name in names:
            block = result[section][name] = {}
            for key in _METRICS:
                rows = [c[section][name][key] for c in cancers.values()]
                block[key] = dict(
                    mean=_mean(row["mean"] for row in rows),
                    per_seed={str(s): _mean(row["per_seed"][str(s)] for row in rows) for s in _SEEDS},
                )
                if section == "comparisons":
                    direction = 1 if key == "c" else -1
                    block[key]["winning_cancers"] = sum(direction * row["mean"] > 0 for row in rows)
    return result


def summarize(reports):
    """Use complete 5 x 2 grids only. Deltas are candidate minus baseline for both metrics."""
    groups = defaultdict(dict)
    metadata = {}
    protocol = encoder = None
    for row in reports:
        _validate(row)
        if protocol is None:
            protocol, encoder = row["protocol"], row["encoder"]
        if (row["protocol"], row["encoder"]) != (protocol, encoder):
            raise ValueError("Cannot mix protocols or encoders")
        name, f, s = row["cancer"].lower(), row["fold"], row["seed"]
        if (f, s) in groups[name]:
            raise ValueError("Duplicate cancer, fold and seed")
        info = (row["data_hash"], row["val_size"], row["val_events"])
        if metadata.setdefault((name, f), info) != info:
            raise ValueError("Inconsistent data hash or validation counts across seeds")
        groups[name][f, s] = row["scores"]
    cancers, progress = {}, {}
    for name, rows in sorted(groups.items()):
        missing = [dict(fold=f, seed=s) for f, s in _CELLS if (f, s) not in rows]
        counts = Counter(method for row in rows.values() for method in row)
        progress[name] = dict(
            reports=len(rows),
            expected=len(_CELLS),
            complete=not missing,
            missing=missing,
            score_reports=dict(sorted(counts.items())),
        )
        if not missing:
            cancers[name] = _cancer(rows)
    return dict(
        protocol=protocol,
        encoder=encoder,
        progress=dict(
            reports=sum(len(rows) for rows in groups.values()),
            complete_count=len(cancers),
            incomplete_count=len(groups) - len(cancers),
            per_cancer=progress,
        ),
        cancers=cancers,
        macro=_macro(cancers),
        delta_definition="Candidate minus baseline. Higher C and lower NLL win. Wins use seed-mean folds.",
    )


def _main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--root", type=Path, help="Update summary.json for a run directory")
    source.add_argument("--report", type=Path, help="Read one report.json and print single-run deltas only")
    args = parser.parse_args()
    if args.report is not None:
        report = json.loads(args.report.read_text(encoding="utf-8"))
        print(json.dumps(single_report(report), allow_nan=False, indent=2))
        return
    root = args.root
    if not root.is_dir():
        parser.error("Expected an existing run directory")
    reports = []
    for path in sorted(root.glob("*_fold*/s*/report.json")):
        report = json.loads(path.read_text(encoding="utf-8"))
        _validate(report)
        folder = f"{report['cancer']}_fold{report['fold']}"
        if path.parent.parent.name != folder or path.parent.name != f"s{report['seed']}":
            raise ValueError("Report identity does not match its directory")
        reports.append(report)
    summary = summarize(reports)
    payload = json.dumps(summary, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    temp = NamedTemporaryFile(mode="w", encoding="utf-8", dir=root, prefix=".summary-", delete=False)
    try:
        with temp:
            temp.write(payload)
            temp.flush()
            os.fsync(temp.fileno())
        os.replace(temp.name, root / "summary.json")
    finally:
        Path(temp.name).unlink(missing_ok=True)
    progress = summary["progress"]
    print(
        f"{progress['reports']} reports, {progress['complete_count']} complete cancers, "
        f"{progress['incomplete_count']} incomplete cancers"
    )


if __name__ == "__main__":
    _main()
