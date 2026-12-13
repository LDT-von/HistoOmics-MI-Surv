"""Summarize complete paired runs without pooling patients or selecting seeds."""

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
    scores = report.get("scores")
    if not isinstance(scores, dict) or not _REQUIRED.issubset(scores):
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
    parser.add_argument("--root", type=Path, required=True)
    root = parser.parse_args().root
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
