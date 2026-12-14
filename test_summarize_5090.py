"""Synthetic paired-grid tests for the CPU-only report aggregator."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.summarize_5090 import single_report, summarize


def _grid(name="blca", base=0.5):
    rows = []
    for f in range(5):
        for seed in (13, 29):
            d = (f - 1) / 64 if seed == 13 else 1 / 64
            scores = {
                "matched_joint": dict(c=base + d, nll=1 - d),
                "matched_branch_late": dict(c=base - d, nll=1 + d),
            }
            for method in (
                "control_joint",
                "control_branch_late",
                "late",
                "direct",
                "wsi",
                "rna",
                "other",
            ):
                scores[method] = dict(c=base, nll=1.0)
            rows.append(
                dict(
                    cancer=name,
                    fold=f,
                    seed=seed,
                    encoder="uni",
                    protocol="p",
                    data_hash=f"private-hash-{f}",
                    val_size=50 + f,
                    val_events=20 + f,
                    scores=scores,
                    patient_ids=["sensitive-value"],
                )
            )
    return rows


def test_summary_skips_incomplete_and_keeps_macro_equal_weight():
    rows = _grid() + _grid("kirc", 0.75) + _grid("brca", 0.25)[:-1]
    for row in rows:
        if row["cancer"] == "kirc":
            row["val_size"] *= 10
    report = summarize(rows)
    assert summarize(rows[::-1]) == report
    progress = report["progress"]
    assert progress["reports"] == 29
    assert progress["complete_count"] == 2
    assert progress["incomplete_count"] == 1
    assert progress["per_cancer"]["brca"]["missing"] == [{"fold": 4, "seed": 29}]
    assert set(report["cancers"]) == {"blca", "kirc"}
    assert report["macro"]["scores"]["other"]["c"]["mean"] == 0.625
    assert report["macro"]["scores"]["matched_joint"]["c"]["mean"] == 0.625 + 1 / 64
    assert report["macro"]["comparisons"]["matched_joint_vs_late"]["nll"]["winning_cancers"] == 2
    text = json.dumps(report, allow_nan=False)
    assert "private-hash" not in text and "sensitive-value" not in text


def test_paired_directions_ties_and_seed_details():
    rows = _grid()
    for row in rows:
        row["scores"]["direct"]["c"] += 1 / 8
        row["scores"]["control_branch_late"]["nll"] += 1 / 4
    cancer = summarize(rows)["cancers"]["blca"]
    c = cancer["scores"]["matched_joint"]["c"]
    assert c["per_seed_fold"]["13"] == [0.5 + (f - 1) / 64 for f in range(5)]
    assert c["per_seed_fold"]["29"] == [0.5 + 1 / 64] * 5
    assert c["per_fold"] == [0.5 + f / 128 for f in range(5)]
    comparisons = cancer["comparisons"]
    assert len(comparisons) == 6
    assert comparisons["matched_joint_vs_direct"]["c"]["mean"] == 1 / 64 - 1 / 8
    assert comparisons["matched_branch_late_vs_control_branch_late"]["nll"]["mean"] == 1 / 64 - 1 / 4
    for key, sign in (("c", 1), ("nll", -1)):
        delta = comparisons["matched_joint_vs_control_joint"][key]
        assert delta["per_seed"] == {"13": sign / 64, "29": sign / 64}
        assert delta["per_fold"] == [sign * f / 128 for f in range(5)]
        assert delta["wins"] == 4 and delta["ties"] == 1
        assert delta["wins_per_seed"] == {"13": 3, "29": 5}
        assert comparisons["matched_branch_late_vs_late"][key]["wins"] == 0


def test_empty_partial_and_optional_methods():
    for rows in ([], _grid()[::2], _grid()[:9]):
        result = summarize(rows)
        assert result["macro"] is None and not result["cancers"]
        assert result["progress"]["reports"] == len(rows)
    rows = _grid()
    del rows[-1]["scores"]["other"]
    report = summarize(rows + _grid("kirc"))
    assert "other" not in report["cancers"]["blca"]["scores"]
    assert report["progress"]["per_cancer"]["blca"]["score_reports"]["other"] == 9
    assert "other" not in report["macro"]["scores"]


@pytest.mark.parametrize(
    "patch",
    [
        {"data_hash": "other"},
        {"val_size": 76},
        {"val_events": 21},
        {"encoder": "uni2-h"},
        {"protocol": "other"},
        {"seed": 30},
        {"fold": 5},
        {"fold": False},
        {"scores": {}},
    ],
)
def test_invalid_even_if_incomplete(patch):
    rows = _grid()[:2]
    rows[1].update(patch)
    with pytest.raises(ValueError):
        summarize(rows)


def test_single_cli_prints_only_aggregate_differences_without_writing(tmp_path):
    row = _grid()[0]
    row.update(train_size=20, train_changed=18)
    row["scores"]["rna"] = dict(c=0.75, nll=0.875, patient_ids=["sensitive-value"])
    path = tmp_path / "report.json"
    path.write_text(json.dumps(row), encoding="utf-8")
    before = path.read_bytes()
    script = Path(__file__).parent / "scripts" / "summarize_5090.py"
    text = subprocess.check_output(
        [sys.executable, "-I", "-S", "-B", "-", "--report", str(path)],
        input=script.read_text(encoding="utf-8"), cwd=tmp_path, text=True,
    )
    assert list(tmp_path.iterdir()) == [path] and before == path.read_bytes()
    out = json.loads(text)
    assert "macro" not in out and "first_bag" not in out and "other" not in out["scores"]
    assert "private-hash" not in text and "sensitive-value" not in text
    assert (out["fold"], out["seed"], out["train_changed"]) == (0, 13, 18)
    diff = out["comparisons"]
    assert diff["matched_joint_vs_control_joint"] == dict(c=-1 / 64, nll=1 / 64)
    assert diff["direct_vs_rna"] == dict(c=-0.25, nll=0.125)
    for k in ("c", "nll"):
        assert diff["matched_joint_vs_rna"][k] == diff["matched_joint_vs_direct"][k] + diff["direct_vs_rna"][k]


def test_single_keeps_coverage_and_probe_separate():
    row = _grid()[0]
    row["small_scores"] = dict(row["scores"], direct=dict(c=0.375, nll=1.25))
    row["probe_scores"] = dict(matched=dict(c=0.75, nll=1), control=dict(c=0.5, nll=1.5))
    out = single_report(row)
    assert out["large_minus_first_bag"]["direct"] == dict(c=0.125, nll=-0.25)
    assert out["first_bag"]["comparisons"]["direct_vs_rna"] == dict(c=-0.125, nll=0.25)
    assert out["probe_matched_vs_control"] == dict(c=0.25, nll=-0.5)
    row["small_scores"]["rna"] = dict(c=0.75, nll=1)
    with pytest.raises(ValueError, match="RNA-only"):
        single_report(row)


def test_duplicate_rejected():
    rows = _grid()
    with pytest.raises(ValueError, match="Duplicate"):
        summarize(rows + [rows[0]])


@pytest.mark.parametrize("metric,value", [("c", float("nan")), ("nll", float("inf")), ("c", 1.1)])
def test_invalid_scores(metric, value):
    rows = _grid()
    rows[0]["scores"]["other"][metric] = value
    with pytest.raises(ValueError):
        summarize(rows)


def test_cli_discovers_reports_updates_and_preserves_prior_on_error(tmp_path):
    script = Path(__file__).parent / "scripts" / "summarize_5090.py"
    cmd = [sys.executable, "-B", str(script), "--root", str(tmp_path)]
    rows = _grid()
    output = tmp_path / "summary.json"
    for row in rows:
        path = tmp_path / f"blca_fold{row['fold']}" / f"s{row['seed']}" / "report.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(row), encoding="utf-8")
        if row is rows[0] or row is rows[-1]:
            subprocess.run(cmd, check=True, capture_output=True)
            assert json.loads(output.read_text(encoding="utf-8")) == summarize(
                rows[: rows.index(row) + 1]
            )
    before = output.read_bytes()
    path.write_text(json.dumps(dict(rows[-1], cancer="kirc")), encoding="utf-8")
    assert subprocess.run(cmd, capture_output=True).returncode != 0
    assert output.read_bytes() == before
    assert not list(tmp_path.glob(".summary-*"))
