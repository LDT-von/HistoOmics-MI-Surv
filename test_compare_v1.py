"""Synthetic, aggregate-only checks for the read-only comparison command."""
import csv
import hashlib
import json
from pathlib import Path

import pytest

import build_shared4096 as build
import compare_v1 as compare
from scripts import shared4096 as s


def fixture(root, name):
    folder = root / name
    config = dict(s.CONFIG, name=name)
    sha = compare.V1_SHA
    if name == compare.V1:
        config.pop("synergy_transfer")
    else:
        sha = s.base.digest(Path(__file__).with_name(name + ".pyz"))
    rows = []
    for i in range(5):
        path = folder / f"fold{i}"
        path.mkdir(parents=True)
        new = name == compare.NEW
        curve = path / "curve.csv"
        with curve.open("w", encoding="utf8", newline="") as fp:
            writer = csv.writer(fp)
            writer.writerow(("epoch", "c_index", "nll"))
            for epoch in range(5, 101, 5):
                if epoch in (10, 35):
                    writer.writerow((epoch, .71 if new else .70, .91 if epoch == 10 else .7))
                else:
                    writer.writerow((epoch, .62 if new else .64, .8))
        row = dict(fold=i, train=304, val=76, events=21, seconds=1,
                   ssl=dict(epochs=100, steps=1900, draws=30400, batch_sizes=[16]*19, selected_epoch=10),
                   scores=dict(c=.71 if new else .70, nll=.91),
                   final=dict(epoch=100, scores=dict(c=.62 if new else .64, nll=.8)))
        key = dict(config=config, torch="synthetic", bundle=sha, fold=i, data=f"synthetic{i}")
        report = dict(key=key, result=row, files={"curve.csv": hashlib.sha256(curve.read_bytes()).hexdigest()})
        (path / "report.json").write_text(json.dumps(report))
        rows.append(row)
    (folder / "summary.json").write_text(json.dumps(dict(s.summary(rows), config=config)))


def test_peak_and_final_can_move_in_opposite_directions(tmp_path):
    for name in (compare.V1, compare.NEW):
        fixture(tmp_path, name)
    result = compare.compare(tmp_path)
    peak, final = result["exploratory_val_peak"], result["fixed_epoch100"]
    assert peak["macro"]["delta_c"] == pytest.approx(.01)
    assert final["macro"]["delta_c"] == pytest.approx(-.02)
    assert peak["macro"]["new_nll"] == pytest.approx(.91) and peak["c_improved_folds"] == 5
    assert final["c_improved_folds"] == 0


@pytest.mark.parametrize("key", ("data", "torch", "bundle", "curve"))
def test_refuse_mismatched_comparison(tmp_path, key):
    for name in (compare.V1, compare.NEW):
        fixture(tmp_path, name)
    fold = tmp_path / compare.NEW / "fold2"
    if key == "curve":
        (fold / "curve.csv").write_text("changed")
    else:
        report = fold / "report.json"
        obj = json.loads(report.read_text())
        obj["key"][key] = "changed"
        report.write_text(json.dumps(obj))
    with pytest.raises(ValueError):
        compare.compare(tmp_path)


def test_builder_is_reproducible_and_rejects_other_names(tmp_path):
    wrong = tmp_path / (compare.V1 + ".pyz")
    with pytest.raises(ValueError):
        build.build(wrong)
    assert not wrong.exists()
    package = Path(__file__).with_name(compare.NEW + ".pyz")
    assert s.base.digest(package) == build.build(package)
    assert s.base.digest(package.with_name(compare.V1 + ".pyz")) == compare.V1_SHA
