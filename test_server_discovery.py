"""Exercise the Linux queue preflight and resume checks with temporary synthetic reports only."""

import json
from types import SimpleNamespace

import pytest

from scripts import run_5090 as run


def fixture(root, overlap=False):
    for fold in range(5):
        dest = root / f"blca_fold{fold}"
        dest.mkdir()
        manifest = dest / "manifest.csv"
        ref = dest / "survival_reference.csv"
        body = "patient_id,split,time,event\n"
        val = 1 if overlap and fold == 2 else fold
        for i in range(15):
            role = "val" if i % 5 == val else "train"
            body += f"TCGA-{i % 3:02d}-{i:04d},{role},{i + 1},1\n"
        for path in (manifest, ref):
            path.write_text(body + ("\n" if path == manifest else ""))
        report = dict(
            pathology_features="uni",
            results={"four": {}},
            ssl={"epochs": 20},
            fold=dest.name,
            probe_epochs=15,
            initialization_seed=3,
            patch_budget=4096,
            patient_batch_size=8,
            schedule_seed=3,
            endpoint="DSS",
            rna_scaling="clamp",
            input_sha256=dict(
                manifest=run.digest(manifest),
                survival_reference=run.digest(ref),
                cohort_input="placeholder",
            ),
        )
        (dest / "report.json").write_text(json.dumps(report))
    return SimpleNamespace(
        cancers=["blca"],
        encoder="uni",
        runs=root,
        inputs=[root],
        folds=[0],
        seeds=[13],
        out=root / "out",
        device="cuda:0",
        preflight=True,
    )


def test_all_splits_checked_without_cuda_or_outputs(tmp_path):
    args = fixture(tmp_path)
    run.queue(args)
    assert not args.out.exists()
    assert len(list(run.discover(args))) == 1
    args.folds = list(range(5))
    assert len(list(run.discover(args))) == 5
    args.encoder = "uni2-h"
    with pytest.raises(ValueError):
        run.queue(args)


def test_overlap_rejected_even_if_not_in_requested_subset(tmp_path):
    with pytest.raises(ValueError, match="five-fold"):
        run.queue(fixture(tmp_path, True))


def test_changed_report_or_missing_hash_rejected(tmp_path):
    args = fixture(tmp_path)
    path = tmp_path / "blca_fold4" / "report.json"
    meta = json.loads(path.read_text())
    meta["ssl"]["epochs"] = 19
    path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="protocol"):
        run.queue(args)
    meta["ssl"]["epochs"] = 20
    meta["input_sha256"]["manifest"] = "bad"
    path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="hash"):
        run.queue(args)


def test_atomic_publish_and_protocol(tmp_path):
    assert len(run.protocol()) == 64
    out = tmp_path / "summary.json"
    for value in range(2):
        run.publish(out, dict(value=value))
        assert json.loads(out.read_text()) == dict(value=value)
    assert list(tmp_path.iterdir()) == [out]
