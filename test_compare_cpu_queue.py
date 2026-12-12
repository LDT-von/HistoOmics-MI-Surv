"""End-to-end five-fold test with generated data, independent of any training checkpoint."""

import csv
import json

import numpy as np
import pytest
import torch

from comparison_fold0 import digest, save_predictions
from comparison_miib import PROBE_FEATURES
from scripts.compare_cpu_queue import archived_risks, compare
from scripts.compare_survival_readouts import metrics
from scripts.replay_survival_queue import jobs, identify_inputs
from scripts.train_direct_cox import input_blocks
from cancer_parity import discrete_survival, discretize_labels


def test_curve_validation(tmp_path):
    path = tmp_path / "four_val_predictions.csv"
    ids = ["a", "b", "c"]
    s = np.asarray([[0.1] * 4, [0.5] * 4, [0.7] * 4])
    save_predictions(path, ids, s)
    t, e = np.arange(3) + 1.0, np.ones(3)
    result = dict(Harrell_C=1.0, NLL=1.0, validation_history=[dict(epoch=15, c_index=1.0, nll=1.0)])
    _, risk = archived_risks(path, ids[::-1], t[::-1], e, result, 15)
    np.testing.assert_allclose(risk, -s[::-1].sum(1))
    with pytest.raises(ValueError, match="roster"):
        archived_risks(path, ["a", "b", "b"], t, e, result, 15)
    with pytest.raises(ValueError, match="last epoch"):
        archived_risks(path, ids, t, e, result, 14)
    with pytest.raises(AssertionError):
        archived_risks(path, ids, t[::-1], e, result, 15)
    with path.open() as f:
        rows = list(csv.reader(f))
    rows[1][2] = "1.5"
    with path.open("w", newline="") as f:
        csv.writer(f).writerows(rows)
    with pytest.raises(ValueError, match="probabilities"):
        archived_risks(path, ids, t, e, result, 15)


def build_fold(tmp_path, fold, rng):
    root = tmp_path / f"blca_fold{fold}"
    root.mkdir()
    m, ref = root / "manifest.csv", root / "survival_reference.csv"
    manifest = ["patient_id,split,wsi_pt,rna_npy,time,event"]
    labels = ["patient_id,split,time,event"]
    for i in range(25):
        split = "val" if i % 5 == fold else "train"
        manifest.append(f"id{i},{split},../{i}.pt,../{i}.npy,{i + 1},1")
        labels.append(f"id{i},{split},{i + 1},1")
    m.write_text("\n".join(manifest))
    ref.write_text("\n".join(labels))
    with input_blocks(m, ref, 4096) as (cohort, outcomes, edges, _, _, hashes):
        ids = cohort["val"]["ids"]
        z = rng.normal(size=(5, 4))
        scores, _ = metrics(z, *outcomes["val"], discretize_labels(outcomes["val"][0], edges))
        save_predictions(
            root / "four_val_predictions.csv", ids, discrete_survival(torch.from_numpy(z)).numpy()
        )
        original = dict(Harrell_C=scores["c"], NLL=scores["nll"], feature_order=PROBE_FEATURES)
        report = dict(
            fold=root.name,
            endpoint="DSS",
            pathology_features="uni",
            rna_scaling="clamp",
            pathology_width=8,
            train_patients=20,
            validation_patients=5,
            validation_events=5,
            initialization_seed=3,
            schedule_seed=3,
            patient_batch_size=8,
            patch_budget=4096,
            probe_epochs=15,
            ssl=dict(epochs=20),
            bin_edges=np.asarray(edges).tolist(),
            input_sha256=hashes,
            results=dict(four=original),
        )
    (root / "report.json").write_text(json.dumps(report))
    assert hashes["manifest"] == digest(m)


def test_fivefold_no_checkpoints(tmp_path):
    rng = np.random.default_rng(902)
    for i in range(25):
        torch.save(torch.from_numpy(rng.normal(size=(1 + i % 5, 8))).float(), tmp_path / f"{i}.pt")
        np.save(tmp_path / f"{i}.npy", rng.normal(size=13).astype("float32"))
    for fold in range(5):
        build_fold(tmp_path, fold, rng)
    plans = jobs(tmp_path, "uni", ["blca"])
    files = identify_inputs([tmp_path], list(plans["blca"].values()))
    scores = compare(plans, files, tmp_path / "out")
    assert set(scores["macro_c"]) == {"original", "direct", "wsi", "rna", "late_equal"}
    assert len(scores["cancers"]["blca"]["folds"]) == 5
    assert "id13" not in (tmp_path / "out" / "summary.json").read_text()
    plans["blca"][0][1]["input_sha256"]["cohort_input"] = "broken"
    with pytest.raises(ValueError, match="fingerprint"):
        compare(plans, files, tmp_path / "fail")
    assert not (tmp_path / "fail" / "summary.json").exists()
