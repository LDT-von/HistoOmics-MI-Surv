"""Tiny on-disk synthetic CPU fold for the paired server experiment. No patient files."""

import copy
import csv
import hashlib

import numpy as np
import pytest
from sksurv.metrics import concordance_index_censored
from threadpoolctl import threadpool_limits
import torch

from cancer_parity import _json_float, dct_bin_edges, discretize_labels, discrete_nll
from cancer_rna import fit_rna_scaler, transform_rna
from cancer_stream_data import load_stream_manifest, stream_cohort_fingerprint
from comparison_fold0 import close, read_reference
from survival_readout import fit_readout


METHODS = {
    "matched_joint",
    "control_joint",
    "matched_branch_late",
    "control_branch_late",
    "matched_four",
    "control_four",
    "matched_branch_joint",
    "control_branch_joint",
    "direct",
    "late",
    "wsi",
    "rna",
}


@pytest.fixture(scope="module", autouse=True)
def one_cpu_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]), threadpool_limits(limits=1):
            yield
    finally:
        torch.set_num_threads(previous)


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def cohort_files(tmp_path_factory):
    root = tmp_path_factory.mktemp("synthetic_pairing")
    rng = np.random.default_rng(2209)
    rows = []
    for i in range(22):
        split = "train" if i < 16 else "val"
        # Three groups of five potential donors, plus one singleton in training.
        site = i % 3 if i != 15 else 19
        patient = f"TCGA-{site:02d}-{i:04d}"
        count = (150, 300, 600)[i % 3]
        path = rng.standard_normal((count, 16)).astype(np.float32)
        gene = rng.standard_normal(23).astype(np.float32)
        # Shift validation inputs so fitting the scaler on all rows would change RNA logits.
        if split == "val":
            gene[:5] += 7.0
        wsi_name, rna_name = f"{patient}.pt", f"{patient}.npy"
        torch.save(torch.from_numpy(path), root / wsi_name)
        np.save(root / rna_name, gene, allow_pickle=False)
        rows.append(
            dict(
                patient_id=patient,
                split=split,
                wsi_pt=wsi_name,
                rna_npy=rna_name,
                time=float(i + 1) if i < 16 else 1.5 + 2.5 * (i - 16),
                event=int(i % 4 != 3),
            )
        )
    manifest, reference = root / "manifest.csv", root / "reference.csv"
    write_csv(manifest, rows, list(rows[0]))
    write_csv(reference, rows, ["patient_id", "split", "time", "event"])
    cohort = load_stream_manifest(manifest, "single_view", include_test=False)
    try:
        outcomes = read_reference(reference, cohort)
        edges = dct_bin_edges(*outcomes["train"], 4)
        report = dict(
            input_sha256=dict(
                manifest=sha(manifest),
                survival_reference=sha(reference),
                cohort_input=stream_cohort_fingerprint(cohort, "single_view"),
            ),
            train_patients=16,
            validation_patients=6,
            validation_events=int(outcomes["val"][1].sum()),
            pathology_width=16,
            bin_edges=[_json_float(v) for v in edges],
        )
        assert {bag.n_patches for bag in cohort["train"]["bags"]} == {150, 300, 600}
        assert {bag.n_patches for bag in cohort["val"]["bags"]} == {150, 300, 600}
    finally:
        close(cohort)
    return manifest, reference, report


def run(manifest, reference, report):
    from scripts.run_5090 import run_fold

    return run_fold(
        manifest,
        reference,
        copy.deepcopy(report),
        fold=0,
        seed=13,
        device=torch.device("cpu"),
        epochs=1,
        probe_epochs=1,
    )


def rna_reference(manifest, reference):
    """Fit the RNA control separately using only training normalization and time cutpoints."""
    cohort = load_stream_manifest(manifest, "single_view", include_test=False)
    try:
        outcomes = read_reference(reference, cohort)
        t, e = outcomes["train"]
        edges = dct_bin_edges(t, e, 4)
        scaler = fit_rna_scaler(cohort["train"]["rna"], "clamp")

        def transform(split):
            return dict(rna=transform_rna(cohort[split]["rna"], scaler).clamp(-5.0, 5.0).numpy())

        model = fit_readout(transform("train"), t, e, discretize_labels(t, edges), {"rna": 1.0})
        logits = model.predict(transform("val"))
        tv, ev = outcomes["val"]
        c = concordance_index_censored(ev.astype(bool), tv, logits[:, 0])[0]
        nll = discrete_nll(
            torch.tensor(logits),
            torch.tensor(discretize_labels(tv, edges)),
            torch.tensor(1 - ev),
            alpha=0.5,
        )
        return float(c), float(nll)
    finally:
        close(cohort)


def test_synthetic_reference_reloads_with_fixed_cohort_identity(cohort_files):
    manifest, reference, report = cohort_files
    cohort = load_stream_manifest(manifest, "single_view", include_test=False)
    try:
        assert stream_cohort_fingerprint(cohort, "single_view") == report["input_sha256"]["cohort_input"]
    finally:
        close(cohort)
    assert np.isfinite(rna_reference(manifest, reference)).all()


@pytest.mark.parametrize("argv", [[], ["--preflight"], ["--folds", "0", "--seeds", "13"]])
def test_5090_defaults_to_one_blca_pair(argv):
    from scripts.run_5090 import parse_args

    args = parse_args(argv)
    assert (args.encoder, args.cancers, args.folds, args.seeds) == ("uni", ["blca"], [0], [13])


def test_preflight_checks_selected_training_edges_before_gpu(tmp_path, monkeypatch, capsys):
    from scripts import run_5090 as runner

    files, group = {}, {}
    for fold in range(5):
        ref = tmp_path / f"ref{fold}.csv"
        rows = [
            dict(patient_id=f"TCGA-01-{i:04d}", split="val" if i % 5 == fold else "train",
                 time=i + 1, event=1) for i in range(15)
        ]
        write_csv(ref, rows, list(rows[0]))
        key = sha(ref)
        files[key] = ref
        edges = dct_bin_edges([r["time"] for r in rows if r["split"] == "train"], np.ones(12))
        group[fold] = (None, dict(
            endpoint="DSS", rna_scaling="clamp", ssl={},
            input_sha256=dict(manifest=key, survival_reference=key),
            bin_edges=[None, *edges[1:-1], None],
        ))
    monkeypatch.setattr(runner, "jobs", lambda *_: {"blca": group})
    monkeypatch.setattr(runner, "identify_inputs", lambda *_: files)
    args = runner.parse_args(["--preflight"])
    runner.queue(args)
    assert "1 verified input pairs, 1 seed runs uni" in capsys.readouterr().out
    group[0][1]["bin_edges"][1] += 0.125
    with pytest.raises(ValueError, match="Unexpected training-fold bin edges"):
        runner.queue(args)


def test_legacy_null_endpoints_replay_identically(cohort_files):
    manifest, reference, report = cohort_files
    legacy = dict(report, bin_edges=[None, *report["bin_edges"][1:-1], None])
    assert run(manifest, reference, legacy) == run(manifest, reference, report)


@pytest.mark.parametrize("index, value", [
    (0, 0), (4, 99), (0, float("nan")), (4, "-Infinity"),
    (0, "-Infinity"), (1, None), (2, float("nan")), (3, 99),
])
def test_bad_legacy_edges_still_fail(index, value):
    from scripts.run_5090 import checked_edges

    time, event = np.arange(1, 10), np.ones(9)
    saved = [None, 3, 5, 7, None]
    saved[index] = value
    with pytest.raises(ValueError, match="Unexpected training-fold bin edges"):
        checked_edges(time, event, {"bin_edges": saved})


def test_server_fold_with_unequal_bags_and_within_site_donors(cohort_files):
    from scripts.summarize_5090 import single_report

    manifest, reference, report = cohort_files
    result = run(manifest, reference, report)
    assert result["train_changed"] == 15
    row = dict(result, fold=0, seed=13, encoder="uni", cancer="blca", protocol="test", data_hash="test")
    assert single_report(row)["large_minus_first_bag"]["rna"] == {"c": 0.0, "nll": 0.0}
    expected_c, expected_nll = rna_reference(manifest, reference)
    for key in ("small_scores", "scores"):
        scores = result[key]
        assert METHODS.issubset(scores)
        for method in METHODS:
            assert 0 <= scores[method]["c"] <= 1
            assert np.isfinite(scores[method]["nll"]) and scores[method]["nll"] > 0
        assert scores["rna"]["c"] == pytest.approx(expected_c)
        assert scores["rna"]["nll"] == pytest.approx(expected_nll, abs=1e-6)
    # Pathology inputs change when the 600-patch bags supply a second region.
    assert not np.isclose(result["small_scores"]["wsi"]["nll"], result["scores"]["wsi"]["nll"])


@pytest.mark.parametrize("field", ["manifest", "survival_reference", "cohort_input"])
def test_mismatched_archived_identity_is_rejected(cohort_files, field):
    manifest, reference, report = cohort_files
    altered = copy.deepcopy(report)
    altered["input_sha256"][field] = "0" * 64
    with pytest.raises(ValueError):
        run(manifest, reference, altered)


@pytest.mark.parametrize(
    "field",
    ["train_patients", "validation_patients", "validation_events", "pathology_width", "bin_edges"],
)
def test_wrong_preprocessing_or_split_counts_are_rejected(cohort_files, field):
    manifest, reference, report = cohort_files
    altered = copy.deepcopy(report)
    if field == "bin_edges":
        altered[field][1] += 0.125
    else:
        altered[field] += 1
    with pytest.raises(ValueError):
        run(manifest, reference, altered)


def test_reference_outcome_mismatch_is_rejected_even_with_updated_file_hash(cohort_files, tmp_path):
    manifest, reference, report = cohort_files
    with reference.open(encoding="utf8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    rows[0]["event"] = str(1 - int(rows[0]["event"]))
    altered = tmp_path / "mismatch.csv"
    write_csv(altered, rows, list(rows[0]))
    updated = copy.deepcopy(report)
    updated["input_sha256"]["survival_reference"] = sha(altered)
    with pytest.raises(ValueError):
        run(manifest, altered, updated)


def test_changed_rna_is_rejected_even_with_updated_manifest_hash(cohort_files, tmp_path):
    manifest, reference, report = cohort_files
    with manifest.open(encoding="utf8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for key in ("wsi_pt", "rna_npy"):
            row[key] = str(manifest.parent / row[key])
    rna = np.load(rows[0]["rna_npy"], allow_pickle=False)
    rna[0] += 1
    np.save(tmp_path / "altered.npy", rna, allow_pickle=False)
    rows[0]["rna_npy"] = "altered.npy"
    altered = tmp_path / "manifest.csv"
    write_csv(altered, rows, list(rows[0]))
    updated = copy.deepcopy(report)
    updated["input_sha256"]["manifest"] = sha(altered)
    with pytest.raises(ValueError, match="fingerprint"):
        run(altered, reference, updated)
