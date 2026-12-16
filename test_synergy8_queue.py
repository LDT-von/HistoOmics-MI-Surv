"""Generated-only preflight, recovery, curve validation and report export."""
import csv
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent
APP = ROOT/"BLCA_Fold13_SynergyAblation8_B16_E50_ValEvery1.pyz"
if __name__ == "__main__":
    sys.path.insert(0, str(APP))

from scripts import synergy8 as p  # noqa: E402

s = p.s


def inputs(root):
    splits = [0]*77 + [1]*75 + [2]*76 + [3]*76 + [4]*76
    for fold in range(5):
        path = root/f"fold{fold}"
        path.mkdir()
        patients = [(f"TCGA-AA-{i:04d}", "val" if splits[i] == fold else "train", i+1, i%2)
                    for i in range(len(splits))]
        for filename in ("manifest.csv", "survival_reference.csv"):
            with (path/filename).open("w", newline="") as fp:
                writer = csv.writer(fp)
                writer.writerow(["patient_id", "split", "time", "event"])
                writer.writerows(patients)
        t, e = zip(*[(time, event) for _, split, time, event in patients if split == "train"])
        edges = s.base.dct_bin_edges(t, e, 4)
        report = dict(fold=f"blca_fold{fold}", pathology_features="uni", pathology_width=1024,
                      endpoint="DSS", rna_scaling="clamp", results=dict(four={}), ssl=dict(epochs=20),
                      probe_epochs=15, initialization_seed=3, patch_budget=4096, schedule_seed=3,
                      patient_batch_size=8, train_patients=len(t), validation_patients=splits.count(fold),
                      validation_events=sum(i%2 for i in range(380) if splits[i] == fold),
                      bin_edges=[None, *edges[1:-1], None],
                      input_sha256={k: s.base.digest(path/(k+".csv")) for k in ("manifest", "survival_reference")})
        (path/"report.json").write_text(json.dumps(report))


def test_preflight(tmp_path):
    inputs(tmp_path)
    with patch.object(p.base, "QUEUE", tmp_path), patch.object(p.base, "DEFAULT", tmp_path), \
            patch.object(p, "ROOT", tmp_path/"out"), patch.object(sys, "argv", [str(APP), "--preflight"]), \
            patch.object(p.base, "load_stream_manifest", side_effect=AssertionError("Opened a patient bag")), \
            patch.object(p, "queue", wraps=p.queue) as queue:
        p.main()
        assert [t[1] for t in queue.call_args.args[0]] == [1, 3]
        assert queue.call_args.args[2] is None and not p.ROOT.exists()
        path = tmp_path/"fold1"/"report.json"
        obj = json.loads(path.read_text())
        obj["bin_edges"][1] += 1
        path.write_text(json.dumps(obj))
        with pytest.raises(ValueError, match="bin edges"):
            p.main()


def synthetic_job(task, folder, device, arm):
    fold = task[1]
    n = 305 if fold == 1 else 304
    ssl = dict(epochs=50, steps=950, batch_sizes=list(s.batch_sizes(n)), draws=n*50)
    results = {}
    logs = []
    (folder/"rna_scaler.pt").write_bytes(b"synthetic")
    rng = np.random.default_rng(100*int(arm[-1])+fold)
    for i in range(1, 51):
        terms = {k: float(rng.uniform(.1, .9)) for k in (*p.reports.DIAGNOSTICS, "hsic_wsi", "hsic_rna")}
        if arm != "E2":
            terms.update({k: .1 for k in p.OLD_TERMS})
        logs.append(dict(stage="ssl", arm=arm, epoch=i, steps=19*i, draws=i*n, lr=.0003,
                         loss=.2, backbone_loss=.1, **terms))
    for label in ([arm, "Baseline"] if arm == "E4" else [arm]):
        dest = folder if label == arm else folder/label
        dest.mkdir(exist_ok=True)
        for name in p.READOUT_FILES[1:]:
            (dest/name).write_bytes(b"synthetic")
        points = [dict(epoch=i, c_index=float(.6+.04*np.sin(.14*i)+rng.uniform(0, .05)),
                       nll=float(.87-.001*i+rng.uniform(0, .02)), factor=.25, alpha=.5) for i in range(1, 51)]
        logs += [dict(stage="exploratory_val", arm=label, **point) for point in points]
        with (dest/"curve.csv").open("w", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=p.CURVE_FIELDS)
            writer.writeheader()
            writer.writerows(points)
        results[label] = p.reports.summarize(points)
    (folder/"history.jsonl").write_text("".join(json.dumps(r)+"\n" for r in logs))
    return dict(arm=arm, fold=fold, train=n, val=380-n, events=22, seconds=1., ssl=ssl,
                results=results, backbone_sha256=["0"*64]*50)


def test_recovery_and_reports(tmp_path):
    tasks = [("blca", fold, None, None, {}) for fold in (1, 3)]
    sha = p.base.digest(APP)
    with patch.object(p, "ROOT", tmp_path), patch.object(p.base, "identity", return_value={"toy": True}), \
            patch.object(p.torch.cuda, "mem_get_info", return_value=(31*p.s.GIB, 32*p.s.GIB)), \
            patch.object(p.torch.cuda, "empty_cache"), patch.object(p, "run_fold", side_effect=synthetic_job) as mock, \
            patch.object(p.gc, "collect"), patch.object(p.reports, "export") as export:
        p.queue(tasks, sha, "mock")
        assert [(call.args[3], call.args[0][1]) for call in mock.call_args_list] == list(p.JOB_ORDER)
        assert mock.call_count == 16 and export.call_count == 8
        p.queue(tasks, sha, None)
        p.queue(tasks, sha, "mock")
        assert mock.call_count == 16
        report_args = export.call_args.args
        with pytest.raises(ValueError, match="Changed fold"):
            p.queue(tasks, "bad bundle", None)
        bad = tmp_path/"E2"/"fold3"/"curve.csv"
        bad.write_text("tampered")
        with pytest.raises(ValueError, match="Changed fold"):
            p.queue(tasks, sha, None)
    assert report_args[-1] == sha
    p.reports.export(*report_args)
    report = json.loads((tmp_path/"summary"/"summary.json").read_text())
    assert report["complete"] and len(report["epochs"]) == 450 and len(report["diagnostics"]) == 400
    assert len(report["summary"]) == 36 and len(report["deltas"]) == 450
    for f, n in (("epochs", 450), ("summary", 36), ("diagnostics", 400), ("deltas", 450)):
        assert len((tmp_path/"summary"/(f+".csv")).read_text().splitlines()) == n+1
    for ext in ("png", "pdf"):
        figs = list((tmp_path/"figures").glob("*."+ext))
        assert len(figs) == 14 and min(f.stat().st_size for f in figs) > 1000


if __name__ == "__main__":
    assert Path(p.__file__).is_relative_to(APP)
    with tempfile.TemporaryDirectory() as case:
        test_preflight(Path(case))
    with tempfile.TemporaryDirectory() as case:
        folder = Path(case)
        test_recovery_and_reports(folder)
        if sys.argv[1:] == ["--preview"]:
            from shutil import copytree
            (ROOT/"runs").mkdir(exist_ok=True)
            dest = Path(tempfile.mkdtemp(prefix="synthetic-preview-", dir=ROOT/"runs"))
            copytree(folder/"figures", dest/"figures")
            print("Generated-data previews only", dest)
    print("Synthetic preflight, 16-job dispatch, resume, corruption checks and figures OK")
