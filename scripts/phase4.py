"""BLCA DSS folds 1 and 3 only. Train 100 epochs, then fit a fresh Four head per snapshot."""
import argparse
import csv
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from functools import partial

from scripts import shared4096 as s
from scripts.phase4_model import ARMS, SPECS, OLD_TERMS, Training, encoder, initialize, update
from scripts import phase4_reports as reports
import numpy as np
import torch

base, v, require = s.base, s.v, s.require
NAME = "BLCA_Fold13_Phase4_B16_E100_ValEvery1"
ROOT = base.DEFAULT / NAME
FOLDS, LIMIT = (1, 3), 100
CONFIG = dict(s.CONFIG, name=NAME, folds=list(FOLDS), max_epochs=LIMIT, score_interval=1,
              selection="fixed_last_100", arms=SPECS, order=list(ARMS),
              reference="E5_same_snapshot_S", extra_summaries=["peak5", "best", "last10"])
CONFIG["synergy_transfer"] = dict(CONFIG["synergy_transfer"], monitor="active_backbone_loss", leakage_weight=0.,
                                   stop_gradient="per arm", objective="D-V except E13 frozen")
CONFIG.pop("offdiag")  # Each arm has an explicit coefficient.
JOB_ORDER = tuple((arm, fold) for arm in ARMS for fold in FOLDS)
READOUT_FILES = ("curve.csv", "encoder_selected.pt", "four.npz", "four_cv.json",
                 "bin_edges.npy", "validation.csv")
CURVE_FIELDS = ("epoch", "c_index", "nll", "factor", "alpha")


def backbone_digest(state):
    """Validate the actual encoder trajectory across E5/E12/E13, excluding the varying fourth block."""
    digest = hashlib.sha256()
    for key, value in state.items():
        if not key.startswith("interaction."):
            digest.update(key.encode())
            digest.update(value.cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def valid_grad(arm, row):
    grads = (row["transfer_grad_wsi"], row["transfer_grad_rna"])
    return all(g == 0 if arm == "E13" else g > 0 for g in grads)


def probe(cache, kwargs):
    device = cache.device
    ix = torch.tensor(sorted(range(len(cache.sources)),
                             key=lambda i: -cache.sources[i].n_patches)[:max(cache.sizes)])
    torch.cuda.reset_peak_memory_stats(device)
    model, opt = initialize(cache.arm, kwargs, device)
    update(model, opt, partial(cache.batch, epoch=1), ix)
    torch.cuda.synchronize(device)
    peak = torch.cuda.max_memory_allocated(device) / s.GIB
    del model, opt
    cache.draws = 0
    gc.collect()
    torch.cuda.empty_cache()
    return peak


def train(cache, folder):
    device, rna, arm = cache.device, cache.rna, cache.arm
    count = len(rna)
    kwargs = dict(width=cache.sources[0].feature_dim, rna_dim=rna.shape[1], heads=8)
    monitor = v.convergence.Monitor(cache.primary, rna, s.PATCHES)
    if device.type == "cuda":
        peak = probe(cache, kwargs)
        v.record(folder, stage="disposable_step", arm=arm, peak_GiB=peak, cached_patients=len(cache.cache))
        torch.cuda.reset_peak_memory_stats(device)
    model, opt = initialize(arm, kwargs, device)
    gen = torch.Generator().manual_seed(CONFIG["order_seed"])
    steps = 0
    for epoch in range(1, LIMIT+1):
        start = time.monotonic()
        lr = opt.param_groups[0]["lr"]
        total = {}
        batch = partial(cache.batch, epoch=epoch)
        for ix in torch.randperm(count, generator=gen).split(cache.sizes):
            for k, value in update(model, opt, batch, ix).items():
                total[k] = total.get(k, 0.) + len(ix)*value.double()
            steps += 1
        means = {k: val.item()/count for k, val in total.items()}
        require(cache.draws == epoch*count and np.isfinite(list(means.values())).all()
                and means["mean_grad_norm"] > 0 and valid_grad(arm, means),
                "Nonfinite or inactive training path")
        fixed = cache.fixed(model)
        check = monitor.update(fixed, monitor.representations(model, device))
        state = dict(experiment=NAME, arm=arm, spec=SPECS[arm], epoch=epoch, model_kwargs=kwargs,
                     model_state=model.state_dict(), readout="C")
        torch.save(state, folder/f"snapshot_{epoch}.pt")
        v.record(folder, stage="ssl", arm=arm, epoch=epoch, steps=steps, lr=lr, batch=s.BATCH,
                 patients=count, batch_sizes=cache.sizes, draws=cache.draws, fixed_train_loss=fixed,
                 loss=means["backbone_loss"]+means["synergy_loss"], seconds=time.monotonic()-start,
                 **means, **check)
        if check["stale"] in (4, 8) or epoch in (60, 75, 90):
            opt.param_groups[0]["lr"] = max(1e-6, lr/2)
    return dict(epochs=LIMIT, steps=steps, batch_sizes=list(cache.sizes), best_ema=monitor.best,
                stop="fixed_epochs", peak_mib=s.n.peak(device), draws=cache.draws)


class Reference(s.SharedMIIB):
    """Read only the original S from the E5 weights. F/W/R and preprocessing are shared."""
    clean_synergy = v.miib.FullQueryMIIB.clean_synergy


def frozen_encoder(state, device):
    arm = state["arm"]
    require(state["experiment"] == NAME and state["spec"] == SPECS[arm]
            and (state["readout"] == "C" or (arm == "E5" and state["readout"] == "S")),
            "Wrong experiment or readout")
    cls = Reference if state["readout"] == "S" else encoder(arm)
    model = cls(**state["model_kwargs"])
    model.load_state_dict(state["model_state"], strict=True)
    return model.to(device).eval().requires_grad_(False)


def score_snapshots(arm, primary, rna, va, scaler, ref, edges, folder, device):
    validation = ([base.RealBag(s.read_rows(src, s.indices(src.n_patches, i, None), device))
                   for i, src in enumerate(va["bags"])], base.transform_rna(va["rna"], scaler))
    outputs = {arm: folder}
    if arm == "E5":
        outputs["Baseline"] = folder/"Baseline"
        outputs["Baseline"].mkdir()
    curves = {label: [] for label in outputs}
    trajectory = []
    for dest in outputs.values():
        with (dest/"curve.csv").open("x", newline="", encoding="utf8") as fp:
            csv.writer(fp).writerow(CURVE_FIELDS)
    for epoch in range(1, LIMIT+1):
        path = folder/f"snapshot_{epoch}.pt"
        state = torch.load(path, weights_only=True, map_location="cpu")
        require(state["epoch"] == epoch and state["arm"] == arm and state["readout"] == "C",
                "Wrong training snapshot")
        trajectory.append(backbone_digest(state["model_state"]))
        for label, dest in outputs.items():
            snap = dict(state, readout="S" if label == "Baseline" else "C")
            model = frozen_encoder(snap, device)
            with tempfile.TemporaryDirectory(dir=dest) as tmp:
                work = Path(tmp)
                values = s.fit_and_score(model, primary, rna, va, ref, edges, work, device, validation)
                scores = values["scores"]
                point = dict(epoch=epoch, c_index=scores["c"], nll=scores["nll"],
                             factor=values["factor"], alpha=values["alpha"])
                if epoch == LIMIT:
                    for name in READOUT_FILES[2:]:
                        (work/name).replace(dest/name)
                    torch.save(snap, dest/"encoder_selected.pt")
                with (dest/"curve.csv").open("a", newline="", encoding="utf8") as fp:
                    csv.DictWriter(fp, fieldnames=CURVE_FIELDS).writerow(point)
                v.record(folder, stage="exploratory_val", arm=label, **point)
                curves[label].append(point)
            del model, snap
        del state
        path.unlink()  # Only the scored temporary snapshot in this job's new directory.
    return {label: reports.summarize(points) for label, points in curves.items()}, trajectory


def run_fold(task, folder, device, arm):
    _, fold, manifest, reference, report = task
    require((arm, fold) in JOB_ORDER, "Not in the locked queue")
    start = time.monotonic()
    hashes = base.identity(manifest, reference, report)
    cohort = base.load_stream_manifest(manifest, "single_view", include_test=False)
    try:
        require(base.stream_cohort_fingerprint(cohort, "single_view") == hashes["cohort_input"],
                "Changed UNI/RNA cohort")
        ref = base.read_reference(reference, cohort)
        edges = base.checked_edges(*ref["train"], report)
        tr, va = cohort["train"], cohort["val"]
        sources = tr["bags"] + va["bags"]
        require(len(tr["ids"]) == report["train_patients"] and len(va["ids"]) == report["validation_patients"]
                and ref["val"][1].sum() == report["validation_events"]
                and all(src.feature_dim == 1024 for src in sources), "Unexpected split or feature width")
        scaler = base.fit_rna_scaler(tr["rna"], "clamp")
        torch.save(scaler, folder/"rna_scaler.pt")
        rna = base.transform_rna(tr["rna"], scaler)
        cache = Training(tr["bags"], rna, device, arm)
        ssl = train(cache, folder)
        primary = cache.primary
        del cache
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        results, trajectory = score_snapshots(arm, primary, rna, va, scaler, ref, edges, folder, device)
        for src in sources:
            src.assert_unchanged()
        base.identity(manifest, reference, report)
        return dict(fold=fold, arm=arm, train=len(tr["ids"]), val=len(va["ids"]),
                    events=int(ref["val"][1].sum()), ssl=ssl, seconds=time.monotonic()-start,
                    results=results, backbone_sha256=trajectory)
    finally:
        base.close(cohort)


def files(folder, arm):
    names = ["rna_scaler.pt", "history.jsonl", *READOUT_FILES]
    if arm == "E5":
        names.extend("Baseline/"+k for k in READOUT_FILES)
    return {name: base.digest(folder/name) for name in names}


def check_report(folder, key):
    obj = json.loads((folder/"report.json").read_text(encoding="utf8"))
    arm, fold = key["arm"], key["fold"]
    require(obj["key"] == key and obj["files"] == files(folder, arm), "Changed fold artifacts or protocol")
    row = obj["result"]
    ssl = row["ssl"]
    require(row["fold"] == fold and row["arm"] == arm and ssl["epochs"] == LIMIT
            and ssl["batch_sizes"] == list(s.batch_sizes(row["train"])) and ssl["steps"] == LIMIT*19
            and ssl["draws"] == LIMIT*row["train"] and len(row["backbone_sha256"]) == LIMIT,
            "Bad fold accounting")
    logs = [json.loads(line) for line in (folder/"history.jsonl").read_text(encoding="utf8").splitlines()]
    history = [r for r in logs if r["stage"] == "ssl"]
    require([r["epoch"] for r in history] == list(range(1, LIMIT+1)), "Invalid SSL timeline")
    for r in history:
        require(r["arm"] == arm and r["steps"] == r["epoch"]*19 and r["draws"] == r["epoch"]*row["train"]
                and all((k in r) == SPECS[arm]["old_synergy"] for k in OLD_TERMS)
                and valid_grad(arm, r), "Bad training history")
    expected = [arm, "Baseline"] if arm == "E5" else [arm]
    require(set(row["results"]) == set(expected), "Missing readout")
    curves = {}
    for label in expected:
        dest = folder if label == arm else folder/label
        with (dest/"curve.csv").open(encoding="utf8", newline="") as fp:
            points = [{k: int(v) if k == "epoch" else float(v) for k, v in r.items()} for r in csv.DictReader(fp)]
        logged = [{k: r[k] for k in CURVE_FIELDS} for r in logs
                  if r["stage"] == "exploratory_val" and r["arm"] == label]
        require(points == logged and reports.summarize(points) == row["results"][label],
                "Curve, history and summary disagree")
        curves[label] = points
    return row, curves, history


def queue(tasks, sha, device, *, export=False):
    by_fold = {t[1]: t for t in tasks}
    records, histories, anchors = {}, {}, {}
    for arm, fold in JOB_ORDER:
        task = by_fold[fold]
        _, _, manifest, reference, report = task
        key = dict(config=CONFIG, arm=arm, fold=fold, bundle=sha, torch=str(torch.__version__),
                   data=base.fingerprint(base.identity(manifest, reference, report)))
        dest = ROOT/arm/f"fold{fold}"
        fresh = not dest.exists()
        if fresh:
            if device is None:
                continue
            gc.collect()
            torch.cuda.empty_cache()
            require(torch.cuda.mem_get_info(device)[0] >= 25*s.GIB, "Need 25 GiB free on GPU 0")
            dest.parent.mkdir(parents=True, exist_ok=True)
            folder = Path(tempfile.mkdtemp(prefix=f".fold{fold}-", dir=dest.parent))
            print("Starting fresh", arm, fold, folder, flush=True)
            result = run_fold(task, folder, device, arm)
            base.publish(folder/"report.json", dict(key=key, files=files(folder, arm), result=result))
        else:
            folder = dest
        row, curves, history = check_report(folder, key)
        if arm == "E5":
            anchors[fold] = row["backbone_sha256"]
        if arm in ("E12", "E13"):
            require(anchors.get(fold) == row["backbone_sha256"], "Different E5/E12/E13 backbone trajectory")
        if fresh:
            folder.rename(dest)
        for label, points in curves.items():
            records[label, fold] = points
        histories[arm, fold] = history
        print("Verified", arm, fold, row["results"], "seconds", row["seconds"], flush=True)
        if fresh and fold == FOLDS[-1]:
            reports.export(ROOT, records, histories, CONFIG, sha)
    if export or (device is not None and not fresh):
        require(bool(records), "No finished jobs to export")
        reports.export(ROOT, records, histories, CONFIG, sha)
    if device is not None:
        require(len(records) == 18 and len(histories) == 16, "Incomplete ablations")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    for name in ("preflight", "run", "report"):
        modes.add_argument("--"+name, action="store_true")
    args = parser.parse_args()
    os.umask(0o077)
    bundle = Path(sys.argv[0]).resolve()
    require(bundle.name == NAME+".pyz", "Use the exact packaged experiment")
    sha = base.digest(bundle)
    require(s.n.BATCH == s.BATCH == 16 and s.n.o.WEIGHT == .25 and v.SEED == s.SEED == 13
            and v.miib.MIIB_SETTINGS["view_noise"] == .2 and reports.LIMIT == LIMIT == 100
            and reports.FOLDS == FOLDS, "Changed constants")
    print(json.dumps(dict(config=CONFIG, sha256=sha, output=str(ROOT))), flush=True)
    settings = argparse.Namespace(runs=base.QUEUE, inputs=None, encoder="uni", cancers=["blca"], folds=list(FOLDS))
    tasks = list(base.discover(settings))
    require([(c, f) for c, f, *_ in tasks] == [("blca", i) for i in FOLDS], "Missing BLCA folds")
    for _, fold, manifest, _, report in tasks:
        with manifest.open(encoding="utf-8-sig", newline="") as fp:
            patients = list(csv.DictReader(fp))
        splits = {p["patient_id"].strip(): p["split"].strip().lower() for p in patients}
        counts = [list(splits.values()).count(split) for split in ("train", "val")]
        require(len(splits) == len(patients) and "" not in splits and set(splits.values()) == {"train", "val"}
                and counts == [report["train_patients"], report["validation_patients"]]
                and counts[0] in (303, 304, 305) and report["pathology_width"] == 1024, "Unexpected split")
        print("Fold", fold, "train, val", counts, "batch sizes", s.batch_sizes(counts[0]), flush=True)
    if args.preflight:
        queue(tasks, sha, None)
        print("Preflight OK. No GPU updates.", flush=True)
        return
    import fcntl
    with (base.DEFAULT/".blca234.lock").open("a") as lock, s.threadpool_limits(1, user_api="blas"):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.report:
            queue(tasks, sha, None, export=True)
            return
        require(torch.cuda.is_available() and "5090" in torch.cuda.get_device_name(0)
                and torch.cuda.get_device_properties(0).total_memory > 30*s.GIB
                and torch.cuda.is_bf16_supported(), "Requires a 32 GB RTX 5090 with BF16")
        device = torch.device("cuda:0")
        torch.cuda.set_device(device)
        torch.set_num_threads(2)
        torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        ROOT.mkdir(exist_ok=True)
        queue(tasks, sha, device)
