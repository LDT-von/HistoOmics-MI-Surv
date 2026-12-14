"""BLCA DSS: one full matched MIIB per fold, two nested frozen-CLS readouts."""

import argparse
import json
import os
from pathlib import Path
import sys
import time
import tempfile

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
import torch
from threadpoolctl import threadpool_limits

import comparison_miib as miib
from scripts import run_5090 as base
from scripts import blca_convergence as convergence
from scripts.four_cls_heads import four_blocks, INDEPENDENT_RIDGE
from scripts.compare_survival_readouts import metrics
from scripts.paired_c_bootstrap import _fold_delta
from scripts.region_views import RegionBatch
import survival_readout as sr

HEADS = {"four": sr.CLS, "single_fusion": ("fusion",)}
OUT = base.DEFAULT / "MIIB_TWO_HEADS_V2_5090_uni/blca"
SEED = 13
GRAD_TOL = 1e-7


def record(folder, **row):
    line = json.dumps(row, allow_nan=False)
    with (folder / "history.jsonl").open("a", encoding="utf8") as f:
        print(line, file=f)
    print(line, flush=True)


def ssl_batch(model, primary, alternate, rna, device, ix):
    cfg = miib.MIIB_SETTINGS
    path = RegionBatch(*(miib.load_patches(b, ix, base.LENGTH, device) for b in (primary, alternate)))
    r = rna[ix].to(device)
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        views, cls = zip(*(model.ssl_view(path, r, cfg["view_noise"], return_cls=True) for _ in range(2)))
    obj, terms = miib.miib_loss(views, cfg, return_terms=True)
    geo = miib.cls_geometry_loss(cls, path, r)
    if path.calls != 2:
        raise RuntimeError("Missing SSL view")
    return obj + geo, dict(miib=obj.detach(), geometry=geo.detach(), **terms)


@torch.no_grad()
def fixed_training_loss(model, primary, alternate, rna, device):
    """Remeasure the same objective at the end of each epoch with common random numbers.

    Use training batch statistics, but leave the optimizer, BN buffers and
    subsequent training RNG streams untouched. No validation patients or labels.
    """
    n = len(primary)
    order = torch.randperm(n, generator=torch.Generator().manual_seed(3))
    buffers = [(buf, buf.clone()) for buf in model.buffers()]
    devices = [device] if device.type == "cuda" else []
    try:
        with torch.random.fork_rng(devices=devices):
            torch.random.default_generator.manual_seed(SEED)
            if devices:
                with torch.cuda.device(device):
                    torch.cuda.manual_seed(SEED)
            total = 0.0
            for ix in base.patient_batches(order, 8, 2):
                loss, _ = ssl_batch(model, primary, alternate, rna, device, ix)
                total = total + len(ix) * loss.double()
            value = total.item() / n
            if not np.isfinite(value):
                raise FloatingPointError("Nonfinite fixed training loss")
            return value
    finally:
        for current, saved in buffers:
            current.copy_(saved)


def train_encoder(primary, alternate, rna, device, folder, limit=convergence.MAX_EPOCH):
    n = len(primary)
    if limit < convergence.MIN_EPOCH or len(alternate) != n or len(rna) != n:
        raise ValueError("Invalid SSL budget or mismatched views")
    monitor = convergence.Monitor(primary, rna, base.LENGTH)
    cfg = miib.MIIB_SETTINGS
    torch.manual_seed(SEED)
    generator = torch.Generator().manual_seed(3)
    kwargs = dict(width=primary[0].feature_dim, rna_dim=rna.shape[1], heads=cfg["heads"])
    model = base.FlexibleMIIB(**kwargs).to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["ssl_lr"], weight_decay=cfg["ssl_weight_decay"])
    steps = 0
    for epoch in range(1, limit + 1):
        start = time.monotonic()
        total = {}
        count = 0
        lr = opt.param_groups[0]["lr"]
        for ix in base.patient_batches(torch.randperm(n, generator=generator), 8, 2):
            opt.zero_grad(set_to_none=True)
            loss, terms = ssl_batch(model, primary, alternate, rna, device, ix)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite SSL objective")
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True)
            opt.step()
            for key, term in dict(mean_grad_norm=grad, **terms).items():
                total[key] = total.get(key, 0.0) + len(ix) * term.double()
            count += len(ix)
            steps += 1
        means = {k: v.item() / n for k, v in total.items()}
        if count != n or means["mean_grad_norm"] <= 0 or not np.isfinite(list(means.values())).all():
            raise RuntimeError("Invalid SSL epoch")
        loss = means["miib"] + means["geometry"]
        fixed = fixed_training_loss(model, primary, alternate, rna, device)
        check = monitor.update(fixed, monitor.representations(model, device))
        state = dict(model_kwargs=kwargs, model_state=model.state_dict(), epoch=epoch)
        if monitor.best_epoch == epoch:
            torch.save(state, folder / "encoder_best.pt")
        record(
            folder,
            stage="ssl",
            epoch=epoch,
            steps=steps,
            lr=lr,
            loss=loss,
            fixed_train_loss=fixed,
            **means,
            **check,
            seconds=time.monotonic() - start,
        )
        if check["stale"] in (4, 8) or epoch in (60, 75, 90):
            opt.param_groups[0]["lr"] = max(1e-6, lr / 2)
        if check["stable"]:
            break
    torch.save(state, folder / "encoder_last.pt")
    # Only the end of the monitored window has passed the stability checks.
    selected = epoch if check["stable"] else monitor.best_epoch
    if selected != epoch:
        model.load_state_dict(
            torch.load(folder / "encoder_best.pt", map_location="cpu", weights_only=True)["model_state"]
        )
    return model.eval().requires_grad_(False), dict(
        epochs=epoch,
        steps=steps,
        best_epoch=monitor.best_epoch,
        best_ema=monitor.best,
        selected_epoch=selected,
        stop="stable" if check["stable"] else "max_epochs",
        final=check,
    )


def optimize(x, event, labels):
    """Only training rows enter the optimizer. Keep accepted iterates for post-fit diagnostics."""
    y, w = sr._weighted_targets(labels, event)
    init = np.zeros((x.shape[1] + 1, 4))
    init[-1] = sr._offsets(np.zeros(len(x)), y, w)

    def objective(flat):
        theta = flat.reshape(-1, 4)
        b = theta[:-1]
        z = x @ b + theta[-1]
        value = (w * np.logaddexp(0, z) - y * z).sum() / len(x) + 0.5 * INDEPENDENT_RIDGE * np.square(b).sum()
        g = (w * expit(z) - y) / len(x)
        return value, np.vstack((x.T @ g + INDEPENDENT_RIDGE * b, g.sum(0))).ravel()

    trace = []

    def save(flat):
        value, g = objective(flat)
        if not np.isfinite(value) or not np.isfinite(g).all() or not np.isfinite(flat).all():
            raise RuntimeError("Nonfinite readout iterate")
        trace.append((flat.copy().reshape(-1, 4), float(value), float(np.abs(g).max())))

    save(init.ravel())
    result = minimize(
        objective,
        init.ravel(),
        jac=True,
        method="L-BFGS-B",
        callback=save,
        options=dict(maxiter=300, gtol=GRAD_TOL, ftol=1e-15),
    )
    if (
        not result.success
        or result.nit != len(trace) - 1
        or not np.isfinite(result.fun)
        or not np.isfinite(result.jac).all()
        or np.max(np.abs(result.jac)) > GRAD_TOL
        or trace[-1][2] > GRAD_TOL
        or trace[-1][1] > min(t[1] for t in trace) + 1e-12
        or not np.array_equal(trace[-1][0].ravel(), result.x)
    ):
        raise RuntimeError(
            f"Readout failed: {result.message}, steps={len(trace) - 1}, grad_inf={trace[-1][2]:.6g}"
        )
    return trace, str(result.message)


def compare(features, ref, edges, folder, fold):
    blocks = four_blocks(features.astype(float))
    n = len(ref["train"][0])
    labels = {k: base.discretize_labels(ref[k][0], edges) for k in ("train", "val")}
    scores, risks, details = {}, {}, {}
    for name, keys in HEADS.items():
        start = time.monotonic()
        center = np.concatenate([blocks[k][:n].mean(0) for k in keys])
        centered = np.hstack([blocks[k] for k in keys]) - center
        # Equal total training energy for both designs. Duplicating Fusion
        # four times must not buy a fourfold reduction in effective ridge.
        energies = np.array([np.square(part[:n]).sum() / n for part in np.split(centered, len(keys), axis=1)])
        if not np.isfinite(energies).all() or (energies <= 1e-12).any():
            raise RuntimeError(f"Invalid or collapsed training block in {name}")
        scale = np.repeat(1 / np.sqrt(len(keys) * energies), blocks["fusion"].shape[1])
        design = centered * scale
        try:
            trace, reason = optimize(design[:n], ref["train"][1], labels["train"])
        except RuntimeError as error:
            record(folder, stage=name, failed=True, reason=str(error))
            raise
        # Use the checked terminal iterate, including when the objective ties.
        best = len(trace) - 1
        for step, (theta, loss, grad) in enumerate(trace):
            logits = design @ theta[:-1] + theta[-1]
            tr, _ = metrics(logits[:n], *ref["train"], labels["train"])
            va, risk = metrics(logits[n:], *ref["val"], labels["val"])
            record(folder, stage=name, step=step, objective=loss, grad_inf=grad, train=tr, val=va)
            if step == best:
                scores[name], risks[name] = va, risk
            for tag, index in (("best", best), ("last", len(trace) - 1)):
                if step == index:
                    np.savez(
                        folder / f"{name}_{tag}.npz",
                        keys=keys,
                        center=center,
                        scale=scale,
                        coef=theta[:-1],
                        intercept=theta[-1],
                        edges=edges,
                    )
        details[name] = dict(
            inputs=keys,
            width=len(center),
            steps=len(trace) - 1,
            best_step=best,
            grad_inf=trace[best][2],
            converged=trace[best][2] <= GRAD_TOL,
            train_mean_squared_norm=float(np.square(design[:n]).sum() / n),
            ridge=INDEPENDENT_RIDGE,
            stop=reason,
            seconds=time.monotonic() - start,
        )
    point, draws = _fold_delta(
        dict(
            time=ref["val"][0], event=ref["val"][1], candidate=risks["four"], baseline=risks["single_fusion"]
        ),
        2000,
        np.random.default_rng(SEED + fold),
    )
    delta = {k: scores["four"][k] - scores["single_fusion"][k] for k in ("c", "nll")}
    if not np.isclose(point, delta["c"]):
        raise RuntimeError("Inconsistent paired C")
    np.save(folder / "delta.npy", draws)
    return dict(scores=scores, heads=details, four_minus_single=delta)


def run_fold(manifest, reference, report, fold, device, folder, limit=convergence.MAX_EPOCH):
    start = time.monotonic()
    h = base.identity(manifest, reference, report)
    cohort = base.load_stream_manifest(manifest, "single_view", include_test=False)
    try:
        if base.stream_cohort_fingerprint(cohort, "single_view") != h["cohort_input"]:
            raise ValueError("Unexpected cohort input fingerprint")
        ref = base.read_reference(reference, cohort)
        edges = base.checked_edges(*ref["train"], report)
        tr, va = cohort["train"], cohort["val"]
        n = len(tr["ids"])
        sources = tr["bags"] + va["bags"]
        if (n, len(va["ids"]), ref["val"][1].sum(), sources[0].feature_dim) != (
            report["train_patients"],
            report["validation_patients"],
            report["validation_events"],
            report["pathology_width"],
        ):
            raise ValueError("Unexpected split counts or feature width")
        scaler = base.fit_rna_scaler(tr["rna"], "clamp")
        rna = base.transform_rna(torch.cat([tr["rna"], va["rna"]]), scaler)
        first_bags, alternate = [], []
        for i, src in enumerate(sources):
            ids = base.selection(src)
            first_bags.append(base.RealBag(base.rows(src, ids[0])))
            if i < n:
                alternate.append(base.RealBag(base.rows(src, ids[len(ids) // 2])))
        torch.save(scaler, folder / "rna_scaler.pt")
        model, ssl = train_encoder(first_bags[:n], alternate, rna[:n], device, folder, limit)
        x = miib.encode_probe_features(
            model, first_bags, rna, dict(patch_chunk_size=base.LENGTH), device
        ).numpy()
        if x.shape != (len(sources), 4 * model.width) or miib.PROBE_FEATURES != (
            "fusion_cls",
            "wsi_cls",
            "rna_cls",
            "synergy_cls",
        ):
            raise RuntimeError("Unexpected CLS layout")
        values = compare(x, ref, edges, folder, fold)
        for src in sources:
            src.assert_unchanged()
        base.identity(manifest, reference, report)
        return dict(
            train=n,
            val=len(va["ids"]),
            val_events=int(ref["val"][1].sum()),
            ssl=ssl,
            seconds=time.monotonic() - start,
            **values,
        )
    finally:
        base.close(cohort)


def check_row(row):
    if set(row["heads"]) != set(HEADS) or set(row["scores"]) != set(HEADS):
        raise ValueError("Expected exactly two readouts")
    for name, keys in HEADS.items():
        head = row["heads"][name]
        score = row["scores"][name]
        if (
            not head["converged"]
            or not 0 <= head["grad_inf"] <= GRAD_TOL
            or tuple(head["inputs"]) != keys
            or not np.isclose(head["train_mean_squared_norm"], 1.0)
            or head["ridge"] != INDEPENDENT_RIDGE
            or not 0 <= score["c"] <= 1
            or not 0 <= score["nll"] < float("inf")
        ):
            raise ValueError(f"Invalid or unconverged readout: {name}")
    for metric in ("c", "nll"):
        if not np.isclose(
            row["scores"]["four"][metric] - row["scores"]["single_fusion"][metric],
            row["four_minus_single"][metric],
            rtol=0,
            atol=1e-12,
        ):
            raise ValueError("Inconsistent paired difference")
    ssl = row["ssl"]
    if (
        ssl["stop"] not in ("stable", "max_epochs")
        or (ssl["stop"] == "stable") != ssl["final"]["stable"]
        or not convergence.MIN_EPOCH <= ssl["best_epoch"] <= ssl["epochs"] <= convergence.MAX_EPOCH
        or ssl["selected_epoch"] != (ssl["epochs"] if ssl["final"]["stable"] else ssl["best_epoch"])
    ):
        raise ValueError("Invalid SSL checkpoint selection")


def summarize(rows, draws):
    if [r["fold"] for r in rows] != list(range(5)) or np.shape(draws) != (5, 2000):
        raise ValueError("Expected five complete folds")
    for row in rows:
        check_row(row)
    limited = [r["fold"] for r in rows if r["ssl"]["stop"] == "max_epochs"]

    def stats(values):
        return dict(mean=float(np.mean(values)), sd=float(np.std(values, ddof=1)))

    samples = np.mean(draws, axis=0)
    valid = samples[np.isfinite(samples)]
    return dict(
        status="descriptive_only" if limited else "all_stable",
        folds=rows,
        scores={
            name: {k: stats([r["scores"][name][k] for r in rows]) for k in ("c", "nll")} for name in HEADS
        },
        four_minus_single={k: stats([r["four_minus_single"][k] for r in rows]) for k in ("c", "nll")},
        conditional_delta_c_95=np.quantile(valid, [0.025, 0.975]).tolist() if len(valid) else None,
        valid_repeats=int(len(valid)),
        ssl_limit=limited,
    )


def signature():
    return base.fingerprint(
        [
            base.protocol(),
            base.digest(Path(__file__)),
            base.digest(Path(sr.__file__)),
            *[
                base.digest(Path(__file__).with_name(f))
                for f in (
                    "four_cls_heads.py",
                    "paired_c_bootstrap.py",
                    "blca_convergence.py",
                    "replay_survival_queue.py",
                )
            ],
        ]
        + [base.digest(Path(__file__).resolve().parents[1] / "comparison_fold0.py")]
    )


ARTIFACTS = {
    "delta.npy",
    "history.jsonl",
    "encoder_best.pt",
    "encoder_last.pt",
    "rna_scaler.pt",
    *(f"{name}_{tag}.npz" for name in HEADS for tag in ("best", "last")),
}


def read_fold(dest, key):
    report = dest / "report.json"
    checksum = dest / "report.sha256"
    if not checksum.is_file() or not report.is_file() or checksum.read_text().strip() != base.digest(report):
        raise ValueError(f"Missing or damaged report in {dest}")
    row = json.loads(report.read_text())
    if (
        any(row[k] != v for k, v in key.items())
        or set(row["files"]) != ARTIFACTS
        or any(not (dest / k).is_file() or base.digest(dest / k) != v for k, v in row["files"].items())
    ):
        raise ValueError(f"Incompatible or damaged result in {dest}")
    check_row(row)
    draws = np.load(dest / "delta.npy", allow_pickle=False)
    if draws.shape != (2000,) or np.isinf(draws).any() or not np.isfinite(draws).any():
        raise ValueError("Invalid resampling data")
    return row, draws


def queue(tasks, root, device):
    rows, draws = [], []
    sig = signature()
    for cancer, fold, manifest, ref, report in tasks:
        dest = root / f"fold{fold}"
        key = dict(
            cancer=cancer,
            encoder="uni",
            endpoint="DSS",
            fold=fold,
            seed=SEED,
            protocol=sig,
            data_hash=base.fingerprint(report["input_sha256"]),
        )
        if not dest.exists() and (root / "summary.json").exists():
            raise ValueError("A completed summary has a missing fold")
        if not dest.exists() and device is None:
            continue
        if not dest.exists():
            folder = Path(tempfile.mkdtemp(prefix=f".fold{fold}-", dir=root))
            print("Training", fold, folder, flush=True)
            try:
                result = run_fold(manifest, ref, report, fold, device, folder)
                check_row(result)
            except Exception as exc:
                base.publish(folder / "failure.json", dict(**key, error=type(exc).__name__, reason=str(exc)))
                raise
            if signature() != sig:
                raise RuntimeError("Source changed during training")
            files = {k: base.digest(folder / k) for k in sorted(ARTIFACTS)}
            base.publish(folder / "report.json", dict(**key, **result, files=files))
            (folder / "report.sha256").write_text(
                base.digest(folder / "report.json") + "\n", encoding="ascii"
            )
            folder.rename(dest)
        row, samples = read_fold(dest, key)
        rows.append(row)
        draws.append(samples)
        print(fold, row["scores"], flush=True)
    if device is None and len(rows) < 5:
        return
    summary = summarize(rows, draws)
    path = root / "summary.json"
    if path.exists():
        if json.loads(path.read_text()) != summary:
            raise ValueError("Stored summary does not match verified folds")
    elif device is not None:
        base.publish(path, summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "folds"}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=base.QUEUE)
    parser.add_argument("--inputs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, default=OUT)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    args.encoder, args.cancers, args.folds = "uni", ["blca"], list(range(5))
    tasks = list(base.discover(args))
    if [(c, f) for c, f, *_ in tasks] != [("blca", f) for f in args.folds]:
        raise ValueError("Expected UNI BLCA folds 0..4")
    print("Verified five input pairs. Seed 13, matched SSL, four vs single_fusion.", flush=True)
    if not args.run:
        queue(tasks, args.out, None)
        return
    import fcntl

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    print(torch.cuda.get_device_name(device), flush=True)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.set_num_threads(2)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".queue.lock").open("a") as lock, threadpool_limits(1):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        queue(tasks, args.out, device)


if __name__ == "__main__":
    main()
