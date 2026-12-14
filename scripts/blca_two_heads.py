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
from scripts.four_cls_heads import four_blocks, INDEPENDENT_RIDGE
from scripts.compare_survival_readouts import metrics
from scripts.paired_c_bootstrap import _fold_delta
from scripts.region_views import RegionBatch
import survival_readout as sr

HEADS = {"four": sr.CLS, "single_fusion": ("fusion",)}
OUT = base.DEFAULT / "MIIB_TWO_HEADS_5090_uni/blca"
SEED = 13


def record(folder, **row):
    line = json.dumps(row, allow_nan=False)
    with (folder / "history.jsonl").open("a", encoding="utf8") as f:
        print(line, file=f)
    print(line, flush=True)


def train_encoder(primary, alternate, rna, device, folder, limit=60):
    n = len(primary)
    cfg = miib.MIIB_SETTINGS
    torch.manual_seed(SEED)
    generator = torch.Generator().manual_seed(3)
    kwargs = dict(width=primary[0].feature_dim, rna_dim=rna.shape[1], heads=cfg["heads"])
    model = base.FlexibleMIIB(**kwargs).to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["ssl_lr"], weight_decay=cfg["ssl_weight_decay"])
    best, ema, steps = float("inf"), None, 0
    for epoch in range(1, limit + 1):
        start = time.monotonic()
        total = np.zeros(3)
        count = 0
        lr = opt.param_groups[0]["lr"]
        for ix in base.patient_batches(torch.randperm(n, generator=generator), 8, 2):
            path = RegionBatch(*(miib.load_patches(b, ix, base.LENGTH, device) for b in (primary, alternate)))
            r = rna[ix].to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                views, cls = zip(
                    *(model.ssl_view(path, r, cfg["view_noise"], return_cls=True) for _ in range(2))
                )
            obj = miib.miib_loss(views, cfg)
            geo = miib.cls_geometry_loss(cls, path, r)
            if path.calls != 2:
                raise RuntimeError("Missing SSL view")
            (obj + geo).backward()
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), float("inf"), error_if_nonfinite=True)
            opt.step()
            total += len(ix) * np.array([obj.item(), geo.item(), grad.item()])
            count += len(ix)
            steps += 1
        if count != n or total[2] <= 0 or not np.isfinite(total).all():
            raise RuntimeError("Invalid SSL epoch")
        obj, geo, grad = total / n
        loss = obj + geo
        ema = loss if ema is None else 0.7 * ema + 0.3 * loss
        state = dict(model_kwargs=kwargs, model_state=model.state_dict(), epoch=epoch)
        if ema < best - 1e-3:
            best, best_epoch = ema, epoch
            torch.save(state, folder / "encoder_best.pt")
        stale = epoch - best_epoch
        record(
            folder,
            stage="ssl",
            epoch=epoch,
            steps=steps,
            lr=lr,
            miib=obj,
            geometry=geo,
            loss=loss,
            ema=ema,
            mean_grad_norm=grad,
            best_epoch=best_epoch,
            seconds=time.monotonic() - start,
        )
        if stale in (4, 8):
            opt.param_groups[0]["lr"] = max(1e-6, lr / 2)
        if epoch >= 20 and stale >= 12:
            break
    torch.save(state, folder / "encoder_last.pt")
    model.load_state_dict(
        torch.load(folder / "encoder_best.pt", map_location="cpu", weights_only=True)["model_state"]
    )
    return model.eval().requires_grad_(False), dict(
        epochs=epoch,
        steps=steps,
        best_epoch=best_epoch,
        best_ema=best,
        stop="plateau" if epoch >= 20 and stale >= 12 else "limit",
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
        trace.append((flat.copy().reshape(-1, 4), float(value), float(np.abs(g).max())))

    save(init.ravel())
    result = minimize(
        objective,
        init.ravel(),
        jac=True,
        method="L-BFGS-B",
        callback=save,
        options=dict(maxiter=300, gtol=1e-7, ftol=1e-14),
    )
    if (
        not np.isfinite(result.fun)
        or not np.isfinite(result.jac).all()
        or not np.array_equal(trace[-1][0].ravel(), result.x)
    ):
        raise RuntimeError("Invalid optimizer result")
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
        # Fixed scale per block, even when the other three blocks are absent.
        scale = np.repeat(
            [
                np.sqrt(0.25 / max(np.square(part[:n]).sum() / n, 1e-12))
                for part in np.split(centered, len(keys), axis=1)
            ],
            blocks["fusion"].shape[1],
        )
        design = centered * scale
        trace, reason = optimize(design[:n], ref["train"][1], labels["train"])
        best = min(range(len(trace)), key=lambda i: trace[i][1])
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
            converged=trace[best][2] <= 1e-7,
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


def run_fold(manifest, reference, report, fold, device, folder, limit=60):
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
        if x.shape != (len(sources), 4 * model.width) or miib.PROBE_FEATURES[0] != "fusion_cls":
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


def summarize(rows, draws):
    if [r["fold"] for r in rows] != list(range(5)) or np.shape(draws) != (5, 2000):
        raise ValueError("Expected five complete folds")

    def stats(values):
        return dict(mean=float(np.mean(values)), sd=float(np.std(values, ddof=1)))

    samples = np.mean(draws, axis=0)
    valid = samples[np.isfinite(samples)]
    return dict(
        folds=rows,
        scores={
            name: {k: stats([r["scores"][name][k] for r in rows]) for k in ("c", "nll")} for name in HEADS
        },
        four_minus_single={k: stats([r["four_minus_single"][k] for r in rows]) for k in ("c", "nll")},
        conditional_delta_c_95=np.quantile(valid, [0.025, 0.975]).tolist() if len(valid) else None,
        valid_repeats=int(len(valid)),
        ssl_limit=[r["fold"] for r in rows if r["ssl"]["stop"] == "limit"],
        heads_above_tolerance=[[r["fold"], k] for r in rows for k in HEADS if not r["heads"][k]["converged"]],
    )


def signature():
    return base.fingerprint(
        [
            base.protocol(),
            base.digest(Path(__file__)),
            base.digest(Path(sr.__file__)),
            *[
                base.digest(Path(__file__).with_name(f))
                for f in ("four_cls_heads.py", "paired_c_bootstrap.py")
            ],
        ]
    )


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
        if not dest.exists():
            folder = Path(tempfile.mkdtemp(prefix=f".fold{fold}-", dir=root))
            print("Training", fold, folder, flush=True)
            result = run_fold(manifest, ref, report, fold, device, folder)
            if signature() != sig:
                raise RuntimeError("Source changed during training")
            files = {p.name: base.digest(p) for p in folder.iterdir()}
            base.publish(folder / "report.json", dict(**key, **result, files=files))
            folder.rename(dest)
        row = json.loads((dest / "report.json").read_text())
        if (
            any(row[k] != v for k, v in key.items())
            or set(row["scores"]) != set(HEADS)
            or any(base.digest(dest / k) != v for k, v in row["files"].items())
        ):
            raise ValueError("Incompatible or damaged result, use a fresh --out")
        rows.append(row)
        draws.append(np.load(dest / "delta.npy", allow_pickle=False))
        print(fold, row["scores"], flush=True)
    summary = summarize(rows, draws)
    base.publish(root / "summary.json", summary)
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
