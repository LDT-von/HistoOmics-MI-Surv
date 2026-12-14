"""Train paired MIIB controls directly from the completed Linux DSS queue. No Windows cache required."""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
from unittest.mock import patch

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from threadpoolctl import threadpool_limits
import torch

import comparison_miib as miib
from cancer_parity import dct_bin_edges, discrete_nll, discretize_labels
from cancer_rna import fit_rna_scaler, transform_rna
from cancer_stream_data import load_stream_manifest, stream_cohort_fingerprint
from comparison_batching import patient_batches
from comparison_fold0 import close, digest, read_reference
from comparison_miib import FullQueryMIIB
from scripts.local_dss_cache import Bag, BatchedMIIB
from scripts.miib_mass import mass_pair
from scripts.miib_subbags import LENGTH, bag_indices
from scripts.multiseed_survival import score
from scripts.paired_ssl_control import compare
from scripts.region_views import RegionMIIB, region_training
from scripts.replay_survival_queue import jobs, identify_inputs
from scripts.ssl_pair_control import ssl_pairing, donors
from scripts.summarize_5090 import summarize

DEFAULT = Path("/data1/decur_runs")
QUEUE = DEFAULT / "HISTOOMICS_10CANCER_5FOLD_20261210"


class RealBag(Bag):
    def blocks(self, size):
        if not 0 < self.num_patches <= size:
            raise ValueError("Unexpected training view length")
        return [None]


class FlexibleMIIB(RegionMIIB):
    @staticmethod
    def path_readout(pool, path, rna=None):
        # Real short slides stay in the cohort, with no padding or fabricated patches.
        if len({x.shape[1] for x in path}) == 1:
            return BatchedMIIB.path_readout(pool, path, rna)
        return FullQueryMIIB.path_readout(pool, path, rna)


def sites_for(ids):
    if any(not re.fullmatch(r"TCGA-[A-Za-z0-9]{2}-[A-Za-z0-9]{4}", x) for x in ids):
        raise ValueError("Expected TCGA patient identifiers for the site control")
    return np.unique([x.split("-")[1] for x in ids], return_inverse=True)[1]


def selection(src):
    n = src.n_patches
    if n <= 0:
        raise ValueError("No real patches")
    if n < LENGTH:
        return np.arange(n)[None, :]
    return bag_indices(n)


def rows(src, ids):
    x = src.read_rows(ids.tolist()).float()
    if x.shape != (len(ids), src.feature_dim) or not torch.isfinite(x).all():
        raise ValueError("Invalid WSI rows")
    return x


def fit_arm(primary, secondary, rna, labels, event, mapping, seed, device, epochs, probe_epochs):
    n = len(mapping)
    settings = dict(patch_chunk_size=LENGTH, n_bins=4, lr=5e-4, weight_decay=5e-4)
    plan = dict(
        settings=settings,
        miib_settings=dict(miib.MIIB_SETTINGS),
        inputs=dict(path_dim=primary[0].feature_dim, rna_dim=rna.shape[1]),
    )
    g = torch.Generator().manual_seed(3)
    schedule = [patient_batches(torch.randperm(n, generator=g), 8, 2) for _ in range(epochs)]
    train = dict(
        bags=primary[:n],
        rna=rna[:n],
        label=torch.from_numpy(labels),
        censorship=1 - torch.as_tensor(event, dtype=torch.float32),
    )
    torch.manual_seed(seed)
    with (
        region_training(train["bags"], secondary) as views,
        patch.object(miib, "FullQueryMIIB", FlexibleMIIB),
        ssl_pairing(mapping) as boundary,
    ):
        logits, state, _, ssl, _, _ = miib.fit_miib(
            plan,
            train,
            primary[n:],
            rna[n:],
            schedule[:probe_epochs],
            device,
            lambda z, b: discrete_nll(z.double(), b["label"], b["censorship"].double(), alpha=0.5),
            ssl_schedules=schedule,
            geometry_weight=1.0,
        )
    if (
        views["paired_patients"] != epochs * n
        or views["ssl_batches"] != ssl["optimizer_steps"]
        or views["geometry_batches"] != ssl["optimizer_steps"]
        or boundary["probe_calls"] != 1
    ):
        raise ValueError("Incomplete two-view schedule")
    model = FlexibleMIIB(**state["model_kwargs"])
    model.load_state_dict(state["model_state"], strict=True)
    model.project = torch.nn.Identity()
    model = model.to(device).eval().requires_grad_(False)
    first = miib.encode_probe_features(model, primary, rna, settings, device)
    head = state["probe_state"]
    replay = torch.nn.functional.linear(
        first[n:].to(device), head["weight"].to(device), head["bias"].to(device)
    )
    torch.testing.assert_close(replay.cpu(), logits.cpu(), atol=1e-5, rtol=1e-5)
    return model, first, logits.cpu().numpy()


@torch.no_grad()
def large_features(model, whole, k, rna, device):
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        path = whole[None] + model.path_type
        tokens = model.rna_input(rna)
        offset = -math.log(k)
        a = mass_pair(model.fusion, path, tokens, offset)[1]
        b = mass_pair(model.fusion, path, None, offset)[1]
        c = model.fusion(tokens).float()
        d = mass_pair(model.synergy, path, tokens, offset)[1]
        return torch.cat((a, b, c, d), dim=1)[0].cpu()


def identity(manifest, reference, report):
    hashes = report["input_sha256"]
    if digest(manifest) != hashes["manifest"] or digest(reference) != hashes["survival_reference"]:
        raise ValueError("Unexpected input hash")
    with manifest.open(encoding="utf-8-sig", newline="") as f:
        if any(row["split"].strip().lower() not in ("train", "val") for row in csv.DictReader(f)):
            raise ValueError("Only train and val are permitted")
    return hashes


def checked_edges(train_time, train_event, report):
    """Verify the archived bins but always use the training-fold quantiles."""
    edges = dct_bin_edges(train_time, train_event, 4)
    saved = report.get("bin_edges")
    if not isinstance(saved, list) or len(saved) != len(edges):
        raise ValueError("Unexpected training-fold bin edges")
    # Legacy JSON writes both open ends as null. Never fill a missing cutpoint.
    if saved[0] is None and saved[-1] is None:
        saved = [-np.inf, *saved[1:-1], np.inf]
    if not np.array_equal(edges, np.asarray(saved, dtype=np.float64)):
        raise ValueError("Unexpected training-fold bin edges")
    return edges


def run_fold(manifest, reference, report, fold, seed, device, epochs=20, probe_epochs=15):
    if not 1 <= probe_epochs <= epochs:
        raise ValueError("Invalid fixed epoch budget")
    h = identity(manifest, reference, report)
    cohort = load_stream_manifest(manifest, "single_view", include_test=False)
    try:
        if stream_cohort_fingerprint(cohort, "single_view") != h["cohort_input"]:
            raise ValueError("Unexpected cohort input fingerprint")
        ref = read_reference(reference, cohort)
        edges = checked_edges(*ref["train"], report)
        tr, va = cohort["train"], cohort["val"]
        n = len(tr["ids"])
        sources = tr["bags"] + va["bags"]
        if (
            n != report["train_patients"]
            or len(va["ids"]) != report["validation_patients"]
            or ref["val"][1].sum() != report["validation_events"]
            or sources[0].feature_dim != report["pathology_width"]
        ):
            raise ValueError("Report patient counts, events or width mismatch")
        mapping = donors(sites_for(tr["ids"]), "original", fold)
        changed = int((mapping != torch.arange(n)).sum())
        if not changed:
            raise ValueError("No eligible training patients for the control")
        scaler = fit_rna_scaler(tr["rna"], "clamp")
        rna = transform_rna(torch.cat((tr["rna"], va["rna"])), scaler)
        primary, secondary = [], []
        for i, src in enumerate(sources):
            ids = selection(src)
            primary.append(RealBag(rows(src, ids[0])))
            if i < n:
                secondary.append(RealBag(rows(src, ids[len(ids) // 2])))
        labels = discretize_labels(ref["train"][0], edges)
        arms = []
        for name, assign in (("matched", torch.arange(n)), ("control", mapping)):
            print(name, "SSL", epochs, "probe", probe_epochs, flush=True)
            arms.append(
                fit_arm(
                    primary,
                    secondary,
                    rna,
                    labels,
                    ref["train"][1],
                    assign,
                    seed,
                    device,
                    epochs,
                    probe_epochs,
                )
            )
        first = [a[1] for a in arms]
        large = [torch.empty_like(x) for x in first]
        stats = {k: [] for k in ("mean", "std")}
        small = {k: [] for k in stats}
        counts = []
        for i, src in enumerate(sources):
            ids = selection(src)
            k = len(ids)
            counts.append(k)
            whole = rows(src, ids.T.reshape(-1))
            torch.testing.assert_close(whole[::k], primary[i].x, atol=0, rtol=0)
            for dest, x in ((stats, whole), (small, primary[i].x)):
                std, mean = torch.std_mean(x, dim=0, unbiased=False)
                dest["mean"].append(mean)
                dest["std"].append(std)
            if k == 1:
                for target, base in zip(large, first):
                    target[i] = base[i]
            else:
                x = whole.to(device)
                for target, (model, base, _) in zip(large, arms):
                    target[i] = large_features(model, x, k, rna[i : i + 1].to(device), device)
                    torch.testing.assert_close(
                        target[i].chunk(4)[2], base[i].chunk(4)[2], rtol=0, atol=0
                    )
            src.assert_unchanged()
            src.close()
        identity(manifest, reference, report)
        c = dict(
            train_size=n,
            indices=torch.arange(len(sources)),
            rna=rna,
            time=torch.from_numpy(np.concatenate([ref[s][0] for s in ("train", "val")])),
            event=torch.from_numpy(np.concatenate([ref[s][1] for s in ("train", "val")])),
        )
        t, e = ref["val"]
        outcome = t, e, discretize_labels(t, edges)

        def evaluate(features, raw):
            logits = compare(c, *features, {k: torch.stack(v) for k, v in raw.items()})
            return score(logits, outcome)[0]

        return dict(
            train_size=n,
            train_changed=changed,
            val_size=len(t),
            val_events=int(e.sum()),
            short_patients=sum(src.n_patches < LENGTH for src in sources),
            one_bag_patients=counts.count(1),
            scores=evaluate(large, stats),
            small_scores=evaluate(first, small),
            probe_scores=score({"matched": arms[0][2], "control": arms[1][2]}, outcome)[0],
        )
    finally:
        close(cohort)


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def discover(args):
    groups = jobs(args.runs, args.encoder, args.cancers)
    roots = args.inputs or [p for p in (args.runs, DEFAULT / "MULTICANCER_5FOLD_INPUTS") if p.is_dir()]
    paths = identify_inputs(roots, [row for group in groups.values() for row in group.values()])
    for cancer, group in groups.items():
        roster = None
        seen = set()
        for fold, (_, report) in sorted(group.items()):
            if (
                report["endpoint"] != "DSS"
                or report["rna_scaling"] != "clamp"
                or "prognosis_guidance" in report["ssl"]
            ):
                raise ValueError("Expected original DSS queue")
            h = report["input_sha256"]
            manifest, ref = paths[h["manifest"]], paths[h["survival_reference"]]
            identity(manifest, ref, report)
            with ref.open(encoding="utf-8-sig", newline="") as f:
                records = list(csv.DictReader(f))
            current = {r["patient_id"].strip(): (float(r["time"]), float(r["event"])) for r in records}
            if any(r["split"].strip() not in ("train", "val") for r in records):
                raise ValueError("Unexpected reference split")
            sites_for(list(current))
            valid = {r["patient_id"].strip() for r in records if r["split"].strip() == "val"}
            if (
                len(current) != len(records)
                or not valid
                or seen.intersection(valid)
                or (roster is not None and roster != current)
            ):
                raise ValueError("Invalid five-fold membership or labels")
            roster = current
            seen.update(valid)
            if fold in args.folds:
                train = [values for patient, values in current.items() if patient not in valid]
                if not train:
                    raise ValueError("Empty training fold")
                train_time, train_event = zip(*train)
                checked_edges(train_time, train_event, report)
                yield cancer, fold, manifest, ref, report
        if set(roster) != seen:
            raise ValueError("Validation folds do not cover the cohort")


def publish(path, report):
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with tmp.open("x", encoding="utf-8") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    os.replace(tmp, path)


def protocol():
    root = Path(__file__).resolve().parents[1]
    paths = [
        root / k
        for k in (
            "comparison_miib.py",
            "comparison_batching.py",
            "cancer_rna.py",
            "cancer_parity.py",
            "survival_readout.py",
            "cancer_stream_data.py",
            "cancer_single_view.py",
        )
    ]
    paths.extend(
        Path(__file__).with_name(k + ".py")
        for k in (
            "run_5090",
            "region_views",
            "miib_mass",
            "ssl_pair_control",
            "miib_subbags",
            "local_dss_cache",
            "paired_ssl_control",
            "paired_modalities",
            "branch_late",
            "multiseed_survival",
            "compare_survival_readouts",
        )
    )
    return fingerprint({p.name: digest(p) for p in paths})


def queue(args):
    tasks = list(discover(args))
    sig = protocol()
    print(
        len(tasks),
        "verified input pairs,",
        len(tasks) * len(args.seeds),
        "seed runs",
        args.encoder,
        flush=True,
    )
    if args.preflight:
        return
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise ValueError("Run on the CUDA server or use --preflight")
    torch.cuda.set_device(device)
    print(torch.cuda.get_device_name(device), flush=True)
    root = args.out or DEFAULT / ("MIIB_PAIR_5090_" + args.encoder)
    root.mkdir(parents=True, exist_ok=True)
    import fcntl

    with (root / ".queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

        def summary():
            reports = []
            for path in sorted(root.glob("*_fold*/s*/report.json")):
                row = json.loads(path.read_text())
                if (
                    path
                    != root / f"{row['cancer']}_fold{row['fold']}" / f"s{row['seed']}" / "report.json"
                ):
                    raise ValueError("Report directory mismatch")
                reports.append(row)
            if any(r["protocol"] != sig or r["encoder"] != args.encoder for r in reports):
                raise ValueError("Use a fresh output root for changed code or encoder")
            return summarize(reports)

        summary()
        for cancer, fold, manifest, ref, report in tasks:
            for seed in args.seeds:
                dest = root / f"{cancer}_fold{fold}" / f"s{seed}"
                target = dest / "report.json"
                key = dict(
                    cancer=cancer,
                    fold=fold,
                    seed=seed,
                    protocol=sig,
                    encoder=args.encoder,
                    data_hash=fingerprint(report["input_sha256"]),
                )
                if target.exists():
                    done = json.loads(target.read_text())
                    if any(done[k] != v for k, v in key.items()):
                        raise ValueError("Inconsistent previous result")
                    print("skip", cancer, fold, seed, flush=True)
                    continue
                dest.mkdir(parents=True, exist_ok=True)
                print("run", cancer, fold, seed, flush=True)
                values = run_fold(manifest, ref, report, fold, seed, device)
                if protocol() != sig:
                    raise ValueError("Source changed while running")
                row = {**key, **values}
                summarize([row])
                publish(target, row)
                publish(root / "summary.json", summary())
                print("done", cancer, fold, seed, values["scores"]["matched_joint"], flush=True)
        publish(root / "summary.json", summary())


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=Path, default=QUEUE)
    p.add_argument("--inputs", nargs="+", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--encoder", choices=("uni", "uni2-h"), default="uni")
    p.add_argument("--cancers", nargs="+", default=["blca"])
    p.add_argument("--folds", type=int, nargs="+", choices=range(5), default=[0], help="Default: fold 0 only")
    p.add_argument("--seeds", type=int, nargs="+", choices=(13, 29), default=[13], help="Default: seed 13 only")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--preflight", action="store_true")
    return p.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    with threadpool_limits(limits=1):
        queue(args)
