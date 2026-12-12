"""Cross-region training on the authorized development folds only. Outputs are private."""

import argparse
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

import comparison_miib as miib
from cancer_parity import dct_bin_edges, discretize_labels, discrete_nll
from cancer_rna import fit_rna_scaler, transform_rna
from comparison_batching import patient_batches
from scripts.interaction_features import (
    inputs,
    background,
    check_source,
    checksum,
    source_path,
    now,
    COHORTS,
    SEEDS,
    CACHE_HASH,
)
from scripts.local_dss_cache import Bag
from scripts.local_dss_cache import BatchedMIIB
from scripts.miib_subbags import patient_rows
from scripts.region_views import region_training, view_ids
from scripts.train_guided_blca import matches_text

VARIANT = "two_disjoint_training_bags_v1"


SOURCES = ("train_region_views.py", "region_views.py", "miib_subbags.py")


def prepare_views(data, args, hashes):
    """Cache private bags in the archive order. Never use held-out rows as augmentation for another case."""
    dest = args.out / "regions.pt"
    marker = args.out / "regions.json"
    previous = args.bags / "manifest.json"
    prior = json.loads(previous.read_text())
    stats = args.bags / "stats.pt"
    if (
        prior["cache"] != CACHE_HASH
        or checksum(args.manifest) != prior["manifest"]
        or prior["stats"] != checksum(stats)
        or not matches_text(Path(__file__).with_name("miib_subbags.py"), prior["source"])
    ):
        raise ValueError("Mismatched prior pathology selection")
    count = torch.load(stats, weights_only=True, map_location="cpu")["count"]
    key = dict(sources=hashes, prior=checksum(previous), cache=CACHE_HASH, selection=prior["manifest"])
    if marker.exists():
        rec = json.loads(marker.read_text())
        if rec["key"] != key or checksum(dest) != rec["result"]:
            raise ValueError("Stale region cache")
    else:
        if dest.exists():
            raise ValueError("Unverified region cache")
        second = torch.empty_like(data["patches"])
        holdout = torch.zeros((len(second), 2, *second.shape[1:]), dtype=second.dtype)
        seen = set()
        for ix, patches in patient_rows(args.manifest, data):
            if ix in seen or int(count[ix]) != len(patches):
                raise ValueError("Unexpected bag count or duplicate")
            seen.add(ix)
            _, j, u, v = view_ids(len(patches))
            second[ix] = patches[j]
            if u is not None:
                holdout[ix, 0] = patches[u]
                holdout[ix, 1] = patches[v]
        if len(seen) != len(second):
            raise ValueError("Incomplete private cache")
        with dest.open("xb") as f:
            torch.save(dict(second=second, holdout=holdout, count=count), f)
        del second, holdout
        rec = dict(
            key=key,
            result=checksum(dest),
            n_disjoint=int((count >= 2).sum()),
            n_audit=int((count >= 4).sum()),
        )
        with marker.open("x") as f:
            json.dump(rec, f, indent=2)
    return torch.load(dest, weights_only=True, map_location="cpu", mmap=True), rec


@torch.no_grad()
def extra_representations(model, regions, va, rna, settings, device):
    eligible = regions["count"][va] >= 4
    extra = regions["holdout"][va[eligible]]
    if not len(extra):
        raise ValueError("No held-out bags")
    return torch.stack(
        [
            miib.encode_probe_features(
                model, [Bag(p) for p in extra[:, j]], rna[va[eligible]], settings, device
            )
            for j in range(2)
        ],
        dim=1,
    )


def train_one(data, regions, c, order, seed, device):
    tr, va = order
    n = len(tr)
    x = data["patches"]
    if x.shape != (379, 256, 1024):
        raise ValueError("Wrong pathology patch dimensions")
    rna = transform_rna(data["rna"], fit_rna_scaler(data["rna"][tr]))
    idx = torch.cat(order)
    if not torch.equal(rna[idx], c["rna"]):
        raise ValueError("Training RNA transform differs from baseline")
    t, e = [data[k][tr].numpy() for k in ("time", "event")]
    y = torch.from_numpy(discretize_labels(t, dct_bin_edges(t, e, 4)))
    g = torch.Generator().manual_seed(3)
    batches = [patient_batches(torch.randperm(n, generator=g), 8, 2) for _ in range(20)]
    train = dict(bags=[Bag(x[i]) for i in tr], rna=rna[tr], label=y, censorship=1 - data["event"][tr])
    val = [Bag(x[i]) for i in va]
    plan = dict(
        settings=dict(patch_chunk_size=256, n_bins=4, lr=0.0005, weight_decay=0.0005),
        miib_settings=dict(miib.MIIB_SETTINGS),
        inputs=dict(path_dim=1024, rna_dim=rna.shape[1]),
    )
    torch.manual_seed(seed)
    # Reuse the original training routine in this single-process experiment.
    alternate = [Bag(regions["second"][i]) for i in tr]
    with region_training(train["bags"], alternate) as audit:
        saved, state, history, ssl, _, _ = miib.fit_miib(
            plan,
            train,
            val,
            rna[va],
            batches[:15],
            device,
            lambda z, b: discrete_nll(z.double(), b["label"], b["censorship"].double(), alpha=0.5),
            ssl_schedules=batches,
            geometry_weight=1.0,
        )
    if state["model_kwargs"] != c["model_kwargs"] or [r["batches"] for r in ssl["history"]] != [
        r["batches"] for r in c["ssl"]["history"]
    ]:
        raise ValueError("Model shape or update schedule changed")
    if (
        audit["ssl_batches"] != ssl["optimizer_steps"]
        or audit["geometry_batches"] != ssl["optimizer_steps"]
        or audit["paired_patients"] != 20 * n
    ):
        raise ValueError("Unpaired batch or missing training view")
    audit.update(
        train_disjoint=int((regions["count"][tr] >= 2).sum()),
        val_audit=int((regions["count"][va] >= 4).sum()),
    )
    model = BatchedMIIB(**state["model_kwargs"]).to(device).eval().requires_grad_(False)
    model.load_state_dict(state["model_state"], strict=True)
    feats = miib.encode_probe_features(model, train["bags"] + val, rna[idx], plan["settings"], device)
    head = state["probe_state"]
    z = torch.nn.functional.linear(
        feats[n:].to(device), head["weight"].to(device), head["bias"].to(device)
    ).cpu()
    torch.testing.assert_close(z, saved.cpu(), atol=1e-5, rtol=0)
    extra = extra_representations(model, regions, va, rna, plan["settings"], device)
    # Copy out the candidate weights before loading the baseline for the same two extra views.
    new_state = {k: v.cpu() for k, v in model.state_dict().items()}
    model.load_state_dict(c["model_state"], strict=True)
    reference = extra_representations(model, regions, va, rna, plan["settings"], device)
    return dict(
        variant=VARIANT,
        seed=seed,
        indices=idx,
        train_size=n,
        four=feats,
        extra=extra,
        reference=reference,
        eligible=regions["count"][va] >= 4,
        model_state=new_state,
        model_kwargs=state["model_kwargs"],
        probe_state={k: v.cpu() for k, v in head.items()},
        ssl=ssl,
        history=history,
        logits=z,
        audit=audit,
    )


def run(args):
    archive = args.archive / "sampled_cohort.pt"
    if checksum(archive) != CACHE_HASH:
        raise ValueError("Unexpected patient data")
    data = torch.load(archive, weights_only=True, map_location="cpu", mmap=True)
    orders, _ = background(data, args.splits, args.site_root)
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if (out / "training.json").exists():
        raise ValueError("Completed run already exists")
    files = [Path(__file__).with_name(k) for k in SOURCES]
    hashes = {p.name: checksum(p) for p in files}
    regions, rec = prepare_views(data, args, hashes)
    print("Views verified", rec["n_disjoint"], rec["n_audit"], now(), flush=True)
    manifest = dict(
        regions=rec,
        schedule_seed=3,
        start=now(),
        variant=VARIANT,
        seed_order=SEEDS,
        source_sha256=hashes,
        cache_sha256=CACHE_HASH,
        files={},
    )
    for group in COHORTS:
        for seed in SEEDS:
            for fold, order in enumerate(orders[group]):
                key = f"{group}_{fold}_{seed}"
                dest = out / (key + ".pt")
                marker = out / (key + ".json")
                src = source_path(args.controls, args.site_root, group, seed, fold)
                ck = checksum(src)
                c = torch.load(src, weights_only=True, map_location="cpu", mmap=True)
                check_source(c, seed, order, data)
                if marker.exists():
                    record = json.loads(marker.read_text())
                    if (
                        record["source"] != hashes
                        or record["regions"] != rec["result"]
                        or record["baseline"] != ck
                        or record["result"] != checksum(dest)
                    ):
                        raise ValueError("Stale prior fold")
                else:
                    if dest.exists() or {p.name: checksum(p) for p in files} != hashes:
                        raise ValueError("Unverified fold or changed source")
                    start = time.monotonic()
                    model = train_one(data, regions, c, order, seed, torch.device("cuda:0"))
                    if checksum(src) != ck:
                        raise ValueError("Baseline changed")
                    with dest.open("xb") as f:
                        torch.save(model, f)
                    del model
                    record = dict(
                        source=hashes,
                        regions=rec["result"],
                        baseline=ck,
                        result=checksum(dest),
                        seconds=round(time.monotonic() - start, 2),
                    )
                    with marker.open("x") as f:
                        json.dump(record, f, indent=2)
                    print("Completed", key, now(), record["seconds"], flush=True)
                manifest["files"][key] = record
    if checksum(archive) != CACHE_HASH or checksum(out / "regions.pt") != rec["result"]:
        raise ValueError("Patient archive changed")
    manifest["end"] = now()
    with (out / "training.json").open("x") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    inputs(parser)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--bags", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    run(args)
