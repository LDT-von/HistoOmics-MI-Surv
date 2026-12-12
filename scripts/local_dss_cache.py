"""Recreate the local 379-patient development experiment from the archived input cache."""

import argparse
import csv
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import comparison_miib as miib
from comparison_batching import patient_batches
from cancer_parity import dct_bin_edges, discretize_labels, discrete_nll
from cancer_rna import fit_rna_scaler, transform_rna

SOURCE_MANIFEST = "70858aeffbde88a4f40fefde108e511a3c512e035bacbec7507009be4d2d3275"


class Bag:
    def __init__(self, x):
        self.x = x
        self.num_patches, self.feature_dim = x.shape
        self.padding = 0

    def blocks(self, size):
        assert size == self.num_patches
        return [None]

    def read_block(self, block, names):
        return (self.x,)


class BatchedMIIB(miib.FullQueryMIIB):
    """Local equal-length bags only. Same math, different floating point reduction order."""

    @staticmethod
    def path_readout(pool, path, rna=None):
        x = torch.cat(path, dim=0)
        return pool(x if rna is None else torch.cat([x, rna], dim=1))


def indices(cache, splits):
    patients = cache["patients"]
    if cache["source_hashes"]["manifest"] != SOURCE_MANIFEST or sorted(patients.values()) != list(
        range(379)
    ):
        raise ValueError("Expected the archived 379-patient DSS development data")
    seen = set()
    orders = []
    for fold in range(5):
        with (splits / f"fold_{fold}.csv").open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        t, v = [[patients[r[k]] for r in rows if r[k] in patients] for k in ("train", "val")]
        if sorted(t + v) != list(range(379)) or seen.intersection(v) or not v:
            raise ValueError("Invalid or overlapping splits")
        seen.update(v)
        orders.append((torch.tensor(t), torch.tensor(v)))
    if len(seen) != 379:
        raise ValueError("Missing validation patients")
    return orders


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, default=Path("../dss_crossfold_20261206"))
    p.add_argument("--splits", type=Path, default=Path("E:/SlotSPE/dataset_csv/splits/5fold/blca"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=3)
    p.add_argument("--archived-ssl", action="store_true")
    p.add_argument("--geometry-weight", type=float, default=0.0)
    p.add_argument("--prognosis-guided", action="store_true")
    args = p.parse_args()
    if args.archived_ssl and (args.geometry_weight or args.prognosis_guided):
        p.error("Archived encoders cannot be retrained with extra losses")
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda:0")
    cache = torch.load(args.archive / "sampled_cohort.pt", weights_only=True, map_location="cpu")
    orders = indices(cache, args.splits)
    x = cache["patches"]
    if x.shape != (379, 256, 1024):
        raise ValueError("Expected unpadded bags of size 256")
    # Local training uses batched attention to bound runtime on a 6 GB GPU.
    miib.FullQueryMIIB = BatchedMIIB
    for fold, (t, v) in enumerate(orders):
        start = time.perf_counter()
        time_train, event_train = [cache[k][t].numpy() for k in ("time", "event")]
        edges = dct_bin_edges(time_train, event_train, 4)
        y = torch.from_numpy(discretize_labels(time_train, edges))
        scaler = fit_rna_scaler(cache["rna"][t])
        rna = transform_rna(cache["rna"], scaler)
        g = torch.Generator().manual_seed(3)
        batches = [patient_batches(torch.randperm(len(t), generator=g), 8, 2) for _ in range(20)]
        train = dict(bags=[Bag(x[i]) for i in t], rna=rna[t], label=y, censorship=1 - cache["event"][t])
        val_bags = [Bag(x[i]) for i in v]
        plan = dict(
            settings=dict(patch_chunk_size=256, n_bins=4, lr=0.0005, weight_decay=0.0005),
            miib_settings=dict(miib.MIIB_SETTINGS),
            inputs=dict(path_dim=1024, rna_dim=rna.shape[1]),
        )
        torch.manual_seed(args.seed)
        if args.archived_ssl:
            if args.seed != 3:
                raise ValueError("Archived encoders only available for seed 3")
            if fold:
                src = args.archive / f"fold_{fold}"
                cfg = json.loads((src / "configuration.json").read_text(encoding="utf8"))
                for key, ix in [("train_ids", t), ("validation_ids", v)]:
                    if [cache["patients"][z] for z in cfg[key]] != ix.tolist():
                        raise ValueError("Inconsistent archived fold")
                ck = torch.load(src / "baseline.pt", weights_only=True, map_location="cpu")
                state, saved = ck["state"], ck["logits"]
            else:
                state = torch.load(
                    args.archive.parent / "dss_fold0_20261206" / "baseline_replay.pt",
                    weights_only=True,
                    map_location="cpu",
                )
                saved = state["val_logits"]
            history = []
            ssl = {}
        else:
            saved, state, history, ssl, _, _ = miib.fit_miib(
                plan,
                train,
                val_bags,
                rna[v],
                batches[:15],
                device,
                lambda z, b: discrete_nll(z.double(), b["label"], b["censorship"].double(), alpha=0.5),
                ssl_schedules=batches,
                geometry_weight=args.geometry_weight,
                prognosis_guided=args.prognosis_guided,
            )
        model = BatchedMIIB(**state["model_kwargs"]).to(device).eval().requires_grad_(False)
        model.load_state_dict(state["model_state"])
        ix = torch.cat((t, v))
        feats = miib.encode_probe_features(
            model, train["bags"] + val_bags, rna[ix], plan["settings"], device
        )
        probe = state["probe_state"]
        z = torch.nn.functional.linear(
            feats[len(t) :, : probe["weight"].shape[1]].to(device),
            probe["weight"].to(device),
            probe["bias"].to(device),
        ).cpu()
        torch.testing.assert_close(z, saved.cpu(), atol=1e-5, rtol=0)
        out = dict(
            train_size=len(t),
            time=cache["time"][ix],
            event=cache["event"][ix],
            four=feats,
            rna=rna[ix],
            mean=x[ix].mean(1),
            std=x[ix].std(1, unbiased=False),
            logits=z,
            seed=args.seed,
            ssl_epochs=10 if args.archived_ssl else 20,
            history=history,
            ssl=ssl,
            geometry_weight=args.geometry_weight,
            prognosis_guided=args.prognosis_guided,
            train_logits=torch.nn.functional.linear(
                feats[: len(t)], probe["weight"].cpu(), probe["bias"].cpu()
            ),
            indices=ix,
            model_state=model.cpu().state_dict(),
            model_kwargs=state["model_kwargs"],
        )
        torch.save(out, args.out / f"fold_{fold}.pt")
        print(f"Completed fold {fold}, {time.perf_counter() - start:.1f} s", flush=True)
        del out, model, state, train, val_bags


if __name__ == "__main__":
    main()
