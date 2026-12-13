"""Exact re-pairing of held-out WSI and RNA within fold and tissue source site. Private diagnostics only."""

import argparse
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from scripts.coverage_features import SOURCES, arguments, check_patient, references
from scripts.interaction_features import CACHE_HASH, COHORTS, SEEDS, checksum, now
from scripts.local_dss_cache import BatchedMIIB
from scripts.miib_mass import mass_pair
from scripts.miib_subbags import patient_rows
from scripts.paired_coverage import get_wide
from scripts.paired_region_views import read, read_pairs
from scripts.train_guided_blca import matches_text

SOURCES_PAIR = ("pairing_features.py", *SOURCES)


def add_inputs(p):
    arguments(p)
    p.add_argument("--features", type=Path, required=True)


def inputs(args):
    data, sites, orders, saved, count, old, stats = references(args)
    meta = json.loads((args.features / "manifest.json").read_text())
    if (
        meta["cache"] != CACHE_HASH
        or len(meta["files"]) != 20
        or meta["training"] != checksum(args.experiment / "training.json")
        or meta["previous"] != checksum(args.mass / "manifest.json")
        or not all(matches_text(Path(__file__).with_name(k), meta["source"][k]) for k in SOURCES)
    ):
        raise ValueError("Unverified coverage files")
    return data, sites, orders, saved, count, old, stats, meta


def pair_indices(sites):
    """Indices in row-major order, [recipient RNA, donor WSI] local to this validation fold."""
    s = np.asarray(sites)
    if s.ndim != 1 or len(s) == 0 or s.dtype.kind not in "iu":
        raise ValueError("Expected nonempty integer site vector")
    return torch.from_numpy(np.argwhere(s[:, None] == s[None, :]).copy()).long()


def checked_wide(args, key, saved, old, meta, size):
    rec = meta["files"][key]
    if rec["heldout_checks"] != size or rec["max_whole_error"] != 0:
        raise ValueError("Coverage reference does not have exact held-out parity")
    return get_wide(args, key, saved, old, meta)[1]["neutral"]


def validate_grid(grid, sites, primary):
    pairs = pair_indices(sites)
    z = grid["joint"]
    if (
        not torch.equal(grid["pairs"], pairs)
        or z.shape != (len(pairs), primary.shape[1] // 2)
        or len(primary) != len(sites)
        or not torch.isfinite(z).all()
    ):
        raise ValueError("Invalid within-site pairing grid")
    anchor = torch.cat(primary.chunk(4, dim=1)[::3], dim=1)
    torch.testing.assert_close(z[pairs[:, 0] == pairs[:, 1]], anchor, atol=0, rtol=0)


def prepare(args, data, sites, orders, saved, count, old, meta):
    models, assignments = {}, [[] for _ in count]
    for group in COHORTS:
        for fold, order in enumerate(orders[group]):
            va = order[1]
            local = sites[va.numpy()]
            pairs = pair_indices(local)
            for seed, (c, q) in read_pairs(args, group, fold, order, saved, data, count).items():
                tag = f"{group}_{fold}_{seed}"
                n = c["train_size"]
                if not torch.equal(va, q["indices"][n:]):
                    raise ValueError("Held-out order mismatch")
                wide = checked_wide(args, tag, saved, old, meta, len(va))
                model = BatchedMIIB(**q["model_kwargs"])
                model.load_state_dict(q["model_state"], strict=True)
                model.project = torch.nn.Identity()
                model = model.eval().requires_grad_(False).cuda()
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    tokens = [model.rna_input(x.cuda()) for x in c["rna"][n:].split(1)]
                grid = dict(pairs=pairs, joint=torch.full((len(pairs), wide.shape[1] // 2), torch.nan))
                models[tag] = dict(model=model, tokens=tokens, grid=grid, primary=wide[n:], sites=local)
                for j, ix in enumerate(va.tolist()):
                    rows = (pairs[:, 1] == j).nonzero().flatten()
                    assignments[ix].append((tag, rows))
    if len(models) != 20 or any(len(a) != len(SEEDS) * len(COHORTS) for a in assignments):
        raise ValueError("Incomplete assignment")
    return models, assignments


def cross_features(model, bags, tokens, recipients):
    """Keep the donor bag and its own count offset together. Recompute both multimodal outputs."""
    whole = bags.transpose(0, 1).flatten(0, 1).unsqueeze(0)
    path = whole + model.path_type
    shift = -math.log(len(bags))
    outputs = []
    for i in recipients:
        fusion = mass_pair(model.fusion, path, tokens[i], shift)[1]
        synergy = mass_pair(model.synergy, path, tokens[i], shift)[1]
        outputs.append(torch.cat((fusion, synergy), dim=1))
    return torch.cat(outputs)


@torch.no_grad()
def run(args):
    data, sites, orders, saved, count, old, stats, meta = inputs(args)
    if checksum(args.manifest) != data["source_hashes"]["manifest"]:
        raise ValueError("Patient manifest changed")
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    info = dict(
        start=now(),
        coverage=checksum(args.features / "manifest.json"),
        source={k: checksum(Path(__file__).with_name(k)) for k in SOURCES_PAIR},
        files={},
    )
    models, assignments = prepare(args, data, sites, orders, saved, count, old, meta)
    regions = read(args.experiment / "regions.pt")
    print("Models ready", now(), flush=True)
    seen, evaluated = set(), 0
    for ix, patches in patient_rows(args.manifest, data):
        if ix in seen:
            raise ValueError("Repeated donor")
        seen.add(ix)
        check_patient(patches, ix, stats, regions)
        bags = patches.cuda()
        for tag, rows in assignments[ix]:
            item = models[tag]
            grid = item["grid"]
            recipients = grid["pairs"][rows, 0].tolist()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = cross_features(item["model"], bags, item["tokens"], recipients).cpu()
            grid["joint"][rows] = z
            evaluated += len(rows)
        if len(seen) == 1 or len(seen) % 25 == 0:
            print(len(seen), "donors", evaluated, "pairs", now(), flush=True)
    if seen != set(range(len(count))):
        raise ValueError("Missing donor")
    for tag, item in models.items():
        grid = item["grid"]
        validate_grid(grid, item["sites"], item["primary"])
        dest = out / (tag + ".pt")
        with dest.open("xb") as f:
            torch.save(grid, f)
        info["files"][tag] = dict(
            pairs=len(grid["pairs"]),
            diagonal=len(item["sites"]),
            features=meta["files"][tag]["derived"],
            grid=checksum(dest),
        )
    info.update(end=now(), peak_MiB=torch.cuda.max_memory_allocated() / 2**20)
    with (out / "manifest.json").open("x", encoding="utf-8") as f:
        json.dump(info, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    add_inputs(p)
    p.add_argument("--manifest", type=Path, required=True)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    run(p.parse_args())
