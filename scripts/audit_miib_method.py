"""Read-only aggregate checks and CPU counterexamples. No cohort or training input."""

import json
import math
from pathlib import Path
import statistics
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from comparison_miib import centered_unit_gram, cls_geometry_loss

REPO = Path(__file__).resolve().parents[1]


def read(name):
    return json.loads((REPO / "results" / name).read_text(encoding="utf8"))


def aggregate():
    data = read("blca_multiseed_20261213/multiseed.json")
    rows = data["folds"]
    if len(rows) != 5 or data["replication_seeds"] != [13, 29]:
        raise ValueError("Unexpected replication cohort")
    out = {}
    for key in ("old_four", "initial_four", "new_four", "direct", "rna", "wsi", "late_equal", "new_joint"):
        out[key] = [statistics.mean(r["scores"][s][key]["c"] for s in ("13", "29")) for r in rows]
    results = dict(mean_C={k: statistics.mean(v) for k, v in out.items()})
    paired = data["summaries"]["replication_mean"]["paired"]
    for a, b in (
        ("new_four", "old_four"),
        ("new_four", "initial_four"),
        ("new_joint", "late_equal"),
        ("new_joint", "direct"),
    ):
        diff = [i - j for i, j in zip(out[a], out[b])]
        item = paired[f"{a}_minus_{b}"]
        if not math.isclose(statistics.mean(diff), item["delta"], abs_tol=1e-12):
            raise ValueError(f"Reported delta differs for {a} and {b}")
        results[f"{a}_minus_{b}"] = dict(
            delta=statistics.mean(diff), folds=diff, reported_interval=[item["lower"], item["upper"]]
        )
    cross = read("blca_interaction_20261213/summary.json")
    for split in ("original", "disjoint"):
        results[split + "_full_minus_additive"] = statistics.mean(
            r["scores"][s]["full"]["c"] - r["scores"][s]["additive"]["c"]
            for r in cross[split]["folds"]
            for s in ("13", "29")
        )
    old = read("fivefold_100_20261212/fivefold_last_and_best.json")
    for enc in ("uni", "uni2-h"):
        vals = [
            f["last_C"]
            for key, group in old["groups"].items()
            if key.split(":")[0] == enc
            for f in group["folds"].values()
        ]
        if len(vals) != 50:
            raise ValueError("Incomplete historical cohort")
        results[enc] = dict(old_mean=statistics.mean(vals), below_half=sum(v < 0.5 for v in vals))
    return results


def counterexamples():
    generator = torch.Generator().manual_seed(17)
    n = 8
    x = torch.arange(n, dtype=torch.float32) - 3.5

    def embed(z):
        return torch.stack((z, torch.zeros_like(z), torch.zeros_like(z), torch.zeros_like(z)), dim=1)

    wsi = embed(x)
    rna = embed(x)
    patches = [row[None, None, :].repeat(1, 3, 1) for row in wsi]
    view = torch.cat((wsi, wsi, rna, embed(x.square())), dim=1)
    loss = cls_geometry_loss([view, view], patches, rna).item()
    if abs(loss) >= 1e-6:
        raise RuntimeError("Unexpected geometry value for the duplicate-input example")
    result = dict(duplicate_modalities_quadratic_branch_geometry_loss=loss)
    for width in (8, 1024, 4168):
        values, nulls = [], []
        for _ in range(200):
            k = centered_unit_gram(torch.randn(n, width, generator=generator))
            q = centered_unit_gram(torch.randn(n, width, generator=generator))
            values.append(float((k * q).sum()))
            # Expected cosine of the two fixed centered, unit-norm Grams
            # under uniformly permuting the row identities of one source.
            nulls.append(float(k.trace() * q.trace() / (n - 1)))
        result[f"independent_gaussian_n8_p{width}"] = dict(
            mean=statistics.mean(values), mean_permutation_expectation=statistics.mean(nulls)
        )
    return result


if __name__ == "__main__":
    import argparse

    argparse.ArgumentParser(description=__doc__).parse_args()
    torch.set_num_threads(1)
    print(json.dumps(dict(aggregate=aggregate(), synthetic=counterexamples()), indent=2, allow_nan=False))
