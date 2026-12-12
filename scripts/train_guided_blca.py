"""Train only the two predeclared BLCA DSS-guided runs on the original local folds."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


HERE = Path(__file__).resolve().parents[1]
REFERENCE = HERE / "results/blca_multiseed_20261213/training.json"


def checksum(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for part in iter(lambda: f.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def matches_text(path, expected):
    """Allow only Git's LF/CRLF conversion for source and metadata in an exported checkout."""
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() == expected:
        return True
    lf = raw.replace(b"\r\n", b"\n")
    crlf = lf.replace(b"\n", b"\r\n")
    return raw in (lf, crlf) and expected in {hashlib.sha256(v).hexdigest() for v in (lf, crlf)}


def check_inputs(splits, expected):
    for name, digest in expected.items():
        if name.endswith(".csv"):
            ok = checksum(splits / name) == digest
        else:
            ok = matches_text(HERE / name, digest)
        if not ok:
            raise ValueError(f"Unexpected training code or split: {name}")


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def run(root, archive, splits):
    ref = json.loads(REFERENCE.read_text())
    train_folds(root, archive, splits, ref, guided=True)


def train_folds(root, archive, splits, ref, *, guided):
    """Run a predeclared pair of five-fold jobs, with a separate log per seed."""
    check_inputs(splits, ref["sha256"])
    if checksum(archive / "sampled_cohort.pt") != ref["cache_sha256"]:
        raise ValueError("Unexpected local patient archive")
    if ref["seeds"] != [13, 29] or ref["schedule_seed"] != 3:
        raise ValueError("Unexpected training protocol")
    root.mkdir(parents=True, exist_ok=False)
    report = dict(
        start=now(),
        seeds=ref["seeds"],
        schedule_seed=3,
        geometry_weight=1.0,
        supervised=guided,
        guidance_weight=0.1 if guided else 0.0,
        ssl_epochs=20,
        probe_epochs=15,
        input_sha256=ref["sha256"],
        cache_sha256=ref["cache_sha256"],
        reference_sha256=checksum(REFERENCE),
        folds_seconds={},
    )
    env = dict(
        os.environ,
        CUBLAS_WORKSPACE_CONFIG=":4096:8",
        PYTHONUTF8="1",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="2",
    )
    for seed in ref["seeds"]:
        check_inputs(splits, ref["sha256"])
        prefix = "guided" if guided else "geometry"
        cmd = [
            sys.executable,
            "-u",
            "-B",
            str(HERE / "scripts/local_dss_cache.py"),
            "--out",
            str(root / f"{prefix}20_s{seed}"),
            "--seed",
            str(seed),
            "--geometry-weight",
            "1",
            *(["--prognosis-guided"] if guided else []),
            "--archive",
            str(archive),
            "--splits",
            str(splits),
        ]
        elapsed = []
        print(now(), "training", seed, flush=True)
        with (root / f"{prefix}20_s{seed}.log").open("x", encoding="utf-8") as log:
            with subprocess.Popen(
                cmd,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
            ) as p:
                for line in p.stdout:
                    log.write(line)
                    log.flush()
                    if line.startswith("Completed fold"):
                        print(now(), seed, line.rstrip(), flush=True)
                        elapsed.append(float(line.split(",")[1].split()[0]))
                if p.wait() or len(elapsed) != 5:
                    raise RuntimeError(f"Training failed or incomplete for seed {seed}. Check its log.")
        report["folds_seconds"][seed] = elapsed
    check_inputs(splits, ref["sha256"])
    if checksum(archive / "sampled_cohort.pt") != ref["cache_sha256"]:
        raise ValueError("Patient archive changed")
    report["end"] = now()
    with (root / "training.json").open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--archive", type=Path, default=Path("../dss_crossfold_20261206"))
    parser.add_argument("--splits", type=Path, default=Path("E:/SlotSPE/dataset_csv/splits/5fold/blca"))
    args = parser.parse_args()
    run(args.out, args.archive, args.splits)
