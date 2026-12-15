#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
[[ $# -eq 0 && $PWD =~ ^/data1/HistoOmics-s_product234\.[a-zA-Z0-9]+$ && ! -e .git ]] || {
    echo 'Use a fresh isolated archive under /data1/HistoOmics-s_product234.XXXXXXXX' >&2
    exit 2
}
umask 077
exec 9>>/data1/decur_runs/.blca234.lock
flock -n 9 || { echo "Other BLCA run holds GPU lock. Stop." >&2; exit 1; }
[[ ! -e s_product234 && ! -e s_product234.log ]] || exit 1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=2
export PYTHONUNBUFFERED=1
exec /data1/venv_cu128/bin/python -B -u - <<'PY'
import datetime
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

end = datetime.datetime.fromisoformat("2026-12-15T11:45:00+08:00").timestamp()
finish = end + 15*60
stopped = 0


def stop(sig, frame):
    global stopped
    stopped = 128 + sig


for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
    signal.signal(sig, stop)


def idle():
    def smi(field):
        return subprocess.check_output(["nvidia-smi", "-i", "0", "--query-"+field,
                                        "--format=csv,noheader,nounits"], text=True, timeout=3).strip()
    uid, name, use = [s.strip() for s in smi("gpu=uuid,name,utilization.gpu").split(",")]
    if not uid.startswith("GPU-") or "5090" not in name or float(use) != 0 or smi("compute-apps=pid"):
        raise RuntimeError("Require idle GPU 0 RTX 5090 with zero compute processes")
    os.environ["CUDA_VISIBLE_DEVICES"] = uid


def step(name, flags, deadline, log):
    if name != "report":
        idle()
    if stopped or time.time() >= deadline-8:
        return stopped or 124
    print("Starting", name, flush=True)
    print(name, time.time(), file=log, flush=True)
    child = subprocess.Popen([sys.executable, "-B", "-u", "-m", "scripts.s_product234", *flags],
                             stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                             start_new_session=True, pass_fds=(9,))
    try:
        while child.poll() is None:
            if stopped or time.time() >= deadline-8:
                return stopped or 124
            time.sleep(.1)
        return stopped or (child.returncode if child.returncode >= 0 else 128-child.returncode)
    finally:
        if child.poll() is None:
            try:
                os.killpg(child.pid, signal.SIGTERM)
                child.wait(timeout=2)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
            except ProcessLookupError:
                child.wait()


def completed(name, variable):
    specified = os.environ.get(variable)
    pattern = "HistoOmics-*/"+name+"/summary.json"
    roots = [Path(specified)] if specified else [p.parent for p in Path("/data1").glob(pattern)]
    if len(roots) != 1 or not roots[0].is_absolute() or roots[0].name != name:
        raise RuntimeError("Need one unambiguous archive: "+variable)
    root = roots[0].resolve(strict=True)
    if root.parent.parent != Path("/data1") or root.name != name:
        raise RuntimeError("Expected isolated /data1 archive for "+name)
    marker = root.parent/(name+".log")
    if not marker.read_text().strip().endswith("final exit=0"):
        raise RuntimeError("Missing successful exit for "+name)
    if name == "risk234" and not (root/"brief.json").is_file():
        raise RuntimeError("Eighth round has not finished")
    if name == "rotate234" and not (root/"performance.json").is_file():
        raise RuntimeError("Seventh round has not finished")
    if not (root/"summary.json").is_file():
        raise RuntimeError("Missing "+name+" summary")
    return root


def estimate(fixed):
    data = json.loads((fixed/"summary.json").read_text())
    rows = data["folds"]
    if [r["fold"] for r in rows] != [2,3,4]:
        raise RuntimeError("Need fixed-16 folds 2, 3, 4 in order")
    total = 0.
    for row in rows:
        seconds = float(row["seconds"])
        ep = int(row["ssl"]["epochs"])
        if not math.isfinite(seconds) or seconds <= 0 or not 20 <= ep <= 100:
            raise RuntimeError("Invalid archived training times")
        total += seconds*100/ep
    return 90 + 1.3*total


def main(log):
    if time.time() >= end-8:
        return 124
    if list(Path("/data1").glob("HistoOmics-s_product234.*/s_product234/summary.json")):
        raise RuntimeError("Completed s_product234 archive exists. Do not duplicate it.")
    fixed = completed("noon234","NOON_FIXED_DIR")
    completed("rotate234","ROTATE_DONE_DIR")
    completed("risk234","RISK_DONE_DIR")
    os.environ["NOON_FIXED_DIR"] = str(fixed)
    needed = estimate(fixed)
    print("Conservative seconds required:",round(needed,1), "seconds available:",round(end-time.time(),1))
    if time.time()+needed >= end-8:
        print("Insufficient time. No patient job launched.")
        return 124
    check = step("preflight", [], end, log)
    if check or time.time()+needed >= end-8:
        return check or 124
    return step("fit", ["--run"], end, log) or step("report", ["--report"], finish, log)


with open("s_product234.log", "x", encoding="utf8") as log:
    rc = 1
    try:
        rc = main(log) or stopped
    finally:
        print("final exit="+str(rc), file=log)
        print("final exit="+str(rc), "archive="+str(Path.cwd()))
sys.exit(rc)
PY
