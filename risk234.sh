#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
[[ $# -eq 0 && $PWD =~ ^/data1/HistoOmics-risk234\.[a-zA-Z0-9]+$ && ! -e .git ]] || {
    echo 'Use a fresh isolated archive under /data1/HistoOmics-risk234.XXXXXXXX' >&2
    exit 2
}
umask 077
exec 9>>/data1/decur_runs/.blca234.lock
flock -n 9 || { echo "Other BLCA run holds GPU lock. Stop." >&2; exit 1; }
[[ ! -e risk234 && ! -e risk234.log ]] || exit 1
export NOON_BASE_DIR=/data1/HistoOmics-offdiag234.3LUIVM1X/offdiag234
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=2
export PYTHONUNBUFFERED=1
exec /data1/venv_cu128/bin/python -B -u - <<'PY'
import datetime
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
    child = subprocess.Popen([sys.executable, "-B", "-u", "-m", "scripts.risk234", *flags],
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


def main(log):
    if time.time() >= end-8:
        return 124
    if list(Path("/data1").glob("HistoOmics-risk234.*/risk234/summary.json")):
        raise RuntimeError("Completed risk234 archive exists. Do not duplicate it.")
    return (step("preflight", [], end, log) or step("fit", ["--run"], end, log)
            or step("report", ["--report"], finish, log))


with open("risk234.log", "x", encoding="utf8") as log:
    rc = 1
    try:
        rc = main(log) or stopped
    finally:
        print("final exit="+str(rc), file=log)
        print("final exit="+str(rc), "archive="+str(Path.cwd()))
sys.exit(rc)
PY
