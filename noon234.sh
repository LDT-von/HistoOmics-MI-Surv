#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
case "$*" in
    "") study=noon234 ;;
    --rotate) study=rotate234 ;;
    *) echo "Use no argument or --rotate" >&2; exit 2 ;;
esac
exec 9>>/data1/decur_runs/.blca234.lock
flock -n 9 || { echo "BLCA 234 already running" >&2; exit 1; }
[[ ! -e noon234 && ! -e rotate234 && ! -e gpu234.csv && ! -e "$study.log" ]] || { echo "Use a fresh archive" >&2; exit 1; }
export NOON_BASE_DIR="${NOON_BASE_DIR:-/data1/HistoOmics-offdiag234.3LUIVM1X/offdiag234}"
export PYTHONUNBUFFERED=1
PY=/data1/venv_cu128/bin/python

# One foreground supervisor owns the lock and propagates child errors and interrupts.
exec "$PY" -B -u - "$study" <<'PYTHON'
import csv
import datetime as dt
import math
import os
from pathlib import Path
import signal
import subprocess as sp
import sys
import threading
import time
import traceback

deadline = dt.datetime.fromisoformat("2026-12-15T11:45:00+08:00").timestamp()
report_end = deadline + 15 * 60
study = sys.argv[1]
log = open(study+".log", "xb", buffering=0)
reason = 0


def notify(sig, frame):
    global reason
    reason = 128 + sig


for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
    signal.signal(sig, notify)


def write(data):
    log.write(data)
    try:
        sys.stdout.buffer.write(data)
    except OSError:
        pass


def note(text):
    write(f"{time.time():.3f} {text}\n".encode())


def smi(query):
    return sp.check_output(["nvidia-smi", "-i", "0", "--query-" + query,
                            "--format=csv,noheader,nounits"], text=True, stderr=sp.STDOUT, timeout=3).strip()


def check_idle():
    uuid, name, util = [s.strip() for s in smi("gpu=uuid,name,utilization.gpu").split(",")]
    if not uuid.startswith("GPU-") or "5090" not in name or float(util) != 0 or smi("compute-apps=pid"):
        raise RuntimeError("GPU 0 must be an idle 5090 with no compute processes")
    os.environ["CUDA_VISIBLE_DEVICES"] = uuid


def number(value):
    try:
        n = float(value)
        return n if math.isfinite(n) else ""
    except ValueError:
        return ""


def sample(stop, table):
    # One bounded query per wall-clock second. No long-lived nvidia-smi process.
    tick = time.monotonic()
    while not stop.is_set():
        try:
            values = smi("gpu=utilization.gpu,memory.used,power.draw").split(",")
            if len(values) != 3:
                raise ValueError(values)
            table.writerow([f"{time.time():.6f}", *map(number, values)])
        except (sp.SubprocessError, OSError, ValueError) as err:
            note(f"GPU sample unavailable: {err}")
        tick = max(tick + 1, time.monotonic())
        stop.wait(max(0, tick - time.monotonic()))


def mirror(pipe):
    for data in pipe:
        write(data)


def stage(name, args, end):
    note(f"stage={name} start")
    status = 1
    stop = threading.Event()
    worker = stream = child = stats = None
    try:
        if name != "report":
            check_idle()
        if reason or time.time() >= end - 5:
            status = reason or 124
            return status
        if name == "run":
            stats = open("gpu234.csv", "x", newline="", buffering=1)
            table = csv.writer(stats)
            table.writerow(["time", "gpu_pct", "memory_mib", "power_w"])
            worker = threading.Thread(target=sample, args=(stop, table))
            worker.start()
        child = sp.Popen([sys.executable, "-B", *args], stdin=sp.DEVNULL, stdout=sp.PIPE,
                         stderr=sp.STDOUT, start_new_session=True, pass_fds=(9,))
        stream = threading.Thread(target=mirror, args=(child.stdout,))
        stream.start()
        while child.poll() is None:
            if reason or time.time() >= end - 5:
                status = reason or 124
                return status
            time.sleep(0.1)
        status = reason or (child.returncode if child.returncode >= 0 else 128 - child.returncode)
        return status
    finally:
        stop.set()
        if child is not None and child.poll() is None:
            try:
                os.killpg(child.pid, signal.SIGTERM)
                child.wait(timeout=3)
            except sp.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
            except ProcessLookupError:
                child.wait()
        for thread in (stream, worker):
            if thread is not None and thread.ident is not None:
                thread.join()
        if stats is not None:
            stats.close()
        note(f"stage={name} exit={status}")


def main():
    root = Path(os.environ["NOON_BASE_DIR"])
    files = [root / "summary.json"] + [root / f"fold{fold}" / name for fold in (2, 3, 4)
             for name in ("report.json", "encoder_best.pt", "encoder_last.pt", "four.npz")]
    for path in files:
        if not path.is_absolute() or not path.is_file() or not path.stat().st_size or not os.access(path, os.R_OK):
            raise RuntimeError(f"Invalid r100 input: {path}")
    cmd = ["-u", "-m", "scripts."+study]
    return (stage("preflight", cmd, deadline) or stage("run", cmd + ["--run"], deadline)
            or stage("report", ["-m", "scripts.noon234_report", study], report_end))


try:
    rc = main()
except Exception:
    write(traceback.format_exc().encode())
    rc = 1
rc = rc or reason
note(f"final exit={rc}")
sys.exit(rc)
PYTHON
