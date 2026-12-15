"""Foreground supervisor for one time-bounded frozen r100 contrast."""
import datetime as dt
import os
from pathlib import Path
import re
import signal
import subprocess as sp
import sys
import time

HARD = dt.datetime.fromisoformat("2026-12-16T08:00:00+08:00").timestamp()
LIMIT = 1800
BUFFER = 12
LOCK = "/data1/decur_runs/.blca234.lock"
BASE = "/data1/HistoOmics-offdiag234.3LUIVM1X/offdiag234"
PYTHON = "/data1/venv_cu128/bin/python"
ROOT = "risk_paired234"


def check_location():
    if (not re.fullmatch(r"/data1/HistoOmics-risk_paired234\.[a-zA-Z0-9]{8}", str(Path.cwd().resolve()))
            or Path(".git").exists() or not os.path.samefile(9, LOCK)
            or not os.path.samefile(sys.executable, PYTHON) or os.environ.get("NOON_BASE_DIR") != BASE):
        raise RuntimeError("Expected a locked, isolated archive with the original r100 control")


def check_child():
    check_location()
    start = int(os.environ["RISK_PAIRED_START"])
    until = float(os.environ["RISK_PAIRED_UNTIL"])
    if (int(os.environ["RISK_PAIRED_PARENT"]) != os.getppid()
            or not os.environ.get("CUDA_VISIBLE_DEVICES", "").startswith("GPU-")
            or not Path(".started").is_file() or not time.monotonic() < until <= time.monotonic()+LIMIT
            or not start <= time.time() < min(start+LIMIT, HARD)-BUFFER):
        raise RuntimeError("Require a live supervisor with active deadline and GPU UUID")


def idle():
    def smi(fields):
        return sp.check_output(["nvidia-smi", "-i", "0", "--query-"+fields,
                                "--format=csv,noheader,nounits"], text=True, timeout=3).strip()
    uid, name, load = (s.strip() for s in smi("gpu=uuid,name,utilization.gpu").split(","))
    if (not uid.startswith("GPU-") or "RTX 5090" not in name or float(load) != 0.
            or smi("compute-apps=pid")):
        raise RuntimeError("GPU 0 must be an idle RTX 5090 with zero compute processes")
    return uid


def single_use(base):
    for tag in (ROOT, "risk234"):
        for folder in base.glob("HistoOmics-"+tag+".*"):
            if any((folder / f).exists() for f in (".started", tag, tag+".log")):
                raise RuntimeError("Existing attempt found. Do not duplicate or restart.")


class Supervisor:
    def __init__(self):
        self.start = int(os.environ["RISK_PAIRED_START"])
        elapsed = time.time()-self.start
        if not 0 <= elapsed < LIMIT:
            raise RuntimeError("Invalid start time")
        self.until = time.monotonic()+LIMIT-elapsed
        self.uid = None
        self.stopped = 0

    def stop(self, sig, frame):
        self.stopped = 128+sig

    def remaining(self):
        return min(min(self.start+LIMIT, HARD)-time.time(), self.until-time.monotonic())-BUFFER

    def step(self, stage, flags, log):
        if self.stopped or self.remaining() <= 0:
            return self.stopped or 124
        if stage != "report":
            uid = idle()
            if self.uid and uid != self.uid:
                raise RuntimeError("GPU 0 changed after preflight")
            self.uid = uid
        remaining = self.remaining()
        if self.stopped or remaining <= 0:
            return self.stopped or 124
        print("stage", stage, "remaining_seconds", int(remaining), flush=True)
        print("stage", stage, time.time(), file=log, flush=True)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=self.uid, RISK_PAIRED_UNTIL=str(self.until),
                   RISK_PAIRED_PARENT=str(os.getpid()))
        child = sp.Popen([PYTHON, "-B", "-u", "-m", "scripts.risk_paired234", *flags],
                         start_new_session=True, pass_fds=(9,), stdin=sp.DEVNULL, stdout=log,
                         stderr=sp.STDOUT, env=env)
        try:
            while child.poll() is None:
                if self.stopped or self.remaining() <= 0:
                    return self.stopped or 124
                time.sleep(.1)
            return self.stopped or (child.returncode if child.returncode >= 0 else 128-child.returncode)
        finally:
            if child.poll() is None:
                try:
                    os.killpg(child.pid, signal.SIGTERM)
                    child.wait(timeout=2)
                except sp.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
                except ProcessLookupError:
                    child.wait()

    def run(self, log):
        for stage, flags in (("preflight", []), ("fit", ["--run"]), ("report", ["--report"])):
            status = self.step(stage, flags, log)
            if status:
                return status
            print("completed", stage, time.time(), file=log, flush=True)
        return 0


def main():
    s = Supervisor()
    check_location()
    if len(sys.argv) != 1 or s.start+LIMIT > HARD or s.remaining() <= 0:
        raise RuntimeError("Unexpected arguments or insufficient time for the authorized window")
    single_use(Path("/data1"))
    s.uid = idle()
    for sig in (signal.SIGHUP, signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, s.stop)
    with Path(".started").open("x", encoding="ascii") as f:
        print(s.start, file=f)
    status = 1
    with Path(ROOT+".log").open("x", encoding="utf8") as log:
        try:
            status = s.run(log) or s.stopped
        finally:
            print("final exit="+str(status), file=log, flush=True)
            print("final exit="+str(status), "archive="+str(Path.cwd()), flush=True)
    return status


if __name__ == "__main__":
    sys.exit(main())
