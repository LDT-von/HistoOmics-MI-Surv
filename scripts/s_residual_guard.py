"""Foreground 5090 supervisor. Single-use, fail closed, no shell execution of user paths."""
import datetime as dt
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess as sp
import sys
import time

HARD = dt.datetime.fromisoformat("2026-12-16T08:00:00+08:00").timestamp()
LIMIT = 3600
BUFFER = 12
LOCK = "/data1/decur_runs/.blca234.lock"
ARCHIVE = "/data1/HistoOmics-rotate234.ir9HRyIJ"
ROOT = "s_residual234"
PYTHON = "/data1/venv_cu128/bin/python"
MODULE = "scripts.s_residual234"


def check_location():
    if (not re.fullmatch(r"/data1/HistoOmics-s_residual234\.[a-zA-Z0-9]{8}",str(Path.cwd().resolve()))
            or Path(".git").exists() or not os.path.samefile(9,LOCK)
            or not os.path.samefile(sys.executable,PYTHON)):
        raise RuntimeError("Use the locked isolated archive via s_residual234.sh")


def check_child():
    check_location()
    deadline = float(os.environ["S_RESIDUAL_UNTIL"])
    if (not os.environ.get("CUDA_VISIBLE_DEVICES","").startswith("GPU-")
            or int(os.environ["S_RESIDUAL_PARENT"])!=os.getppid()
            or not time.monotonic()<deadline<=time.monotonic()+LIMIT or time.time()>=HARD-BUFFER):
        raise RuntimeError("Require supervisor with active deadline and GPU UUID")


def idle():
    def query(fields):
        return sp.check_output(["nvidia-smi","-i","0","--query-"+fields,
                                "--format=csv,noheader,nounits"],text=True,timeout=3).strip()
    uid,name,usage = (s.strip() for s in query("gpu=uuid,name,utilization.gpu").split(","))
    if (not uid.startswith("GPU-") or "5090" not in name or float(usage)!=0.
            or query("compute-apps=pid")):
        raise RuntimeError("GPU 0 must be an idle 5090 with no compute processes")
    return uid


def estimate(root):
    if not (root/"rotate234.log").read_text().strip().endswith("final exit=0"):
        raise ValueError("Require successful rotate234 archive")
    rows = json.loads((root/"rotate234"/"summary.json").read_text())["folds"]
    if [row["fold"] for row in rows]!=[2,3,4]:
        raise ValueError("Incomplete rotation control")
    total = 0.
    for row in rows:
        seconds = float(row["seconds"])
        epochs = row["ssl"]["epochs"]
        if not math.isfinite(seconds) or seconds<=0 or not 20<=epochs<=100:
            raise ValueError("Missing valid historical runtime")
        total += seconds*100/epochs
    return 2*total+120


def single_use(base):
    for root in base.glob("HistoOmics-s_residual234.*"):
        if (root/".started").exists() or (root/ROOT).exists():
            raise RuntimeError("Existing run or partial run found. No duplicate job.")


class Supervisor:
    def __init__(self):
        self.until = time.monotonic()+LIMIT
        self.uid = None
        self.stopped = 0

    def stop(self,sig,frame):
        self.stopped = 128+sig

    def remaining(self):
        return min(HARD-time.time(),self.until-time.monotonic())-BUFFER

    def step(self,name,flags,log,minimum=0.):
        if self.stopped or self.remaining()<=minimum:
            return self.stopped or 124
        if name!="report":
            uid = idle()
            if self.uid and uid!=self.uid:
                raise RuntimeError("GPU 0 device changed")
            self.uid = uid
        if self.stopped or self.remaining()<=minimum:
            return self.stopped or 124
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=self.uid,S_RESIDUAL_UNTIL=str(self.until),
                   S_RESIDUAL_PARENT=str(os.getpid()))
        if name=="fit":
            single_use(Path("/data1"))
            with Path(".started").open("x",encoding="ascii") as f:
                print(time.time(),file=f)
        print("stage",name,"remaining_seconds",int(self.remaining()),flush=True)
        print("stage",name,time.time(),file=log,flush=True)
        child = sp.Popen([PYTHON,"-B","-u","-m",MODULE,*flags],stdin=sp.DEVNULL,
                         stdout=log,stderr=sp.STDOUT,env=env,start_new_session=True,pass_fds=(9,))
        try:
            while child.poll() is None:
                if self.stopped or self.remaining()<=0:
                    return self.stopped or 124
                time.sleep(.1)
            return self.stopped or (child.returncode if child.returncode>=0 else 128-child.returncode)
        finally:
            if child.poll() is None:
                try:
                    os.killpg(child.pid,signal.SIGTERM)
                    child.wait(timeout=2)
                except sp.TimeoutExpired:
                    os.killpg(child.pid,signal.SIGKILL)
                    child.wait()
                except ProcessLookupError:
                    child.wait()

    def run(self,log):
        if self.remaining()<=0:
            return 124
        single_use(Path("/data1"))
        needed = estimate(Path(ARCHIVE))
        print("budget_seconds",int(self.remaining()),"estimated_with_margin",math.ceil(needed))
        status = self.step("preflight",[],log,needed)
        if status:
            return status
        return self.step("fit",["--run"],log,needed) or self.step("report",["--report"],log)


def main():
    s = Supervisor()
    check_location()
    if len(sys.argv)!=1 or Path(ROOT).exists():
        raise RuntimeError("Unexpected argument or archive reuse")
    for sig in (signal.SIGHUP,signal.SIGINT,signal.SIGTERM):
        signal.signal(sig,s.stop)
    rc = 1
    with open(ROOT+".log","x",encoding="utf8") as log:
        try:
            rc = s.run(log) or s.stopped
        finally:
            print("final exit="+str(rc),file=log,flush=True)
            print("final exit="+str(rc),"archive="+str(Path.cwd()),flush=True)
    return rc


if __name__=="__main__":
    sys.exit(main())
