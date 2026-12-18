#!/usr/bin/env python3
"""OpenNVR GPU job runner: run jobs pushed to this branch, push results back.

The GPU box cannot be reached from where the work is planned, but it can
reach GitHub. So the work travels through this branch:

* a job is a shell script, ``jobs/<NNN>-<name>.sh``, pushed here;
* this runner checks the branch every ``POLL_S`` seconds, runs each job
  that has no result yet, in name order, one at a time;
* everything a job writes to ``$OUT`` (``results/<job>/``) is pushed
  back, with ``log.txt`` (stdout and stderr) and ``status.json`` (exit
  code, times, the GPU); the log is also pushed every ``PROGRESS_S``
  seconds while the job runs, so a long run can be followed.

Only files under ``jobs/`` on this branch are ever run, never anything
else. Files bigger than ``MAX_FILE_MB`` are not pushed (GitHub refuses
files over 100 MB); the status lists them. Data and caches belong in
``$WORK`` (outside the repository), not ``$OUT``.

Stop it with Ctrl+C, or ``touch STOP`` in the clone.
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

POLL_S = int(os.environ.get("RUNNER_POLL_S", "30"))
PROGRESS_S = int(os.environ.get("RUNNER_PROGRESS_S", "120"))
MAX_FILE_MB = 90
REPO = Path(__file__).resolve().parent
WORK = Path(os.environ.get("RUNNER_WORK", Path.home() / "opennvr-work"))
BRANCH = os.environ.get("RUNNER_BRANCH", "gpu-jobs")


def now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def git(*args: str, check: bool = True) -> str:
    out = subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True)
    if check and out.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)}: {out.stderr.strip()[:500]}")
    return out.stdout.strip()


def say(*parts: object) -> None:
    print(f"[{now()}]", *parts, flush=True)


def gpu_info() -> str:
    try:
        return subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
             "--format=csv,noheader"], capture_output=True, text=True, timeout=20,
        ).stdout.strip() or "no nvidia-smi output"
    except (OSError, subprocess.TimeoutExpired):
        return "nvidia-smi not available"


def sync() -> None:
    """Take the newest jobs; keep our own unpushed results on top."""
    git("fetch", "-q", "origin", BRANCH)
    # --autostash: a running job keeps writing its log after the commit.
    git("rebase", "-q", "--autostash", f"origin/{BRANCH}")


def push(message: str, *paths: str) -> None:
    git("add", "-A", "--", *paths)
    if not git("status", "--porcelain", "--", *paths):
        return
    git("commit", "-q", "-m", message)
    for attempt in range(5):
        try:
            sync()
            git("push", "-q", "origin", f"HEAD:{BRANCH}")
            return
        except RuntimeError as exc:
            say(f"push failed ({exc}); retrying")
            time.sleep(5 * (attempt + 1))
    say("push gave up; the result stays committed here and goes out with the next push")


def pending() -> list[Path]:
    return [j for j in sorted((REPO / "jobs").glob("*.sh"))
            if not (REPO / "results" / j.stem / "status.json").exists()]


def drop_big_files(out: Path) -> list[str]:
    """Move files GitHub would refuse out of the repository, into $WORK."""
    dropped = []
    keep = WORK / "big-results" / out.name
    for f in out.rglob("*"):
        if f.is_file() and f.stat().st_size > MAX_FILE_MB * 1024 * 1024:
            size = f.stat().st_size
            keep.mkdir(parents=True, exist_ok=True)
            shutil.move(str(f), keep / f.name)
            dropped.append(f"{f.relative_to(out)} ({size // (1024 * 1024)} MB) "
                           f"kept on the box in {keep}")
    return dropped


def run(job: Path) -> None:
    out = REPO / "results" / job.stem
    out.mkdir(parents=True, exist_ok=True)
    # The log lives outside the checkout: a rebase rewrites tracked files, and
    # a job writing into results/ would keep writing to the replaced copy.
    log_path = WORK / "logs" / f"{job.stem}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    rel = f"results/{job.stem}"
    started = time.time()
    status = {"job": job.name, "started": now(), "gpu": gpu_info(), "state": "running"}
    (out / "running.json").write_text(json.dumps(status, indent=1))
    push(f"{job.stem}: started", rel)
    say(f"running {job.name}")
    env = {**os.environ, "OUT": str(out), "WORK": str(WORK), "JOB": job.stem,
           "PYTHONUNBUFFERED": "1"}
    WORK.mkdir(parents=True, exist_ok=True)
    with log_path.open("w") as log:
        proc = subprocess.Popen(["bash", str(job)], cwd=WORK, env=env, stdout=log,
                                stderr=subprocess.STDOUT, start_new_session=True)
        last = time.time()
        while proc.poll() is None:
            time.sleep(5)
            if (REPO / "STOP").exists():
                os.killpg(proc.pid, signal.SIGTERM)
            if time.time() - last >= PROGRESS_S:
                log.flush()     # the log only: other files may be half-written
                shutil.copy(log_path, out / "log.txt")
                push(f"{job.stem}: progress", f"{rel}/log.txt")
                last = time.time()
    shutil.copy(log_path, out / "log.txt")
    (out / "running.json").unlink(missing_ok=True)
    status.update(state="done" if proc.returncode == 0 else "failed",
                  exit_code=proc.returncode, finished=now(),
                  seconds=round(time.time() - started, 1),
                  not_pushed=drop_big_files(out))
    (out / "status.json").write_text(json.dumps(status, indent=1))
    push(f"{job.stem}: {status['state']} ({status['seconds']} s)", rel)
    say(f"{job.name}: {status['state']} in {status['seconds']} s")


def main() -> int:
    say(f"runner on {BRANCH} in {REPO}; work dir {WORK}; GPU: {gpu_info()}")
    hb = REPO / "results" / "_runner.json"
    hb.parent.mkdir(exist_ok=True)
    hb.write_text(json.dumps({"started": now(), "gpu": gpu_info(), "host": os.uname().nodename,
                              "python": sys.version.split()[0]}, indent=1))
    push("runner: started", "results/_runner.json")
    me = Path(__file__).resolve()
    mine = me.read_bytes()
    while not (REPO / "STOP").exists():
        try:
            sync()
            if me.read_bytes() != mine:     # a newer runner was pushed: run it
                say("runner.py changed; restarting")
                os.execv(sys.executable, [sys.executable, str(me)])
            for job in pending():
                if (REPO / "STOP").exists():
                    break
                run(job)
        except RuntimeError as exc:
            say(f"sync failed ({exc}); next try in {POLL_S} s")
        time.sleep(POLL_S)
    say("STOP found; runner stopped")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        say("stopped")
