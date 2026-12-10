"""Run and checkpoint the linked fv2 farm-price jobs through the local morning."""

from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = Path("scripts/rerun_20261125")
RUN = ROOT / "model_results/fv2_morning_20261210"
CUTOFF = datetime.fromisoformat("2026-12-10T09:00:00+09:00")
JOBS = "jobs.json"
STATUS = "status.json"
LOG_DIRECTORY = "logs"


def timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def save(path, value):
    scratch = path.with_suffix(path.suffix + ".part")
    scratch.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    scratch.replace(path)


def stage(job):
    if "checkpoint" not in job:
        return
    source = ROOT / job["checkpoint"]
    output = ROOT / job["destination"]
    if output.is_dir():
        return
    staging = output.with_name(output.name + ".copying")
    shutil.copytree(source, staging, dirs_exist_ok=True)
    staging.replace(output)


def command(job):
    entry = Path(job["script"])
    if entry.parent != SCRIPTS or entry.suffix != ".py":
        raise ValueError(f"Expected an experiment script in {SCRIPTS}: {entry}")
    return [sys.executable, "-u", "-B", str(entry), *job["args"]]


def close_job(process, timeout):
    if process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def main():
    RUN.mkdir(exist_ok=True)
    (RUN / LOG_DIRECTORY).mkdir(exist_ok=True)
    with (RUN / ".supervisor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        monitor()


def monitor():
    status_path = RUN / STATUS
    previous = json.loads(status_path.read_text(encoding="utf-8")) if status_path.is_file() else {}
    prefix = previous.get("started_utc", timestamp())
    states = previous.get("jobs", {})
    for state in states.values():
        if state.get("status") == "running":
            # Do not launch a duplicate if the supervisor is restarted while its worker survived.
            try:
                os.kill(state["pid"], 0)
            except ProcessLookupError:
                state.update(status="interrupted", ended_utc=timestamp())
            else:
                raise RuntimeError(f"Worker PID {state['pid']} is already running")
    children = {}
    try:
        while datetime.now(timezone.utc) < CUTOFF:
            jobs = json.loads((RUN / JOBS).read_text(encoding="utf-8"))["jobs"]
            for name, worker in list(children.items()):
                result = worker.poll()
                if result is not None:
                    states[name].update(
                        status="complete" if result == 0 else "failed",
                        returncode=result,
                        ended_utc=timestamp(),
                    )
                    del children[name]
            for job in jobs:
                name = job["name"]
                state = states.setdefault(name, {"status": "queued", "attempts": 0})
                if not name.replace("_", "").isalnum():
                    raise ValueError(f"Invalid job name: {name}")
                if name in children or state["status"] in ("complete", "skipped_deadline"):
                    continue
                if state["attempts"] >= job.get("attempts", 2):
                    continue
                if any(states.get(prerequisite, {}).get("status") != "complete"
                       for prerequisite in job.get("depends_on", [])):
                    continue
                if sum(int(c["threads"]) for c in states.values() if c["status"] == "running") + job["threads"] > 8:
                    continue
                if datetime.now(timezone.utc) >= datetime.fromisoformat(job["latest_start"]):
                    state.update(status="skipped_deadline", ended_utc=timestamp())
                    continue
                args = command(job)
                logfile = RUN / LOG_DIRECTORY / f"{name}.log"
                env = os.environ.copy()
                for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
                    env[var] = str(job["threads"])
                env["PYTHONWARNINGS"] = "ignore::UserWarning:sklearn.utils.parallel"
                with logfile.open("ab") as stream:
                    stream.write(f"\n[{timestamp()}] Launch {name}\n".encode())
                    stream.flush()
                    try:
                        stage(job)
                        worker = subprocess.Popen(
                            args, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT,
                            start_new_session=True,
                        )
                        state.update(status="running", pid=worker.pid, threads=job["threads"], started_utc=timestamp())
                        children[name] = worker
                    except (OSError, ValueError) as error:
                        stream.write(f"{type(error).__name__}: {error}\n".encode())
                        state.update(status="failed", ended_utc=timestamp(), error=str(error))
                    finally:
                        state["attempts"] += 1
            save(status_path, dict(
                supervisor_pid=os.getpid(), started_utc=prefix, updated_utc=timestamp(),
                stop_at=CUTOFF.isoformat(), state="running", jobs=states,
            ))
            if (RUN / "queue_closed").is_file() and not children and all(
                states[job["name"]]["status"] in ("complete", "failed", "skipped_deadline")
                for job in jobs
            ):
                break
            time.sleep(min(8, max(0, (CUTOFF - datetime.now(timezone.utc)).total_seconds())))
    finally:
        for name, child in children.items():
            code = child.poll()
            if code is None:
                close_job(child, timeout=8)
                reason = "stopped_at_deadline" if datetime.now(timezone.utc) >= CUTOFF else "interrupted"
                states[name].update(status=reason, returncode=child.returncode, ended_utc=timestamp())
            else:
                states[name].update(status="complete" if code == 0 else "failed", returncode=code, ended_utc=timestamp())
        save(status_path, dict(
            supervisor_pid=os.getpid(), started_utc=prefix, updated_utc=timestamp(),
            stop_at=CUTOFF.isoformat(), state="ended", jobs=states,
        ))


if __name__ == "__main__":
    main()
