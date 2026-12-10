"""Restart a lost overnight WSL supervisor when its workers have also exited."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time


ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "model_results/fv2_morning_20261210"
SUPERVISOR = "scripts/rerun_20261125/run_fv2_morning.py"
LINUX_ROOT = "/home/danu/codex_projects/agri_price_spike_pcs"
LINUX_PYTHON = "./.venv-rerun-linux-20261125/bin/python"
CUTOFF = datetime.fromisoformat("2026-12-10T09:00:00+09:00")
LAST_RESTART = datetime.fromisoformat("2026-12-10T08:54:00+09:00")
POLL_SECONDS = 30
STALE_SECONDS = 120


def read_json(name):
    return json.loads((RUN / name).read_text(encoding="utf-8-sig"))


def fresh_supervisor(status, now):
    return (
        status.get("state") == "running"
        and (now - datetime.fromisoformat(status["updated_utc"])).total_seconds()
        < STALE_SECONDS
    )


def experiment_process_alive():
    probe = subprocess.run(
        ["wsl.exe", "--distribution", "Ubuntu", "--exec", "/usr/bin/ps", "-eo", "args="],
        check=True, capture_output=True, text=True, encoding="utf-8",
        errors="replace", timeout=20, cwd=tempfile.gettempdir(),
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    commands = [SUPERVISOR] + [job["script"] for job in read_json("jobs.json")["jobs"]]
    return any(command in probe.stdout for command in commands)


def launch_supervisor():
    log_path = RUN / "logs/watchdog_restarts.log"
    with log_path.open("ab") as stream:
        stream.write(f"\n[{datetime.now(timezone.utc).isoformat()}] Recovering WSL runner\n".encode())
        stream.flush()
        return subprocess.Popen(
            ["wsl.exe", "--distribution", "Ubuntu", "--cd", LINUX_ROOT,
             "--exec", LINUX_PYTHON, "-B", "-u", SUPERVISOR],
            stdout=stream, stderr=subprocess.STDOUT, cwd=tempfile.gettempdir(),
            creationflags=subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP,
        )


def write_heartbeat(state, attempts, detail=""):
    path = RUN / "watchdog.json"
    draft = path.with_suffix(".json.part")
    result = dict(
        state=state, recovery_attempts=attempts, pid=os.getpid(),
        checked_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"), detail=detail,
    )
    draft.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    draft.replace(path)


def main():
    recovered = None
    attempts = 0
    next_attempt = 0.0
    while (now := datetime.now(timezone.utc)) < CUTOFF:
        try:
            try:
                status = read_json("status.json")
            except OSError:
                status = {}
            if fresh_supervisor(status, now):
                state, detail = "watching", "WSL supervisor heartbeat is current"
            elif now >= LAST_RESTART:
                state, detail = "cutoff_approaching", "Existing job state will be recorded"
            elif recovered is not None and recovered.poll() is None:
                state, detail = "waiting", "Recovery process is alive"
            elif time.monotonic() < next_attempt:
                state, detail = "waiting", "Cooling off after a recovery attempt"
            elif experiment_process_alive():
                state, detail = "waiting", "An experiment process is still alive"
            else:
                next_attempt = time.monotonic() + 180
                attempts += 1
                recovered = launch_supervisor()
                state, detail = "recovering", "Started a WSL supervisor from the saved queue"
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            state, detail = "probe_error", str(error)
        try:
            write_heartbeat(state, attempts, detail)
        except OSError as error:
            print(f"Watchdog heartbeat could not be saved: {error}", flush=True)
        time.sleep(min(POLL_SECONDS, max(0, (CUTOFF - datetime.now(timezone.utc)).total_seconds())))
    write_heartbeat("ended", attempts, "09:00 KST cutoff reached")


if __name__ == "__main__":
    main()
