"""Resume the extended sweep in the Windows environment that wrote its checkpoint."""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "model_results/fv2_morning_20261210"
STARTED = datetime.now().astimezone().isoformat(timespec="seconds")
CUTOFF = datetime.fromisoformat("2026-12-10T09:00:00+09:00")


def write_status(path, state, code=None):
    payload = dict(
        state=state, pid=os.getpid(), started=STARTED,
        updated=datetime.now().astimezone().isoformat(timespec="seconds"), exit_code=code,
    )
    temp = path.with_suffix(".json.part")
    temp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--expand", action="store_true")
    expand = parser.parse_args().expand
    name = "expanded_windows" if expand else "extended_windows"
    status = RUN / f"{name}.json"
    destination = RUN / ("expanded" if expand else "extended")
    checkpoint = RUN / "extended" if expand else ROOT / "model_results/fv2_midnight_extended_search"
    write_status(status, "running")
    code = 1
    try:
        if not destination.is_dir():
            staging = destination.with_suffix(".copying")
            staging.mkdir(exist_ok=True)
            for filename in ("historical_screen.csv", "validation_2025.csv"):
                source = checkpoint / filename
                if source.is_file():
                    shutil.copy2(source, staging / filename)
            archives = checkpoint / "validation_forecasts"
            if archives.is_dir():
                shutil.copytree(archives, staging / archives.name, dirs_exist_ok=True)
            staging.replace(destination)
        (RUN / "logs").mkdir(exist_ok=True)
        interpreter = Path(sys.executable)
        env = os.environ.copy()
        env.update(
            PYTHONUTF8="1", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2",
            PYTHONWARNINGS="ignore::UserWarning:sklearn.utils.parallel",
        )
        with tempfile.TemporaryDirectory(prefix="fv2_morning_lgb_") as native:
            shutil.copytree(interpreter.parents[1] / "Lib/site-packages/lightgbm", Path(native) / "lightgbm")
            env["PYTHONPATH"] = native
            args = [
                sys.executable, "-B", "-u", "scripts/rerun_20261125/evaluate_fv2_midnight_stability_search.py",
                "--output", str(destination), "--trials", "18000" if expand else "7000",
                "--refine-per-family", "120" if expand else "56",
                "--screen-until", "2026-12-10T07:25:00+09:00" if expand else "2026-12-10T07:40:00+09:00",
                "--refine-until", "2026-12-10T08:30:00+09:00" if expand else "2026-12-10T08:24:00+09:00",
            ]
            with (RUN / "logs" / f"{name}.log").open("ab") as logfile:
                logfile.write(f"\n[{STARTED}] Resuming extended sweep\n".encode())
                logfile.flush()
                code = subprocess.run(
                    args, cwd=ROOT, env=env, stdout=logfile, stderr=subprocess.STDOUT,
                    creationflags=subprocess.CREATE_NO_WINDOW,
                    timeout=max(1, (CUTOFF - datetime.now().astimezone()).total_seconds()),
                ).returncode
    except subprocess.TimeoutExpired:
        code = 124
    finally:
        write_status(status, "complete" if code == 0 else "stopped_at_deadline" if code == 124 else "failed", code)
    sys.exit(code)


if __name__ == "__main__":
    main()

