"""Run the reproducible project pipeline in a documented order.

Download stages are opt-in because they access external services. Existing processed
files can be reused by running the default analysis stages only.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
STAGES = {
    "prepare": ["inspect_wholesale.py", "run_basic_eda.py"],
    "external": ["fetch_market_weather.py", "fetch_import_features.py"],
    "models": ["run_prediction_models.py", "run_market_weather_event_models.py"],
    "sensitivity": ["run_horizon_sensitivity.py", "run_slide_sensitivity.py",
                    "run_remaining_stability.py"],
    "m2": ["run_m2_dimension_reduction.py", "run_m2_clustering_alternatives.py"],
}


def main() -> None:
    parser = argparse.ArgumentParser(description="농산물 가격 급등 예측 파이프라인")
    parser.add_argument("stages", nargs="*", choices=STAGES, default=["models", "sensitivity", "m2"])
    parser.add_argument("--skip-neuralprophet", action="store_true")
    args = parser.parse_args()
    for stage in args.stages:
        for script in STAGES[stage]:
            command = [sys.executable, str(ROOT / "scripts" / script)]
            if script == "run_prediction_models.py" and args.skip_neuralprophet:
                command.append("--skip-neuralprophet")
            print(f"\n[{stage}] {script}", flush=True)
            subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
