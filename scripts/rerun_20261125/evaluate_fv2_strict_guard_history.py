"""Replay the locked zero-penalty, small-margin guard across earlier years."""

from datetime import datetime, timezone
import argparse
import json

from neuralprophet import set_log_level
from threadpoolctl import threadpool_limits
import torch

from evaluate_fv2_guarded_alert_history import (
    LABELS, OUT as RAW_OUTPUT, SEEDS, STOP, STRICT, YEAR_ORDER, label, load_diff_panel,
    model_rows, old_calendars, replay_available, train_year, write_table,
)


OUT = RAW_OUTPUT / "strict_replay"


def freeze_plan(manifest):
    plan = {
        "source_sha256": manifest["sha256"],
        "frozen_guard": label(STRICT),
        "seeds": list(SEEDS),
        "lambda": 0.0,
        "voter_discreteness": "agreeing fraction <=0.05 means zero of 16",
        "calibration": "before assessment, use previous year's resolved nonspikes only, per-crop top 10% cutpoint",
        "forecast_fit": "every outcome resolved before Jan 1 of target calendar year, original 30 epochs",
        "no_new_fits_after_kst": STOP.isoformat(),
        "calendar_order": list(YEAR_ORDER),
        "baseline": "archived zero-penalty baseline at original seed 20261204",
        "decision": "fixed before new historical calculations, no alternative or threshold re-selection",
    }
    dest = OUT / "protocol_before_training.json"
    if dest.exists():
        assert json.loads(dest.read_text(encoding="utf-8"))["settings"] == plan
    else:
        dest.write_text(json.dumps(dict(locked_utc=datetime.now(timezone.utc).isoformat(), settings=plan),
                                   indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


@threadpool_limits.wrap(limits=2)
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lock-only", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    set_log_level("ERROR")
    panel, manifest = load_diff_panel()
    freeze_plan(manifest)
    if args.lock_only:
        return
    baseline = old_calendars()
    known, query = model_rows(panel, baseline[LABELS])
    replay_available(baseline, output=OUT, spec=STRICT)
    for year in YEAR_ORDER:
        path = OUT / f"votes_{year}.csv.gz"
        if path.exists():
            continue
        if datetime.now(timezone.utc) >= STOP:
            break
        votes = train_year(known, query, year, output=OUT, doses=(0,))
        if votes is None:
            break
        write_table(votes, path)
        replay_available(baseline, output=OUT, spec=STRICT)
    print("Strict guard calendar score years:",
          [year for year in YEAR_ORDER if (OUT / f"votes_{year}.csv.gz").exists()], flush=True)


if __name__ == "__main__":
    main()
