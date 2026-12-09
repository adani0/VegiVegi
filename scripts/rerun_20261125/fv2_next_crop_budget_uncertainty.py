"""Paired uncertainty for chosen budget reallocations without refitting rules."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fv2_next_crop_budget import KEYS, OUT
from fv2_next_score_ensemble import hash_file, weighted_metrics
from evaluate_exact7_matched_alert_budget import BLOCK_DAYS, DRAWS, resample_weights


def main():
    forecasts = OUT / "test_predictions.csv"
    frame = pd.read_csv(forecasts, float_precision="round_trip", parse_dates=KEYS[1:])
    with (OUT / "protocol_2025_lock.json").open(encoding="utf-8") as handle:
        locks = json.load(handle)["locks"]
    rows = []
    for source, lock in locks.items():
        same = frame.loc[frame.source.eq(source) & frame.rule.eq("equal")].sort_values(KEYS, ignore_index=True)
        fit = frame.loc[frame.source.eq(source) & frame.rule.eq(lock["selected"])].sort_values(KEYS, ignore_index=True)
        assert same[KEYS + ["spike_label"]].equals(fit[KEYS + ["spike_label"]])
        draws, blocks = resample_weights(same, DRAWS)
        before = weighted_metrics(same, same.score.to_numpy(), same.alert.to_numpy(),
                                  lock["quotas"]["equal"], draws)["f1_top116"]
        after = weighted_metrics(fit, fit.score.to_numpy(), fit.alert.to_numpy(),
                                 lock["quotas"][lock["selected"]], draws)["f1_top116"]
        lo, hi = np.nanquantile(after - before, [.025, .975])
        rows.append({"source": source, "candidate": lock["selected"], "contrast": "F1 at total budget 116",
                     "lo95": lo, "hi95": hi, "draws": DRAWS, "block_days": BLOCK_DAYS, "blocks": blocks,
                     "forecast_sha256": hash_file(forecasts), "script_sha256": hash_file(Path(__file__))})
    pd.DataFrame(rows).to_csv(OUT / "bootstrap.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
