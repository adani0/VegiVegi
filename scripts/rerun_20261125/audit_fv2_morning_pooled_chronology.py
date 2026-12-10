"""Measure paired uncertainty for the pooling recipes selected on 2025 scores."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from summarize_fv2_followup_intervals import DATE, IDENTITY, read_scores, statistic


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "model_results/fv2_morning_20261210/pooled_chronology"
OUT = ROOT / "model_results/fv2_morning_20261210/pooled_uncertainty"
CONTROL = "baseline__mean_probability"
BLOCK_LENGTHS = (14, 28, 42)
DRAWS = 1200


def sample_block_weights(dates, days):
    block_index = (dates - dates.min()).dt.days.to_numpy() // days
    count = block_index.max() + 1
    rng = np.random.default_rng(20261210 + days)
    draws = rng.integers(count, size=(DRAWS, count))
    block_counts = np.stack([np.bincount(draw, minlength=count) for draw in draws])
    point = np.ones((1, len(dates)), dtype=np.int64)
    return np.concatenate([point, block_counts[:, block_index]]), count


def measured(frame, weights):
    known = statistic(frame, weights)
    fixed = frame.alert.to_numpy(bool)
    positive = frame.spike_label.to_numpy(bool)
    known["fixed_cut_tp"] = weights @ (fixed & positive)
    known["fixed_cut_fp"] = weights @ (fixed & ~positive)
    return known


def load_frame(panel, candidate):
    frame = read_scores(SOURCE / f"test_{panel}__{candidate}.csv")
    assert len(frame) == 1099 and frame.spike_label.sum() == 126
    assert int(frame.same_116.sum()) == 116
    assert frame.prior_year_cutoff.dtype == bool
    return frame.assign(alert=frame.prior_year_cutoff)


@threadpool_limits.wrap(limits=2)
def main():
    locked = json.loads((SOURCE / "selection_2025.json").read_text(encoding="utf-8"))
    rows = []
    for panel, candidates in locked.items():
        control = load_frame(panel, CONTROL)
        comparisons = {}
        for candidate in candidates:
            if candidate == CONTROL:
                continue
            frame = load_frame(panel, candidate)
            pd.testing.assert_frame_equal(control[IDENTITY], frame[IDENTITY])
            comparisons[candidate] = frame
        for days in BLOCK_LENGTHS:
            weights, count = sample_block_weights(control[DATE], days)
            control_values = measured(control, weights)
            for candidate, frame in comparisons.items():
                for metric, value in measured(frame, weights).items():
                    anchor = control_values[metric]
                    change = value - anchor
                    lower, upper = np.quantile(change[1:], [0.025, 0.975])
                    rows.append(dict(
                        panel=panel, candidate=candidate, metric=metric, block_days=days, blocks=count,
                        draws=DRAWS, control=anchor[0], candidate_value=value[0], delta=change[0],
                        lower_95=lower, upper_95=upper,
                    ))
    OUT.mkdir(exist_ok=True)
    columns = ["panel", "candidate", "metric", "block_days", "blocks", "draws", "control",
               "candidate_value", "delta", "lower_95", "upper_95"]
    pd.DataFrame(rows, columns=columns).to_csv(OUT / "paired_intervals.csv", index=False)
    print(f"Paired calendar-block contrasts: {len(rows)}. Fixed 2025 rules; no candidate selection.")


if __name__ == "__main__":
    main()
