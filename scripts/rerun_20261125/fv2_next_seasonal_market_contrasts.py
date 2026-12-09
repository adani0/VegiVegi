"""Recompare existing seasonal/market predictions conditionally without fitting models."""
from pathlib import Path
import os

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "2")

import numpy as np
import pandas as pd

from fv2_next_score_ensemble import DATE, KEYS, hash_file, weighted_metrics
from fv2_next_seasonal_market import FAMILIES, OUT
from evaluate_exact7_matched_alert_budget import BLOCK_DAYS, DRAWS, resample_weights

CONTRASTS = (
    ("market_breadth", "market_coverage"),
    ("market_mix", "market_coverage"),
    ("market_both", "market_coverage"),
    ("market_both", "market_breadth"),
    ("market_both", "market_mix"),
    ("seasonal_market", "market_both"),
)


def main():
    path = OUT / "predictions.csv"
    frame = pd.read_csv(path, float_precision="round_trip", parse_dates=KEYS[1:])
    test = frame.loc[frame.split.eq("test")]
    reference = test.loc[test.candidate.eq("extra_trees|base")].sort_values(KEYS, ignore_index=True)
    shared = [*KEYS, "origin_price", "actual_price", "spike_label", "run_id"]
    draws, blocks = resample_weights(reference, DRAWS)
    quotas = {item: 29 for item in reference.item.unique()}
    metrics = pd.read_csv(OUT / "metrics.csv")
    overall = metrics.loc[metrics.item.eq("전체") & metrics.split.eq("test")].set_index(["candidate", "policy"])
    columns = {
        "ap": ("ap", "oof_cut"), "f1_with_cut": ("f1", "oof_cut"), "f1_top116": ("f1", "top116"),
    }
    output = []
    source_hash, script_hash = hash_file(path), hash_file(Path(__file__))
    for family in FAMILIES:
        boot = {}
        for arm in dict.fromkeys(arm for pair in CONTRASTS for arm in pair):
            subset = test.loc[test.candidate.eq(f"{family}|{arm}")].sort_values(KEYS, ignore_index=True)
            pd.testing.assert_frame_equal(reference[shared], subset[shared])
            boot[arm] = weighted_metrics(reference, subset.score.to_numpy(), subset.alarm_cut.eq(True).to_numpy(),
                                         quotas, draws)
        for new, prior in CONTRASTS:
            for name, (metric, policy) in columns.items():
                diff = boot[new][name] - boot[prior][name]
                lower, upper = np.nanquantile(diff, [.025, .975])
                point = overall.loc[(f"{family}|{new}", policy), metric] - overall.loc[(f"{family}|{prior}", policy), metric]
                output.append(dict(family=family, candidate=new, baseline=prior, metric=name, delta=point,
                                   lo95=lower, hi95=upper, draws=DRAWS, block_days=BLOCK_DAYS, blocks=blocks,
                                   predictions_sha256=source_hash, script_sha256=script_hash))
    pd.DataFrame(output).to_csv(OUT / "conditional_contrasts.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
