"""Use each historical year's score archive to calibrate the following year's threshold."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

from fv2_next_regime_gated import BENCHMARK, DATE, KEYS, OUT, REGIME
from fv2_next_score_ensemble import fixed_count, hash_file, summarize, threshold_alert, validation_thresholds


def read(path):
    return pd.read_csv(path, float_precision="round_trip", parse_dates=KEYS[1:])


def main():
    tabular_path = OUT / "pre2026_predictions.csv"
    np_path = OUT / "np_pre2026_predictions.csv"
    tabular = read(tabular_path)
    forecasts = tabular
    if np_path.exists():
        forecasts = pd.concat([tabular.loc[tabular.candidate.ne(BENCHMARK)], read(np_path)], ignore_index=True)
    result = []
    for name, saved in forecasts.groupby("candidate", sort=False):
        years = {year: frame.sort_values(KEYS, ignore_index=True) for year, frame in saved.groupby("year")}
        for year, frame in years.items():
            score = frame.score.to_numpy()
            quota = {item: 29 for item in frame.item.unique()}
            decisions = {"top116": fixed_count(frame, score, quota)}
            previous = years.get(year - 1)
            if previous is not None:
                cutoff = pd.Timestamp(f"{year}-01-01")
                earlier = previous.loc[previous.resolved_at.lt(cutoff)].reset_index(drop=True)
                assert earlier.resolved_at.max() < frame[DATE].min()
                cutoffs = validation_thresholds(earlier, earlier.score.to_numpy())
                decisions["prior_year_10pct"] = threshold_alert(frame, score, cutoffs)
            for policy, alarm in decisions.items():
                result.extend(summarize(frame, score, alarm, candidate=name, year=year, policy=policy))
    pd.DataFrame(result).to_csv(OUT / "historic_operating_metrics.csv", index=False, encoding="utf-8-sig")
    country = tabular.loc[tabular.candidate.eq("conditional_forest_20_gated"), ["year", REGIME, "spike_label"]]
    country.groupby(["year", REGIME], as_index=False).spike_label.agg(["count", "sum", "mean"]).to_csv(
        OUT / "historical_regime_incidence.csv", index=False, encoding="utf-8-sig")
    audit = {"tabular_input_sha256": hash_file(tabular_path), "script_sha256": hash_file(Path(__file__)),
             "policies": "Only prior year's fully resolved records set the per-crop 10% FPR threshold. 2022 lacks 2021 predictions. The alternative is retrospective top 29 per crop."}
    if np_path.exists():
        audit["np_input_sha256"] = hash_file(np_path)
    (OUT / "historic_operating_protocol.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
