"""Pair the already locked early-year comparisons within calendar-year blocks."""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from evaluate_exact7_matched_alert_budget import top_budget
from evaluate_fv2_np_early_annual_mixtures import DATE, KEYS, MIXTURES, OUT
from evaluate_fv2_next_logit_path_mixture import probabilities
from summarize_direct_spike_2026 import select_alerts
from summarize_fv2_logit_policy_stability import weights_within_year


BASE = "incumbent_seed04"
EARLY_YEARS = range(2018, 2022)


def stats(frame):
    records = []
    for (seed, model, rule), fits in frame.groupby(["seed", "model", "rule"], sort=True):
        tp, fp, fn = (int(fits[name].sum()) for name in ("tp", "fp", "fn"))
        records.append(dict(seed=seed, model=model, rule=rule, tp=tp, fp=fp, fn=fn,
                            f1=2 * tp / (2 * tp + fp + fn), detected_episodes=int(fits.detected_episodes.sum())))
    return pd.DataFrame(records)


def draws_for_seed(group):
    result = {name: {"n": [], "tp": [], "fp": [], "quota_tp": []} for name in MIXTURES}
    for year in EARLY_YEARS:
        earlier = group.loc[group[DATE].dt.year.eq(year - 1)].reset_index(drop=True)
        now = group.loc[group[DATE].dt.year.eq(year)].reset_index(drop=True)
        assert earlier.resolved_at.max() < now[DATE].min()
        weights = weights_within_year(now, year)
        y = now.spike_label.to_numpy(dtype=bool)
        by_crop = now.groupby("item", sort=True).indices
        for name, configuration in MIXTURES.items():
            valid = earlier.assign(score=probabilities(earlier, *configuration))
            test = now.assign(score=probabilities(now, *configuration))
            select_alerts(valid, test, "neuralprophet", name, "score", "alarm")
            alarm = test.alarm.to_numpy(dtype=bool)
            hits = np.zeros(len(weights))
            for positions in by_crop.values():
                hits += top_budget(test, positions, [29], weights)[29][1]
            result[name]["n"].append(weights @ y)
            result[name]["tp"].append(weights @ (y & alarm))
            result[name]["fp"].append(weights @ (~y & alarm))
            result[name]["quota_tp"].append(hits)
    aggregate = {}
    for name, records in result.items():
        n, tp, fp, fixed = (sum(records[key]) for key in ("n", "tp", "fp", "quota_tp"))
        aggregate[name] = {"annual_tp": tp, "annual_fp": fp, "annual_f1": 2 * tp / (n + tp + fp),
                           "equal116_tp": fixed, "equal116_f1": 2 * fixed / (n + 116 * len(EARLY_YEARS))}
    return aggregate


@threadpool_limits.wrap(limits=2)
def main():
    scores = pd.read_csv(OUT / "early_pair_scores.csv.gz", parse_dates=KEYS[1:], float_precision="round_trip")
    trials = pd.read_csv(OUT / "annual_metrics.csv")
    summary = stats(trials.loc[trials.year.isin(EARLY_YEARS)])
    summary.to_csv(OUT / "early_pooled_metrics.csv", index=False, encoding="utf-8-sig")
    intervals = []
    for seed, group in scores.groupby("seed", sort=True):
        draws = draws_for_seed(group)
        for name, sample in draws.items():
            if name == BASE:
                continue
            for field, values in sample.items():
                delta = values - draws[BASE][field]
                lo, hi = np.quantile(delta, [0.025, 0.975])
                intervals.append(dict(seed=seed, model=name, metric=field, lower_95=lo, upper_95=hi))
    pd.DataFrame(intervals).to_csv(OUT / "early_pooled_intervals.csv", index=False, encoding="utf-8-sig")
    print(summary.round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
