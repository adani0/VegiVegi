"""Transfer label-free 2025 score cutoffs to the saved 2026 factorial forecasts."""

import argparse
from itertools import product
import json
from math import floor, isclose
from pathlib import Path

import numpy as np
import pandas as pd

from summarize_direct_spike_2026 import metrics


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "model_results"
OUT = RESULTS / "four_crop_exact7_validation_alert_quantiles_v01"
ROUTES = {
    "price": RESULTS / "four_crop_exact7_factorial_v01",
    "direct": RESULTS / "four_crop_exact7_factorial_direct_v01",
}
MODELS = ("arima", "sarima", "xgboost", "neuralprophet", "fno", "qwen", "timesfm3")
PERIODS = ("short", "long")
ARMS = ("base", "weather", "diff", "both")
FRACTIONS = (5, 10, 15, 20)
ORIGINAL = "original_validation_fpr10"
KEYS = ["item", "경매일자", "resolved_at"]
COHORT = [*KEYS, "spike_label", "run_id"]
MATCHED_METRICS = (
    "ap", "f1", "precision", "recall", "accuracy", "tp", "fp", "alerts", "alert_rate",
    "false_positive_rate", "detected_episodes", "episode_recall",
)


def read_scores(path, route):
    numeric = {name: float for name in ("score", "forecast", "origin_price")}
    frame = pd.read_csv(path, encoding="utf-8-sig", converters=numeric)
    frame = frame.sort_values(KEYS, ignore_index=True)
    assert not frame.duplicated(KEYS[:2]).any()
    if "score" not in frame:
        assert route == "price"
        frame["score"] = frame.forecast / frame.origin_price - 1
    assert np.isfinite(frame.score).all()
    resolved = pd.to_datetime(frame.resolved_at)
    issued = pd.to_datetime(frame["경매일자"])
    assert (resolved - issued).dt.days.eq(7).all()
    return frame


def score_boundary(scores, percent):
    """Limit historical alerts to floor(n * percent / 100), excluding ties."""
    budget = floor(len(scores) * percent / 100)
    ranked = np.sort(scores)[::-1]
    return float(ranked[budget]), budget


def rate_fields(frame, alerts):
    negative = frame.spike_label.eq(0).to_numpy()
    return {
        "n": len(frame),
        "alerts": int(alerts.sum()),
        "alert_rate": float(alerts.mean()),
        "negatives": int(negative.sum()),
        "fp": int((negative & alerts).sum()),
        "fpr": float(alerts[negative].mean()),
    }


def evaluate_configuration(route, model, period, arm, cohort):
    folder = ROUTES[route] / model / period / arm
    validation = read_scores(folder / "validation_raw.csv", route)
    test = read_scores(folder / "predictions.csv", route)
    assert (len(validation), len(test)) == (1191, 1099)
    assert validation.resolved_at.max() < test["경매일자"].min()
    for split, frame in (("validation", validation), ("test", test)):
        if split in cohort:
            pd.testing.assert_frame_equal(frame[COHORT], cohort[split])
        else:
            cohort[split] = frame[COHORT].copy()

    config = {"route": route, "model": model, "period": period, "arm": arm}
    thresholds = pd.read_csv(folder / "thresholds.csv", converters={"threshold": float}).set_index("item")
    original = test.alert.to_numpy(dtype=bool)
    alerts_by_policy = {ORIGINAL: original, **{
        f"validation_alert{percent:02d}": np.zeros(len(test), dtype=bool) for percent in FRACTIONS
    }}
    cut_rows, audit_rows = [], []
    for crop, past in validation.groupby("item", sort=True):
        present = test.loc[test.item.eq(crop)]
        saved = thresholds.loc[crop]
        negatives = past.loc[past.spike_label.eq(0), "score"].to_numpy()
        boundary, budget = score_boundary(negatives, 10)
        assert len(negatives) == saved.validation_negative
        assert saved.validation_false_alarms <= budget
        assert isclose(saved.threshold, boundary, rel_tol=1e-10, abs_tol=1e-12)
        saved_test_alerts = original[present.index]
        cutoff_test_alerts = present.score.ge(saved.threshold).to_numpy()
        mismatch = int(np.count_nonzero(cutoff_test_alerts != saved_test_alerts))
        assert mismatch == 0
        audit_rows.append({
            **config, "item": crop, "validation_negatives": len(negatives),
            "validation_fp_budget": budget, "stored_threshold": saved.threshold,
            "recomputed_boundary": boundary, "stored_validation_fp": int(saved.validation_false_alarms),
            "recomputed_validation_fp": int((negatives > boundary).sum()),
            "test_alert_mismatches": mismatch,
        })

        for percent in FRACTIONS:
            name = f"validation_alert{percent:02d}"
            cutoff, target_alerts = score_boundary(past.score.to_numpy(), percent)
            past_alerts = past.score.gt(cutoff).to_numpy()
            present_alerts = present.score.gt(cutoff).to_numpy()
            assert past_alerts.sum() <= target_alerts
            alerts_by_policy[name][present.index] = present_alerts
            cut_rows.append({
                **config, "item": crop, "policy": name, "target_year": 2025,
                "target_alert_percent": percent, "target_validation_alerts": target_alerts,
                "cutoff": cutoff,
                **{f"validation_{k}": v for k, v in rate_fields(past, past_alerts).items()},
                **{f"test_{k}": v for k, v in rate_fields(present, present_alerts).items()},
            })

    stored = pd.read_csv(folder / "metrics.csv").set_index("item")
    rows = []
    for item, subset in [("전체", test), *test.groupby("item", sort=True)]:
        for policy, alerts in alerts_by_policy.items():
            measured = metrics(subset, subset.score.to_numpy(), alerts[subset.index])
            if policy == ORIGINAL:
                for name, value in measured.items():
                    assert isclose(value, stored.loc[item, name], rel_tol=1e-10, abs_tol=1e-12)
            rows.append({
                **config, "item": item, "policy": policy, **measured,
                "alert_rate": measured["alerts"] / len(subset),
                "episode_recall": measured["detected_episodes"] / measured["episodes"],
            })
    return rows, cut_rows, audit_rows


def summarize(all_metrics):
    overall = all_metrics.loc[all_metrics.item.eq("전체")].copy()
    identifiers = ["route", "model", "period", "arm"]
    references = overall.loc[overall.policy.eq(ORIGINAL), [*identifiers, *MATCHED_METRICS]]
    deltas = overall.merge(references, on=identifiers, suffixes=("", "_original"), validate="many_to_one")
    for metric in MATCHED_METRICS:
        deltas[f"delta_{metric}"] = deltas[metric] - deltas[f"{metric}_original"]

    period_keys = ["route", "model", "arm", "policy"]
    long = overall.loc[overall.period.eq("long"), [*period_keys, *MATCHED_METRICS]]
    short = overall.loc[overall.period.eq("short"), [*period_keys, *MATCHED_METRICS]]
    length_effect = long.merge(short, on=period_keys, suffixes=("_long", "_short"), validate="one_to_one")
    for metric in MATCHED_METRICS:
        length_effect[f"delta_{metric}"] = length_effect[f"{metric}_long"] - length_effect[f"{metric}_short"]

    rows = []
    summaries = ["f1", "precision", "recall", "alerts", "alert_rate", "fp", "false_positive_rate",
                 "detected_episodes", "episode_recall"]
    for (route, policy), group in deltas.groupby(["route", "policy"], sort=True):
        pairs = length_effect.loc[length_effect.route.eq(route) & length_effect.policy.eq(policy)]
        assert len(group) == 56 and len(pairs) == 28
        row = {"route": route, "policy": policy, "configurations": len(group), "history_pairs": len(pairs)}
        for name in summaries:
            row.update({f"{name}_{stat}": getattr(group[name], stat)() for stat in ("median", "min", "max")})
        row.update({
            "f1_higher_than_original": int(group.delta_f1.gt(0).sum()),
            "f1_equal_to_original": int(group.delta_f1.eq(0).sum()),
            "fp_lower_than_original": int(group.delta_fp.lt(0).sum()),
            "fpr_over_10_percent": int(group.false_positive_rate.gt(.10).sum()),
            "no_test_alerts": int(group.alerts.eq(0).sum()),
            "long_history_f1_improved": int(pairs.delta_f1.gt(0).sum()),
            "long_history_delta_f1_median": pairs.delta_f1.median(),
        })
        rows.append(row)
    return deltas, length_effect, pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT, help="New result directory")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output directory already exists: {args.output}")

    scores, cutoffs, audit = [], [], []
    cohort = {}
    for route, model, period, arm in product(ROUTES, MODELS, PERIODS, ARMS):
        rows, cuts, audited = evaluate_configuration(route, model, period, arm, cohort)
        scores.extend(rows)
        cutoffs.extend(cuts)
        audit.extend(audited)
    all_metrics = pd.DataFrame(scores)
    deltas, history, summary = summarize(all_metrics)
    args.output.mkdir(parents=True)
    for name, frame in {
        "metrics": all_metrics, "thresholds": pd.DataFrame(cutoffs), "original_policy_audit": pd.DataFrame(audit),
        "overall_comparison": deltas, "long_short_comparison": history, "policy_summary": summary,
    }.items():
        frame.to_csv(args.output / f"{name}.csv", index=False, encoding="utf-8-sig")
    protocol = {
        "validation_year": 2025, "test_year": 2026, "primary_alert_percent": 10,
        "sensitivity_alert_percent": [5, 15, 20],
        "policy": "Per crop and configuration, score at descending rank floor(percent * n / 100) + 1. "
                  "Alert only for scores above the cutoff. Derive cutoff from all 2025 scores without labels.",
        "original_comparison": "Stored alerts with per-crop 2025 validation FPR <= 10%. Original files untouched.",
        "test_application": "Apply fixed numerical cutoffs to 2026 forecasts with no test-year recalibration. "
                            "The forecasts were generated by a refit through 2025; rates may change with score scale.",
        "price_score": "Forecast price divided by issue-date price, minus one.",
        "comparison_unit": "112 paired route-specific configurations with shared cohorts and four crop cutoffs each.",
    }
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    display = ["route", "policy", "f1_median", "precision_median", "alerts_median", "fp_median",
               "false_positive_rate_median", "detected_episodes_median", "long_history_f1_improved"]
    print(summary[display].to_string(index=False))


if __name__ == "__main__":
    main()
