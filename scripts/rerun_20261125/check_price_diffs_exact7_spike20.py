"""Score the fixed 2026 price forecasts as exact-seven-day 20% spike alerts."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from freeze_exact7_weather_panel import CROPS
from summarize_price_diffs_2026 import KEYS, LOCKED, PRICES, READ


MODEL_NAMES = ["origin_price", "arima", "sarima", "neuralprophet", "xgboost", "qwen", "fno"]
THRESHOLD = 1.20


def average_precision(actual, scores):
    by_score = (pd.DataFrame({"score": scores, "actual": actual.astype(int)})
                .groupby("score", sort=True).actual.agg(["sum", "count"]).iloc[::-1])
    total = by_score["sum"].sum()
    if total == 0:
        return np.nan
    precision = by_score["sum"].cumsum() / by_score["count"].cumsum()
    return float((precision * by_score["sum"] / total).sum())


def episode_count(rows):
    return len(rows[["item", "run_id"]].drop_duplicates())


def score(frame, model):
    actual = frame.actual_spike_20
    alert = frame[f"alert_{model}"]
    hits = frame.loc[actual & alert]
    true_alerts = len(hits)
    false_alerts = int((alert & ~actual).sum())
    n_positive = int(actual.sum())
    n_alerted = true_alerts + false_alerts
    total_episodes = episode_count(frame.loc[actual])
    detected = episode_count(hits)
    abs_error = (frame[model] - frame.actual_price).abs()
    return {
        "model": model, "evaluated": len(frame), "actual_spike_days": n_positive, "actual_episodes": total_episodes,
        "alerts": n_alerted, "true_alerts": true_alerts, "false_alerts": false_alerts,
        "missed_spike_days": n_positive - true_alerts, "detected_episodes": detected,
        "precision": true_alerts / n_alerted if n_alerted else np.nan,
        "recall": true_alerts / n_positive if n_positive else np.nan,
        "episode_recall": detected / total_episodes if total_episodes else np.nan,
        "ap": average_precision(actual, frame[f"predicted_change_{model}"]),
        "actual_spike_mae": abs_error[actual].mean(), "non_spike_mae": abs_error[~actual].mean(),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs", type=Path, required=True)
    args = cli.parse_args()
    matched = pd.read_csv(args.runs / "matched_predictions.csv", **READ).sort_values(KEYS, ignore_index=True)
    archive = pd.read_csv(LOCKED, **READ).sort_values(KEYS, ignore_index=True)
    pd.testing.assert_frame_equal(matched[KEYS], archive[KEYS])
    np.testing.assert_allclose(matched[PRICES], archive[PRICES], rtol=0, atol=1e-9)
    assert len(matched) == 1099 and (matched.resolved_at - matched[KEYS[1]]).eq(pd.Timedelta(days=7)).all()
    matched["actual_change"] = matched.actual_price / matched.origin_price - 1
    cutoff = THRESHOLD * matched.origin_price
    matched["actual_spike_20"] = matched.actual_price.ge(cutoff)
    matched["run_id"] = archive.run_id
    assert matched.actual_spike_20.eq(archive.spike_label.eq(1)).all()
    assert matched.actual_spike_20.eq(matched.run_id.ge(0)).all()
    controls = [f"{name}_no_added_diffs" for name in MODEL_NAMES if f"{name}_no_added_diffs" in matched]
    for name in [*MODEL_NAMES, *controls]:
        matched[f"predicted_change_{name}"] = matched[name] / matched.origin_price - 1
        matched[f"alert_{name}"] = matched[name].ge(cutoff)
    all_scores = []
    for item, frame in [("전체", matched), *((crop, matched.loc[matched.item.eq(crop)]) for crop in CROPS)]:
        all_scores.extend({"item": item, **score(frame, name)} for name in [*MODEL_NAMES, *controls])
    metrics = pd.DataFrame(all_scores)
    carry = metrics.loc[metrics.model.eq("origin_price")]
    np.testing.assert_allclose(carry.ap, carry.actual_spike_days / carry.evaluated, rtol=0, atol=1e-14)
    out = args.runs / "spike20_point_forecasts_v01"
    out.mkdir(exist_ok=False)
    matched.to_csv(out / "daily_predictions.csv", index=False, encoding="utf-8-sig")
    metrics.to_csv(out / "metrics.csv", index=False, encoding="utf-8-sig")
    (out / "protocol.json").write_text(json.dumps({
        "rows": len(matched), "threshold": "actual price or point forecast >= 1.20 × issue price",
        "score_for_ap": "point forecast / issue price - 1", "horizon": "exact seven calendar days",
        "episode": "reused frozen panel ID, one alert within a true episode is one detected episode",
    }, indent=2) + "\n", encoding="utf-8")
    chosen = ["item", "model", "actual_spike_days", "actual_episodes", "alerts", "true_alerts", "false_alerts",
              "detected_episodes", "precision", "recall", "ap", "actual_spike_mae"]
    print(metrics.loc[metrics.item.eq("전체"), chosen].round(4).to_string(index=False))
    print(carry[["item", "evaluated", "actual_spike_days", "actual_episodes"]].to_string(index=False))


if __name__ == "__main__":
    main()
