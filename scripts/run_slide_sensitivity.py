"""Run the sensitivity comparisons promised in the M1 slides.

Compares price-only vs price+volume for 3/7/14 trading days and 10/15/20%
spike definitions using Logistic Regression and ExtraTrees. It also records a
no-information AUPRC and a simple recent-spike rule.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, precision_score, recall_score

import run_market_weather_event_models as experiment


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "model_results" / "slide_sensitivity"
HORIZONS = (3, 7, 14)
THRESHOLDS = (0.10, 0.15, 0.20)


def selected_models():
    available = ORIGINAL_MODELS()
    return {name: available[name] for name in ("LogisticRegression", "ExtraTrees")}


def price_only(features: list[str]) -> list[str]:
    return [feature for feature in features if "volume" not in feature]


def rule_metrics(item: str, frame: pd.DataFrame, horizon: int, threshold: float) -> dict:
    usable = frame.dropna(subset=["spike_label"])
    test = usable[usable["경매일자"] >= experiment.TEST_START].copy()
    actual = test["spike_label"].astype(int).to_numpy()
    # Predict a future spike when the same threshold was already exceeded over
    # the previous seven observed market days. This uses no future information.
    score = (test["price_return_7"] >= threshold).fillna(False).astype(float).to_numpy()
    predicted = score.astype(int)
    return {
        "item": item, "horizon": horizon, "spike_threshold": threshold,
        "feature_set": "recent_spike_rule", "model": "RecentSpikeRule",
        "test_samples": len(test), "test_spikes": int(actual.sum()),
        "test_spike_rate": float(actual.mean()), "threshold": 0.5,
        "average_precision": average_precision_score(actual, score),
        "precision": precision_score(actual, predicted, zero_division=0),
        "recall": recall_score(actual, predicted, zero_division=0),
        "f1": f1_score(actual, predicted, zero_division=0),
        "accuracy": accuracy_score(actual, predicted),
        "no_information_auprc": float(actual.mean()),
        **experiment.event_metrics(test, predicted),
    }


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    raw = experiment.load_data()
    all_metrics = []

    for horizon in HORIZONS:
        for threshold in THRESHOLDS:
            experiment.HORIZON = horizon
            experiment.SPIKE_THRESHOLD = threshold
            print(f"\n=== horizon={horizon}, spike={threshold:.0%} ===", flush=True)
            for item in experiment.ITEMS:
                print(f"[{item}]", flush=True)
                frame, baseline_features = experiment.build_features(raw[raw["품목명"] == item])
                configurations = {
                    "price_only": price_only(baseline_features),
                    "price_volume": baseline_features,
                }
                for feature_set, features in configurations.items():
                    metrics, _ = experiment.evaluate_configuration(item, frame, feature_set, features)
                    for row in metrics:
                        row["horizon"] = horizon
                        row["spike_threshold"] = threshold
                    all_metrics.extend(metrics)
                all_metrics.append(rule_metrics(item, frame, horizon, threshold))

    metrics = pd.DataFrame(all_metrics)
    metrics.to_csv(OUTPUT / "slide_sensitivity_metrics.csv", index=False, encoding="utf-8-sig")

    model_rows = metrics[metrics["model"].isin(["LogisticRegression", "ExtraTrees"])]
    input_effect = (model_rows.groupby(["horizon", "spike_threshold", "item", "feature_set"])
                    [["average_precision", "recall", "f1", "accuracy", "event_recall"]].mean().reset_index())
    wide = input_effect.pivot(index=["horizon", "spike_threshold", "item"], columns="feature_set")
    effects = pd.DataFrame(index=wide.index)
    for metric in ("average_precision", "recall", "f1", "accuracy", "event_recall"):
        effects[f"price_only_{metric}"] = wide[(metric, "price_only")]
        effects[f"price_volume_{metric}"] = wide[(metric, "price_volume")]
        effects[f"delta_{metric}"] = wide[(metric, "price_volume")] - wide[(metric, "price_only")]
    effects.reset_index().to_csv(OUTPUT / "price_volume_effects.csv", index=False, encoding="utf-8-sig")

    rules = metrics[metrics["model"] == "RecentSpikeRule"]
    rules.to_csv(OUTPUT / "baseline_rules.csv", index=False, encoding="utf-8-sig")
    summary = (effects.reset_index().groupby(["horizon", "spike_threshold"])
               [["delta_average_precision", "delta_recall", "delta_f1", "delta_event_recall"]]
               .mean().reset_index())
    summary.to_csv(OUTPUT / "price_volume_summary.csv", index=False, encoding="utf-8-sig")
    print("\nMean price+volume effect over price-only")
    print(summary.round(3).to_string(index=False))
    print(f"Complete: {OUTPUT}")


ORIGINAL_MODELS = experiment.models
experiment.models = selected_models


if __name__ == "__main__":
    main()
