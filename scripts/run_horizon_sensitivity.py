"""Run 14/28-trading-day event models and summarize item-level import effects."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

import run_market_weather_event_models as experiment


ROOT = Path(__file__).resolve().parents[1]
BASE_OUTPUT = ROOT / "model_results" / "horizon_sensitivity"
HORIZONS = (14, 28)
METRICS = ["average_precision", "precision", "recall", "f1", "accuracy", "event_recall", "event_precision"]


def summarize(metrics: pd.DataFrame, horizon: int) -> pd.DataFrame:
    means = metrics.groupby(["item", "feature_set"], as_index=False)[METRICS].mean()
    baseline = means[means["feature_set"] == "baseline"].set_index("item")
    rows = []
    for feature_set in ("imports", "weather", "weather_imports"):
        current = means[means["feature_set"] == feature_set].set_index("item")
        for item in baseline.index:
            row = {"horizon": horizon, "item": item, "feature_set": feature_set}
            for metric in METRICS:
                row[metric] = current.loc[item, metric]
                row[f"delta_{metric}_vs_baseline"] = current.loc[item, metric] - baseline.loc[item, metric]
            rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    BASE_OUTPUT.mkdir(parents=True, exist_ok=True)
    summaries = []
    all_metrics = []
    for horizon in HORIZONS:
        output = BASE_OUTPUT / f"horizon_{horizon}"
        print(f"\n===== {horizon} trading days =====", flush=True)
        experiment.HORIZON = horizon
        experiment.OUTPUT = output
        experiment.main()
        metrics = pd.read_csv(output / "market_weather_metrics.csv", encoding="utf-8-sig")
        metrics.insert(0, "horizon", horizon)
        all_metrics.append(metrics)
        summaries.append(summarize(metrics, horizon))

    combined_metrics = pd.concat(all_metrics, ignore_index=True)
    item_effects = pd.concat(summaries, ignore_index=True)
    combined_metrics.to_csv(BASE_OUTPUT / "all_model_metrics_14_28.csv", index=False, encoding="utf-8-sig")
    item_effects.to_csv(BASE_OUTPUT / "item_feature_effects_14_28.csv", index=False, encoding="utf-8-sig")

    compact = item_effects[item_effects["feature_set"].isin(["imports", "weather_imports"])][
        ["horizon", "item", "feature_set", "average_precision", "delta_average_precision_vs_baseline",
         "recall", "delta_recall_vs_baseline", "f1", "delta_f1_vs_baseline",
         "event_recall", "delta_event_recall_vs_baseline"]
    ]
    compact.to_csv(BASE_OUTPUT / "import_effect_compact_14_28.csv", index=False, encoding="utf-8-sig")
    print("\nItem-level import effects (mean across four models)")
    print(compact.round(3).to_string(index=False))
    print(f"Complete: {BASE_OUTPUT}")


if __name__ == "__main__":
    main()
