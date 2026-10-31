"""Run remaining PCS stability checks at the representative 7-day/20% setting."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, f1_score, recall_score

import run_market_weather_event_models as exp


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "model_results/remaining_stability"
METRICS_FILE = OUTPUT / "remaining_stability_metrics.csv"
MODELS = ("LogisticRegression", "ExtraTrees")


def selected_models():
    models = exp.models()
    return {name: models[name] for name in MODELS}


def national_rows(raw: pd.DataFrame) -> pd.DataFrame:
    valid = raw[(raw["가격_원kg"] > 0) & (raw["거래물량_kg"] > 0)].copy()
    national = (valid.groupby(["경매일자", "품목명"], as_index=False)
                .agg(거래물량_kg=("거래물량_kg", "sum"), 거래금액_원=("거래금액_원", "sum")))
    national["가격_원kg"] = national["거래금액_원"] / national["거래물량_kg"]
    national["도매시장코드"] = 0
    national["도매시장명"] = "전국"
    return national


def max_within_label(frame: pd.DataFrame) -> pd.Series:
    labels = pd.Series(pd.NA, index=frame.index, dtype="Int64")
    for _, market in frame.groupby("도매시장코드", sort=False):
        price = market["가격_원kg"].astype(float)
        future = pd.concat([price.shift(-step) for step in range(1, exp.HORIZON + 1)], axis=1)
        future_max = future.max(axis=1, skipna=True)
        valid = future.notna().sum(axis=1) == exp.HORIZON
        values = (future_max / price - 1 >= exp.SPIKE_THRESHOLD).astype("Int64")
        values.loc[~valid] = pd.NA
        labels.loc[market.index] = values
    return labels


def fit_score(frame: pd.DataFrame, features: list[str], split: dict[str, pd.Timestamp], tag: str) -> list[dict]:
    usable = frame.dropna(subset=["spike_label"]).copy()
    train = usable[
        (usable["경매일자"] <= split["train_end"])
        & (usable["future_date"] <= split["train_end"])
    ]
    valid = usable[
        (usable["경매일자"] > split["train_end"])
        & (usable["경매일자"] <= split["valid_end"])
        & (usable["future_date"] <= split["valid_end"])
    ]
    train_valid = usable[
        (usable["경매일자"] <= split["valid_end"])
        & (usable["future_date"] <= split["valid_end"])
    ]
    test = usable[(usable["경매일자"] >= split["test_start"]) & (usable["경매일자"] <= split["test_end"])]
    rows = []
    for model_name, estimator in selected_models().items():
        select = clone(estimator)
        select.fit(train[features], train["spike_label"].astype(int))
        threshold = exp.choose_threshold(valid["spike_label"].astype(int).to_numpy(), select.predict_proba(valid[features])[:, 1])
        model = clone(estimator)
        model.fit(train_valid[features], train_valid["spike_label"].astype(int))
        score = model.predict_proba(test[features])[:, 1]
        actual = test["spike_label"].astype(int).to_numpy()
        predicted = (score >= threshold).astype(int)
        rows.append({
            "check": tag, "model": model_name, "test_samples": len(test),
            "spike_rate": float(actual.mean()), "average_precision": average_precision_score(actual, score),
            "auprc_lift": average_precision_score(actual, score) - actual.mean(),
            "recall": recall_score(actual, predicted, zero_division=0),
            "f1": f1_score(actual, predicted, zero_division=0),
        })
    return rows


def high_risk_jaccard() -> pd.DataFrame:
    path = ROOT / "model_results/market_weather_events/market_weather_predictions.csv"
    predictions = pd.read_csv(path, encoding="utf-8-sig")
    predictions = predictions[predictions["feature_set"] == "baseline"]
    rows = []
    for item, item_data in predictions.groupby("item"):
        sets = {}
        for model, model_data in item_data.groupby("model"):
            cutoff = model_data["score"].quantile(0.9)
            sets[model] = set(zip(model_data.loc[model_data["score"] >= cutoff, "date"],
                                  model_data.loc[model_data["score"] >= cutoff, "market_code"]))
        names = sorted(sets)
        for i, left in enumerate(names):
            for right in names[i + 1:]:
                union = sets[left] | sets[right]
                rows.append({"item": item, "model_a": left, "model_b": right,
                             "top10_jaccard": len(sets[left] & sets[right]) / len(union) if union else np.nan})
    return pd.DataFrame(rows)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    exp.HORIZON, exp.SPIKE_THRESHOLD = 7, 0.20
    raw = exp.load_data()
    rows = []
    fixed = {"train_end": pd.Timestamp("2025-09-30"), "valid_end": pd.Timestamp("2025-12-31"),
             "test_start": pd.Timestamp("2026-01-01"), "test_end": pd.Timestamp("2026-06-30")}

    # 1. Market-pooled exact t+h reference.
    for item in exp.ITEMS:
        frame, features = exp.build_features(raw[raw["품목명"] == item])
        for row in fit_score(frame, features, fixed, f"market_exact_{item}"):
            row.update(item=item, scope="market", label="exact", filter="none", split="fixed")
            rows.append(row)

    # 2. National weighted price.
    national = national_rows(raw)
    for item in exp.ITEMS:
        frame, features = exp.build_features(national[national["품목명"] == item])
        for row in fit_score(frame, features, fixed, f"national_exact_{item}"):
            row.update(item=item, scope="national", label="exact", filter="none", split="fixed")
            rows.append(row)

    # 3. Any spike within the next h observed days.
    for item in exp.ITEMS:
        frame, features = exp.build_features(raw[raw["품목명"] == item])
        frame["spike_label"] = max_within_label(frame)
        for row in fit_score(frame, features, fixed, f"market_max_{item}"):
            row.update(item=item, scope="market", label="max_within", filter="none", split="fixed")
            rows.append(row)

    # 4. Remove the lowest 5% of volume separately by item.
    filtered_parts = []
    for item, data in raw.groupby("품목명"):
        cutoff = data["거래물량_kg"].quantile(0.05)
        filtered_parts.append(data[data["거래물량_kg"] >= cutoff])
    filtered = pd.concat(filtered_parts)
    for item in exp.ITEMS:
        frame, features = exp.build_features(filtered[filtered["품목명"] == item])
        for row in fit_score(frame, features, fixed, f"market_volume_p05_{item}"):
            row.update(item=item, scope="market", label="exact", filter="volume_p05", split="fixed")
            rows.append(row)

    # 5. Two expanding rolling-origin folds.
    folds = [
        {"train_end": pd.Timestamp("2025-03-31"), "valid_end": pd.Timestamp("2025-06-30"),
         "test_start": pd.Timestamp("2025-07-01"), "test_end": pd.Timestamp("2025-09-30")},
        fixed,
    ]
    for fold_index, fold in enumerate(folds, start=1):
        for item in exp.ITEMS:
            frame, features = exp.build_features(raw[raw["품목명"] == item])
            for row in fit_score(frame, features, fold, f"rolling_{fold_index}_{item}"):
                row.update(item=item, scope="market", label="exact", filter="none", split=f"rolling_{fold_index}")
                rows.append(row)

    metrics = pd.DataFrame(rows)
    metrics.to_csv(METRICS_FILE, index=False, encoding="utf-8-sig")
    summary = metrics.groupby(["scope", "label", "filter", "split"])[
        ["spike_rate", "average_precision", "auprc_lift", "recall", "f1"]].agg(["median", "min", "max"])
    summary.to_csv(OUTPUT / "remaining_stability_summary.csv", encoding="utf-8-sig")
    jaccard = high_risk_jaccard()
    jaccard.to_csv(OUTPUT / "top10_risk_jaccard.csv", index=False, encoding="utf-8-sig")
    report = {
        "metric_rows": len(metrics),
        "median_jaccard_by_item": jaccard.groupby("item")["top10_jaccard"].median().to_dict(),
        "conditions": {
            "|".join(key): float(value)
            for key, value in metrics.groupby(["scope", "label", "filter", "split"])["average_precision"].median().items()
        },
    }
    (OUTPUT / "run_summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(summary.round(3).to_string())
    print("\nMedian top-10% Jaccard by item")
    print(jaccard.groupby("item")["top10_jaccard"].median().round(3).to_string())
    print(f"Complete: {OUTPUT}")


if __name__ == "__main__":
    main()
