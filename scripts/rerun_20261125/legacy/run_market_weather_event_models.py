"""Compare market-level spike-event classifiers with weather and imports.

Each commodity is modeled separately while pooling its wholesale markets. The
label is one when a market's price seven observed trading days ahead is at
least 20% above the current price. Weather features use only t-3 through t-1.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT=Path(__file__).resolve().parents[3]
IMPORT_INPUT = ROOT / "data" / "processed" / "target_items_daily_market_weather_imports.csv"
WEATHER_INPUT = ROOT / "data" / "processed" / "target_items_daily_market_weather.csv"
OUTPUT = ROOT / "model_results" / "market_weather_events"

ITEMS = ["배추", "무", "양파", "대파"]
HORIZON = 7
SPIKE_THRESHOLD = 0.20
TRAIN_END = pd.Timestamp("2025-09-30")
VALID_END = pd.Timestamp("2025-12-31")
TEST_START = pd.Timestamp("2026-01-01")
SEED = 20261029
WEATHER_FEATURES = ["강수량_직전3일합_mm", "가뭄지표_직전3일_z"]
IMPORT_FEATURES = [
    "수입중량_kg",
    "수입금액_USD",
    "수입없음_여부",
    "수입단가_USDkg",
    "수입량_전월대비변화율",
    "수입량_최근3개월평균_kg",
]


def load_data() -> pd.DataFrame:
    source = IMPORT_INPUT if IMPORT_INPUT.exists() else WEATHER_INPUT
    data = pd.read_csv(source, encoding="utf-8-sig", parse_dates=["경매일자"])
    data = data[(data["가격_원kg"] > 0) & (data["거래물량_kg"] > 0)].copy()
    return data.sort_values(["품목명", "도매시장코드", "경매일자"])


def build_features(item_data: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    groups = []
    for market_code, market in item_data.groupby("도매시장코드", sort=False):
        frame = market.sort_values("경매일자").copy()
        price = frame["가격_원kg"].astype(float)
        volume = frame["거래물량_kg"].astype(float)
        frame["market_code_numeric"] = float(market_code)
        frame["log_price"] = np.log(price)
        frame["log_volume"] = np.log1p(volume)
        for lag in (1, 2, 3, 7, 14, 21, 28):
            frame[f"price_lag_{lag}"] = price.shift(lag)
        for lag in (1, 3, 7, 14, 28):
            frame[f"volume_lag_{lag}"] = volume.shift(lag)
        for span in (1, 3, 7, 14, 28):
            frame[f"price_return_{span}"] = price.pct_change(span, fill_method=None)
            frame[f"volume_change_{span}"] = volume.pct_change(span, fill_method=None)
        for window in (3, 7, 14, 28):
            frame[f"price_mean_{window}"] = price.rolling(window, min_periods=window).mean()
            frame[f"price_std_{window}"] = price.rolling(window, min_periods=window).std()
            frame[f"volume_mean_{window}"] = volume.rolling(window, min_periods=window).mean()
            frame[f"volume_std_{window}"] = volume.rolling(window, min_periods=window).std()
        frame["price_vs_mean_7"] = price / frame["price_mean_7"] - 1
        frame["price_vs_mean_28"] = price / frame["price_mean_28"] - 1
        frame["volume_vs_mean_7"] = volume / frame["volume_mean_7"] - 1
        frame["future_price"] = price.shift(-HORIZON)
        frame["future_date"] = frame["경매일자"].shift(-HORIZON)
        frame["future_return"] = frame["future_price"] / price - 1
        frame["spike_label"] = (frame["future_return"] >= SPIKE_THRESHOLD).astype("Int64")
        frame.loc[frame["future_price"].isna(), "spike_label"] = pd.NA
        groups.append(frame)

    data = pd.concat(groups, ignore_index=True)
    day_of_year = data["경매일자"].dt.dayofyear
    data["dow_sin"] = np.sin(2 * np.pi * data["경매일자"].dt.dayofweek / 7)
    data["dow_cos"] = np.cos(2 * np.pi * data["경매일자"].dt.dayofweek / 7)
    data["year_sin"] = np.sin(2 * np.pi * day_of_year / 365.25)
    data["year_cos"] = np.cos(2 * np.pi * day_of_year / 365.25)
    data = data.replace([np.inf, -np.inf], np.nan)

    excluded = {
        "경매일자",
        "도매시장코드",
        "도매시장명",
        "품목명",
        "거래물량_kg",
        "거래금액_원",
        "가격_원kg",
        "weather_city",
        "latitude",
        "longitude",
        "precipitation_sum_mm",
        "soil_moisture_0_7cm",
        "토양수분_직전3일평균",
        "통계기준월",
        "수입통계_가용일",
        "future_price",
        "future_date",
        "future_return",
        "spike_label",
    }
    all_features = [column for column in data.columns if column not in excluded]
    external_features = set(WEATHER_FEATURES + IMPORT_FEATURES)
    baseline_features = [column for column in all_features if column not in external_features]
    return data, baseline_features


def models() -> dict[str, Pipeline]:
    return {
        "LogisticRegression": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
                ("model", LogisticRegression(class_weight="balanced", max_iter=3000, random_state=SEED)),
            ]
        ),
        "RandomForest": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("model", RandomForestClassifier(n_estimators=300, min_samples_leaf=5, class_weight="balanced_subsample", n_jobs=-1, random_state=SEED)),
            ]
        ),
        "ExtraTrees": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("model", ExtraTreesClassifier(n_estimators=300, min_samples_leaf=4, class_weight="balanced", n_jobs=-1, random_state=SEED)),
            ]
        ),
        "HistGradientBoosting": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("model", HistGradientBoostingClassifier(learning_rate=0.05, max_iter=250, max_leaf_nodes=15, l2_regularization=1.0, random_state=SEED)),
            ]
        ),
    }


def class_weights(y: np.ndarray) -> np.ndarray:
    positives = max(int((y == 1).sum()), 1)
    negatives = max(int((y == 0).sum()), 1)
    return np.where(y == 1, negatives / positives, 1.0)


def choose_threshold(y: np.ndarray, score: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y, score)
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    return float(thresholds[int(np.nanargmax(f1))]) if len(thresholds) else 0.5


def event_metrics(test: pd.DataFrame, predicted: np.ndarray) -> dict[str, float | int]:
    evaluated = test[["도매시장코드", "경매일자", "spike_label"]].copy()
    evaluated["predicted"] = predicted
    actual_events = detected_events = alert_events = true_alert_events = 0
    for _, market in evaluated.groupby("도매시장코드"):
        market = market.sort_values("경매일자")
        actual = market["spike_label"].astype(int).to_numpy()
        pred = market["predicted"].astype(int).to_numpy()
        actual_start = (actual == 1) & np.r_[True, actual[:-1] == 0]
        pred_start = (pred == 1) & np.r_[True, pred[:-1] == 0]
        actual_ids = np.cumsum(actual_start) * actual
        pred_ids = np.cumsum(pred_start) * pred
        for event_id in np.unique(actual_ids[actual_ids > 0]):
            actual_events += 1
            if pred[actual_ids == event_id].any():
                detected_events += 1
        for alert_id in np.unique(pred_ids[pred_ids > 0]):
            alert_events += 1
            if actual[pred_ids == alert_id].any():
                true_alert_events += 1
    return {
        "actual_event_count": actual_events,
        "detected_event_count": detected_events,
        "event_recall": detected_events / actual_events if actual_events else np.nan,
        "alert_event_count": alert_events,
        "true_alert_event_count": true_alert_events,
        "event_precision": true_alert_events / alert_events if alert_events else np.nan,
        "false_alert_event_count": alert_events - true_alert_events,
    }


def evaluate_configuration(
    item: str,
    data: pd.DataFrame,
    feature_set: str,
    features: list[str],
) -> tuple[list[dict], list[pd.DataFrame]]:
    usable = data.dropna(subset=["spike_label"]).copy()
    # Purge origins whose labels use prices beyond the corresponding split
    # boundary. Without this condition, boundary labels see the next split.
    train = usable[
        (usable["경매일자"] <= TRAIN_END)
        & (usable["future_date"] <= TRAIN_END)
    ]
    valid = usable[
        (usable["경매일자"] > TRAIN_END)
        & (usable["경매일자"] <= VALID_END)
        & (usable["future_date"] <= VALID_END)
    ]
    train_valid = usable[
        (usable["경매일자"] <= VALID_END)
        & (usable["future_date"] <= VALID_END)
    ]
    test = usable[usable["경매일자"] >= TEST_START].copy()
    output_metrics = []
    output_predictions = []

    for model_name, estimator in models().items():
        selection = clone(estimator)
        kwargs = {}
        if model_name == "HistGradientBoosting":
            kwargs["model__sample_weight"] = class_weights(train["spike_label"].astype(int).to_numpy())
        selection.fit(train[features], train["spike_label"].astype(int), **kwargs)
        threshold = choose_threshold(
            valid["spike_label"].astype(int).to_numpy(),
            selection.predict_proba(valid[features])[:, 1],
        )

        final = clone(estimator)
        kwargs = {}
        if model_name == "HistGradientBoosting":
            kwargs["model__sample_weight"] = class_weights(train_valid["spike_label"].astype(int).to_numpy())
        final.fit(train_valid[features], train_valid["spike_label"].astype(int), **kwargs)
        score = final.predict_proba(test[features])[:, 1]
        predicted = (score >= threshold).astype(int)
        actual = test["spike_label"].astype(int).to_numpy()
        metrics = {
            "item": item,
            "feature_set": feature_set,
            "model": model_name,
            "test_samples": len(test),
            "test_spikes": int(actual.sum()),
            "test_spike_rate": float(actual.mean()),
            "threshold": threshold,
            "average_precision": average_precision_score(actual, score),
            "precision": precision_score(actual, predicted, zero_division=0),
            "recall": recall_score(actual, predicted, zero_division=0),
            "f1": f1_score(actual, predicted, zero_division=0),
            "accuracy": accuracy_score(actual, predicted),
            "balanced_accuracy": balanced_accuracy_score(actual, predicted),
            **event_metrics(test, predicted),
        }
        output_metrics.append(metrics)
        output_predictions.append(
            pd.DataFrame(
                {
                    "date": test["경매일자"].to_numpy(),
                    "market_code": test["도매시장코드"].to_numpy(),
                    "market_name": test["도매시장명"].to_numpy(),
                    "item": item,
                    "feature_set": feature_set,
                    "model": model_name,
                    "actual": actual,
                    "score": score,
                    "threshold": threshold,
                    "predicted": predicted,
                }
            )
        )
    return output_metrics, output_predictions


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    raw = load_data()
    all_metrics = []
    all_predictions = []
    feature_manifest = {}

    for item in ITEMS:
        print(f"[{item}] feature generation", flush=True)
        frame, baseline_features = build_features(raw[raw["품목명"] == item])
        configurations = {
            "baseline": baseline_features,
            "weather": baseline_features + WEATHER_FEATURES,
        }
        if all(column in frame.columns for column in IMPORT_FEATURES):
            configurations["imports"] = baseline_features + IMPORT_FEATURES
            configurations["weather_imports"] = baseline_features + WEATHER_FEATURES + IMPORT_FEATURES
        feature_manifest[item] = configurations
        for feature_set, features in configurations.items():
            print(f"[{item}] {feature_set}", flush=True)
            metrics, predictions = evaluate_configuration(item, frame, feature_set, features)
            all_metrics.extend(metrics)
            all_predictions.extend(predictions)

    metrics = pd.DataFrame(all_metrics)
    predictions = pd.concat(all_predictions, ignore_index=True)
    metrics.to_csv(OUTPUT / "market_weather_metrics.csv", index=False, encoding="utf-8-sig")
    predictions.to_csv(OUTPUT / "market_weather_predictions.csv", index=False, encoding="utf-8-sig")
    (OUTPUT / "feature_manifest.json").write_text(
        json.dumps(feature_manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    comparison = (
        metrics.groupby(["feature_set", "model"])[
            ["average_precision", "recall", "f1", "accuracy", "event_recall", "event_precision"]
        ]
        .mean()
        .reset_index()
    )
    comparison.to_csv(OUTPUT / "weather_effect_summary.csv", index=False, encoding="utf-8-sig")
    print(comparison.round(3).to_string(index=False))
    print(f"Complete: {OUTPUT}")


if __name__ == "__main__":
    main()



