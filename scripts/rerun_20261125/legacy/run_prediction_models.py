"""Train and compare agricultural price-spike prediction models.

The task is defined per commodity: predict whether the nationwide volume-
weighted price seven trading observations ahead is at least 20% above the
current price.  All features are constructed from information available at or
before the forecast origin.

Models
------
* Logistic regression
* Random forest
* Extra Trees
* Histogram gradient boosting
* NeuralProphet autoregression (optional dependency)

Time split
----------
* Training: through 2025-09-30
* Validation: 2025-10-01 through 2025-12-31
* Test: 2026-01-01 onward

The validation period is used only to choose the classification threshold for
the four sklearn classifiers.  Each classifier is then refit through
2025-12-31 and evaluated once on the 2026 test period.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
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
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT=Path(__file__).resolve().parents[3]
INPUT = ROOT / "eda" / "tables" / "national_daily.csv"
OUTPUT = ROOT / "model_results"

HORIZON = 7
SPIKE_THRESHOLD = 0.20
TRAIN_END = pd.Timestamp("2025-09-30")
VALID_END = pd.Timestamp("2025-12-31")
TEST_START = pd.Timestamp("2026-01-01")
RANDOM_SEED = 20261029

ITEMS = ["배추", "무", "양파", "대파"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--skip-neuralprophet",
        action="store_true",
        help="Run only sklearn models.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Number of NeuralProphet training epochs (default: 50).",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)


def load_data() -> pd.DataFrame:
    data = pd.read_csv(INPUT, encoding="utf-8-sig", parse_dates=["경매일자"])
    data = data[data["품목명"].isin(ITEMS)].copy()
    data = data[(data["가격_원kg"] > 0) & (data["거래물량_kg"] > 0)].copy()
    return data.sort_values(["품목명", "경매일자"]).reset_index(drop=True)


def build_item_features(item_data: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Create leakage-safe predictors and the seven-observation-ahead label."""
    frame = item_data.sort_values("경매일자").copy()
    price = frame["가격_원kg"].astype(float)
    volume = frame["거래물량_kg"].astype(float)
    markets = frame["참여시장수"].astype(float)

    # Current values are observable after the current trading day closes.
    frame["log_price"] = np.log(price)
    frame["log_volume"] = np.log1p(volume)
    frame["markets_current"] = markets

    for lag in (1, 2, 3, 7, 14, 21, 28):
        frame[f"price_lag_{lag}"] = price.shift(lag)
    for lag in (1, 3, 7, 14, 28):
        frame[f"volume_lag_{lag}"] = volume.shift(lag)
        frame[f"markets_lag_{lag}"] = markets.shift(lag)

    for span in (1, 3, 7, 14, 28):
        frame[f"price_return_{span}"] = price.pct_change(span, fill_method=None)
        frame[f"volume_change_{span}"] = volume.pct_change(span, fill_method=None)

    # Rolling windows include only observations up to the forecast origin.
    for window in (3, 7, 14, 28):
        frame[f"price_mean_{window}"] = price.rolling(window, min_periods=window).mean()
        frame[f"price_std_{window}"] = price.rolling(window, min_periods=window).std()
        frame[f"volume_mean_{window}"] = volume.rolling(window, min_periods=window).mean()
        frame[f"volume_std_{window}"] = volume.rolling(window, min_periods=window).std()
        frame[f"markets_mean_{window}"] = markets.rolling(window, min_periods=window).mean()

    frame["price_vs_mean_7"] = price / frame["price_mean_7"] - 1
    frame["price_vs_mean_28"] = price / frame["price_mean_28"] - 1
    frame["volume_vs_mean_7"] = volume / frame["volume_mean_7"] - 1
    frame["volume_vs_mean_28"] = volume / frame["volume_mean_28"] - 1

    # Calendar information known at prediction time.
    day_of_year = frame["경매일자"].dt.dayofyear
    frame["dow_sin"] = np.sin(2 * np.pi * frame["경매일자"].dt.dayofweek / 7)
    frame["dow_cos"] = np.cos(2 * np.pi * frame["경매일자"].dt.dayofweek / 7)
    frame["year_sin"] = np.sin(2 * np.pi * day_of_year / 365.25)
    frame["year_cos"] = np.cos(2 * np.pi * day_of_year / 365.25)

    frame["future_price"] = price.shift(-HORIZON)
    frame["future_date"] = frame["경매일자"].shift(-HORIZON)
    frame["future_return"] = frame["future_price"] / price - 1
    frame["spike_label"] = (frame["future_return"] >= SPIKE_THRESHOLD).astype("Int64")
    frame.loc[frame["future_price"].isna(), "spike_label"] = pd.NA

    excluded = {
        "경매일자",
        "품목명",
        "거래물량_kg",
        "거래금액_원",
        "참여시장수",
        "가격_원kg",
        "전일수익률",
        "전일물량변화율",
        "가격_7일중앙값",
        "future_price",
        "future_date",
        "future_return",
        "spike_label",
    }
    features = [column for column in frame.columns if column not in excluded]
    frame = frame.replace([np.inf, -np.inf], np.nan)
    return frame, features


def model_definitions() -> dict[str, object]:
    return {
        "LogisticRegression": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=3000,
                        random_state=RANDOM_SEED,
                    ),
                ),
            ]
        ),
        "RandomForest": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=500,
                        min_samples_leaf=5,
                        max_features="sqrt",
                        class_weight="balanced_subsample",
                        n_jobs=-1,
                        random_state=RANDOM_SEED,
                    ),
                ),
            ]
        ),
        "ExtraTrees": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    ExtraTreesClassifier(
                        n_estimators=500,
                        min_samples_leaf=4,
                        max_features="sqrt",
                        class_weight="balanced",
                        n_jobs=-1,
                        random_state=RANDOM_SEED,
                    ),
                ),
            ]
        ),
        "HistGradientBoosting": Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    HistGradientBoostingClassifier(
                        learning_rate=0.05,
                        max_iter=250,
                        max_leaf_nodes=15,
                        l2_regularization=1.0,
                        random_state=RANDOM_SEED,
                    ),
                ),
            ]
        ),
    }


def choose_threshold(y_true: np.ndarray, score: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, score)
    if thresholds.size == 0:
        return 0.5
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(
        precision[:-1] + recall[:-1], 1e-12
    )
    best = int(np.nanargmax(f1))
    return float(thresholds[best])


def calculate_metrics(
    y_true: np.ndarray,
    score: np.ndarray,
    threshold: float,
) -> dict[str, float | int]:
    prediction = (score >= threshold).astype(int)
    metrics: dict[str, float | int] = {
        "test_samples": int(len(y_true)),
        "test_spikes": int(np.sum(y_true)),
        "test_spike_rate": float(np.mean(y_true)),
        "threshold": float(threshold),
        "average_precision": float(average_precision_score(y_true, score)),
        "precision": float(precision_score(y_true, prediction, zero_division=0)),
        "recall": float(recall_score(y_true, prediction, zero_division=0)),
        "f1": float(f1_score(y_true, prediction, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, prediction)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, prediction)),
    }
    metrics["roc_auc"] = (
        float(roc_auc_score(y_true, score)) if np.unique(y_true).size == 2 else math.nan
    )
    return metrics


def positive_class_weights(y: np.ndarray) -> np.ndarray:
    positives = max(int(np.sum(y == 1)), 1)
    negatives = max(int(np.sum(y == 0)), 1)
    return np.where(y == 1, negatives / positives, 1.0)


def run_sklearn_models(
    item: str,
    frame: pd.DataFrame,
    features: list[str],
) -> tuple[list[dict], list[pd.DataFrame]]:
    usable = frame.dropna(subset=["spike_label"]).copy()
    # Purge origins whose t+HORIZON label crosses a split boundary.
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
    test = usable[usable["경매일자"] >= TEST_START]

    if min(len(train), len(valid), len(test)) == 0:
        raise RuntimeError(f"Empty time split for {item}")

    results: list[dict] = []
    predictions: list[pd.DataFrame] = []
    for model_name, estimator in model_definitions().items():
        selection_model = clone(estimator)
        fit_kwargs = {}
        if model_name == "HistGradientBoosting":
            fit_kwargs["model__sample_weight"] = positive_class_weights(
                train["spike_label"].astype(int).to_numpy()
            )
        selection_model.fit(
            train[features], train["spike_label"].astype(int), **fit_kwargs
        )
        valid_score = selection_model.predict_proba(valid[features])[:, 1]
        threshold = choose_threshold(
            valid["spike_label"].astype(int).to_numpy(), valid_score
        )

        final_model = clone(estimator)
        final_fit_kwargs = {}
        if model_name == "HistGradientBoosting":
            final_fit_kwargs["model__sample_weight"] = positive_class_weights(
                train_valid["spike_label"].astype(int).to_numpy()
            )
        final_model.fit(
            train_valid[features],
            train_valid["spike_label"].astype(int),
            **final_fit_kwargs,
        )
        test_score = final_model.predict_proba(test[features])[:, 1]
        item_metrics = calculate_metrics(
            test["spike_label"].astype(int).to_numpy(), test_score, threshold
        )
        item_metrics.update({"item": item, "model": model_name})
        results.append(item_metrics)

        predictions.append(
            pd.DataFrame(
                {
                    "date": test["경매일자"].to_numpy(),
                    "item": item,
                    "model": model_name,
                    "current_price": test["가격_원kg"].to_numpy(),
                    "future_price": test["future_price"].to_numpy(),
                    "future_return": test["future_return"].to_numpy(),
                    "actual": test["spike_label"].astype(int).to_numpy(),
                    "score": test_score,
                    "threshold": threshold,
                    "predicted": (test_score >= threshold).astype(int),
                }
            )
        )
    return results, predictions


def run_neuralprophet(
    item: str,
    frame: pd.DataFrame,
    epochs: int,
) -> tuple[dict, pd.DataFrame]:
    """Fit an autoregressive NeuralProphet model and score rolling origins."""
    try:
        from neuralprophet import NeuralProphet, set_log_level
    except ImportError as exc:
        raise RuntimeError(
            "NeuralProphet is not installed. Use --skip-neuralprophet or install "
            "neuralprophet==0.9.0."
        ) from exc

    set_log_level("ERROR")
    series = frame.sort_values("경매일자").reset_index(drop=True).copy()
    # Each synthetic day represents one observed trading day.  This makes a
    # seven-step forecast consistent with the project's seven-trading-day label.
    synthetic_start = pd.Timestamp("2000-01-01")
    series["ds"] = synthetic_start + pd.to_timedelta(np.arange(len(series)), unit="D")
    series["y"] = series["가격_원kg"].astype(float)

    training = series[series["경매일자"] <= VALID_END][["ds", "y"]].copy()
    model = NeuralProphet(
        n_lags=28,
        n_forecasts=HORIZON,
        yearly_seasonality=False,
        weekly_seasonality=False,
        daily_seasonality=False,
        epochs=epochs,
        batch_size=64,
        learning_rate=0.01,
        collect_metrics=False,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(training, freq="D")
        forecast = model.predict(series[["ds", "y"]])

    if "yhat7" not in forecast.columns:
        raise RuntimeError(f"NeuralProphet output lacks yhat7 for {item}")

    # yhat7 at target row j was made from the origin j-7.  Move it back to the
    # corresponding origin so it can be compared with the current price there.
    series["predicted_future_price"] = forecast["yhat7"].shift(-HORIZON).to_numpy()
    series["score"] = series["predicted_future_price"] / series["가격_원kg"] - 1
    test = series[
        (series["경매일자"] >= TEST_START)
        & series["spike_label"].notna()
        & series["score"].notna()
    ].copy()
    y_true = test["spike_label"].astype(int).to_numpy()
    score = test["score"].to_numpy()
    metrics = calculate_metrics(y_true, score, SPIKE_THRESHOLD)
    metrics.update(
        {
            "item": item,
            "model": "NeuralProphet",
            "price_mae": float(
                np.mean(np.abs(test["predicted_future_price"] - test["future_price"]))
            ),
            "price_mape": float(
                np.mean(
                    np.abs(test["predicted_future_price"] - test["future_price"])
                    / test["future_price"]
                )
            ),
        }
    )
    prediction = pd.DataFrame(
        {
            "date": test["경매일자"].to_numpy(),
            "item": item,
            "model": "NeuralProphet",
            "current_price": test["가격_원kg"].to_numpy(),
            "future_price": test["future_price"].to_numpy(),
            "predicted_future_price": test["predicted_future_price"].to_numpy(),
            "future_return": test["future_return"].to_numpy(),
            "actual": y_true,
            "score": score,
            "threshold": SPIKE_THRESHOLD,
            "predicted": (score >= SPIKE_THRESHOLD).astype(int),
        }
    )
    return metrics, prediction


def create_summary(results: pd.DataFrame) -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    ranked = results.sort_values(["item", "average_precision"], ascending=[True, False])
    ranked.to_csv(OUTPUT / "model_metrics.csv", index=False, encoding="utf-8-sig")

    comparison = (
        results.groupby("model", as_index=False)
        .agg(
            mean_average_precision=("average_precision", "mean"),
            mean_recall=("recall", "mean"),
            mean_precision=("precision", "mean"),
            mean_f1=("f1", "mean"),
            mean_balanced_accuracy=("balanced_accuracy", "mean"),
        )
        .sort_values("mean_average_precision", ascending=False)
    )
    comparison.to_csv(
        OUTPUT / "model_comparison.csv", index=False, encoding="utf-8-sig"
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    plot_data = comparison.sort_values("mean_average_precision")
    axes[0].barh(plot_data["model"], plot_data["mean_average_precision"])
    axes[0].set_title("Mean test AUPRC across four items")
    axes[0].set_xlabel("AUPRC")
    axes[0].grid(axis="x", alpha=0.25)
    axes[1].barh(plot_data["model"], plot_data["mean_recall"])
    axes[1].set_title("Mean test recall across four items")
    axes[1].set_xlabel("Recall")
    axes[1].grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUTPUT / "model_comparison.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    lines = [
        "# 농산물 가격 급등 예측 모델 결과",
        "",
        "## 실험 설정",
        "",
        "- 정답: 현재보다 7거래일 뒤 전국 물량가중 가격이 20% 이상 높은 경우",
        "- 학습: 2025-09-30까지",
        "- 검증: 2025-10-01~2025-12-31",
        "- 시험: 2026-01-01 이후",
        "- 품목별로 별도 모델을 학습",
        "- 머신러닝 분류 임계값은 검증 구간의 F1이 가장 큰 값으로 선택",
        "- NeuralProphet은 7거래일 뒤 가격을 예측한 뒤 20% 기준을 적용",
        "",
        "## 모델 평균 결과",
        "",
        "```text",
        comparison.to_string(index=False, float_format=lambda value: f"{value:.3f}"),
        "```",
        "",
        "## 품목별 결과",
        "",
        "```text",
        ranked[
            [
                "item",
                "model",
                "test_samples",
                "test_spike_rate",
                "average_precision",
                "precision",
                "recall",
                "f1",
                "balanced_accuracy",
            ]
        ].to_string(index=False, float_format=lambda value: f"{value:.3f}"),
        "```",
        "",
        "## 해석 시 주의",
        "",
        "- 시험 기간이 약 6개월이므로 장기 일반화 성능으로 해석하지 않는다.",
        "- NeuralProphet은 가격을 예측한 뒤 급등으로 변환하고, 나머지 모델은 급등 여부를 직접 분류하므로 목적함수가 다르다.",
        "- 현재 결과에는 날씨, 생산량, 수입량 등 외생변수가 포함되지 않았다.",
    ]
    (OUTPUT / "model_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    set_seed(RANDOM_SEED)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    data = load_data()

    all_results: list[dict] = []
    all_predictions: list[pd.DataFrame] = []
    feature_manifest: dict[str, list[str]] = {}

    for item in ITEMS:
        print(f"[sklearn] {item}", flush=True)
        item_frame, features = build_item_features(data[data["품목명"] == item])
        feature_manifest[item] = features
        results, predictions = run_sklearn_models(item, item_frame, features)
        all_results.extend(results)
        all_predictions.extend(predictions)

        if not args.skip_neuralprophet:
            print(f"[NeuralProphet] {item}", flush=True)
            result, prediction = run_neuralprophet(item, item_frame, args.epochs)
            all_results.append(result)
            all_predictions.append(prediction)

    result_frame = pd.DataFrame(all_results)
    prediction_frame = pd.concat(all_predictions, ignore_index=True)
    prediction_frame.to_csv(
        OUTPUT / "test_predictions.csv", index=False, encoding="utf-8-sig"
    )
    (OUTPUT / "feature_manifest.json").write_text(
        json.dumps(feature_manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    create_summary(result_frame)
    print(f"Modeling complete: {OUTPUT}")
    print(
        result_frame.groupby("model")[["average_precision", "recall", "f1"]]
        .mean()
        .sort_values("average_precision", ascending=False)
        .to_string()
    )


if __name__ == "__main__":
    main()



