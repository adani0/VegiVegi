"""Direct NeuralProphet forecasts for the frozen exact-seven-calendar-day price task."""
import argparse
import hashlib
from importlib.metadata import version
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from neuralprophet import NeuralProphet, set_log_level, set_random_seed
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/at_four_crop_exact7_weather_diffs_v01/national_exact7_weather_diffs_2016_2026.csv.gz"
ORIGINAL = ROOT / "data/at_four_crop_exact7_weather_fixed_v01/manifest.json"
REFERENCE = ROOT / "model_results/four_crop_exact7_frozen_paper_v01/fixed_2026_predictions.csv"
DATE = "경매일자"
PRICE = "가격_원kg"
KEYS = ["item", DATE, "resolved_at"]
CROPS = ("배추", "무", "양파", "대파")
DIFFS = [f"price_diff_obs{lag}" for lag in (1, 3, 5, 7)]
CUTOFF = pd.Timestamp("2026-01-01")
LAST_TEST = pd.Timestamp("2026-11-24")
HISTORY = 28
SEED = 20261204
BATCH_SIZE = 128
LEARNING_RATE = 0.01


def eligible_rows(path, weather):
    fields = ["item", DATE, PRICE, "target_date", "target_price", *DIFFS, *weather]
    frame = pd.read_csv(path, usecols=fields, parse_dates=[DATE, "target_date"], float_precision="round_trip")
    frame = frame.sort_values(["item", DATE], ignore_index=True).rename(
        columns={"target_date": "resolved_at", PRICE: "origin_price", "target_price": "actual_price"}
    )
    assert not frame.duplicated(["item", DATE]).any()
    assert (frame.resolved_at - frame[DATE]).eq(pd.Timedelta(days=7)).all()
    for lag, field in zip((1, 3, 5, 7), DIFFS, strict=True):
        np.testing.assert_allclose(
            frame[field], frame.groupby("item").origin_price.diff(lag), atol=1e-9, rtol=0, equal_nan=True
        )
    eligible = frame.loc[frame.groupby("item").cumcount().ge(HISTORY) & frame.actual_price.notna()].copy()
    assert len(eligible) == 13171
    assert np.isfinite(eligible[["origin_price", "actual_price", *DIFFS, *weather]]).all().all()
    assert eligible[["origin_price", "actual_price"]].gt(0).all().all()
    return eligible.assign(
        log_origin_price=np.log(eligible.origin_price),
        y=np.log(eligible.actual_price / eligible.origin_price),
    )


def fit_predict(train, test, features, epochs):
    set_random_seed(SEED)
    model = NeuralProphet(
        growth="off",
        yearly_seasonality=6,
        weekly_seasonality=3,
        daily_seasonality=False,
        future_regressors_model="shared_neural_nets",
        future_regressors_d_hidden=16,
        future_regressors_num_hidden_layers=2,
        n_lags=0,
        n_forecasts=1,
        loss_func="L1",
        newer_samples_weight=1.0,
        learning_rate=LEARNING_RATE,
        epochs=epochs,
        batch_size=BATCH_SIZE,
        collect_metrics=False,
        impute_missing=False,
        accelerator="cpu",
        trainer_config={"enable_model_summary": False, "enable_progress_bar": False, "logger": False},
    )
    for field in features:
        model.add_future_regressor(field, normalize="standardize")
    assert list(model.config_regressors.regressors) == features and model.max_lags == 0
    history = train[[DATE, "y", *features]].rename(columns={DATE: "ds"})
    # This one-step regression is indexed by the forecast issue date. Its outcome
    # represents a seven-day change, so all regressors are already observed.
    query = test[[DATE, *features]].rename(columns={DATE: "ds"}).assign(y=0.0)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=FutureWarning, module=r"neuralprophet\.")
        warnings.filterwarnings("ignore", message=r"You called .* but have no logger configured\.")
        warnings.filterwarnings("ignore", message=r"Trying to infer the .* from an ambiguous collection\.")
        model.fit(history, freq="D", minimal=True, progress=None, checkpointing=False, num_workers=0)
        forecast = model.predict(query, decompose=False, auto_extend=False).set_index("ds")
        probe = query.assign(y=np.linspace(-5, 5, len(query)))
        altered = model.predict(probe, decompose=False, auto_extend=False).set_index("ds")
    assert len(forecast) == len(query) and forecast.index.is_unique
    pd.testing.assert_index_equal(altered.index, forecast.index)
    np.testing.assert_allclose(altered.yhat1, forecast.yhat1, atol=1e-7, rtol=0)
    predicted_log_ratio = forecast.yhat1.reindex(query.ds).to_numpy()
    estimates = test.origin_price.to_numpy() * np.exp(predicted_log_ratio)
    assert np.isfinite(estimates).all() and (estimates > 0).all()
    return estimates


def summarize(predictions, model):
    records = []
    for label, frame in [("전체", predictions), *predictions.groupby("item")]:
        error = frame[model] - frame.actual_price
        records.append({
            "model": model, "item": label, "n": len(frame), "mae": error.abs().mean(),
            "rmse": np.sqrt(error.pow(2).mean()), "bias": error.mean(),
        })
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--paired-control", action="store_true")
    args = parser.parse_args()
    set_log_level("ERROR")
    torch.set_num_threads(2)
    weather = json.loads(ORIGINAL.read_text(encoding="utf-8"))["weather_columns_for_common_point_forecast"]
    base = ["log_origin_price", *weather]
    data = eligible_rows(args.data, weather)
    train = data.loc[data.resolved_at.lt(CUTOFF)]
    test = data.loc[data[DATE].between(CUTOFF, LAST_TEST)]
    assert len(train) == 12048 and len(test) == 1099
    reference = pd.read_csv(REFERENCE, parse_dates=[DATE, "resolved_at"], float_precision="round_trip")
    reference = reference.sort_values(KEYS, ignore_index=True)
    book = test[[*KEYS, "actual_price", "origin_price"]].sort_values(KEYS, ignore_index=True)
    pd.testing.assert_frame_equal(book[KEYS], reference[KEYS])
    np.testing.assert_allclose(book.actual_price, reference.actual_price, atol=1e-9, rtol=0)
    np.testing.assert_allclose(book.origin_price, reference.origin_price, atol=1e-9, rtol=0)
    args.out.mkdir(parents=True, exist_ok=True)
    if any(args.out.iterdir()):
        raise FileExistsError(f"Output directory already contains files: {args.out}")

    metrics = []
    fits = []
    variants = [("neuralprophet", [*base, *DIFFS])]
    if args.paired_control:
        variants.append(("neuralprophet_no_new_diffs", base))
    for model, features in variants:
        columns = [*KEYS, "actual_price", "origin_price", model]
        parts = []
        for crop in CROPS:
            start = time.perf_counter()
            history = train.loc[train.item.eq(crop)]
            query = test.loc[test.item.eq(crop)]
            assert history.resolved_at.max() < query[DATE].min()
            estimate = fit_predict(history, query, features, args.epochs)
            parts.append(query.assign(**{model: estimate})[columns])
            fits.append({
                "variant": model, "crop": crop, "train_rows": len(history), "test_rows": len(query),
                "earliest_training_issue": str(history[DATE].min().date()),
                "latest_training_price_date": str(history.resolved_at.max().date()),
                "seconds": time.perf_counter() - start,
            })
            print(f"{model} {crop}: train={len(history)}, test={len(query)}, "
                  f"seconds={fits[-1]['seconds']:.1f}", flush=True)
        current = pd.concat(parts).sort_values(KEYS, ignore_index=True)
        pd.testing.assert_frame_equal(current[KEYS], book[KEYS])
        name = "predictions.csv" if model == "neuralprophet" else "no_new_diffs_predictions.csv"
        current.to_csv(args.out / name, index=False, encoding="utf-8-sig")
        metrics.extend(summarize(current, model))
        pd.DataFrame(metrics).to_csv(args.out / "metrics.csv", index=False, encoding="utf-8-sig")
        (args.out / "protocol.json").write_text(json.dumps({
            "source": str(args.data.resolve().relative_to(ROOT)),
            "source_sha256": hashlib.sha256(args.data.read_bytes()).hexdigest(),
            "versions": {name: version(name) for name in ("neuralprophet", "torch", "pandas", "numpy")},
            "training_scope": "one fit per crop; fixed parameters for the full 2026 test",
            "train_policy": "28-row observed history; observed target with target date strictly before 2026-01-01",
            "target": "exact seven calendar days ahead, log(target_price / origin_price)",
            "inference": "real issue date and contemporaneous regressors only; placeholder target invariance checked",
            "weather": "fixed shipment-weighted summaries ending three calendar days before issue",
            "growth": "off for log change", "yearly_fourier_order": 6, "weekly_fourier_order": 3,
            "future_regressors_model": "shared neural network, two hidden layers, width 16",
            "n_lags": 0, "n_forecasts_on_issue_index": 1, "loss": "L1 on normalized log change",
            "epochs": args.epochs, "seed": SEED, "batch_size": BATCH_SIZE, "learning_rate": LEARNING_RATE,
            "inputs_by_variant": dict(variants), "test_first_issue": "2026-01-01",
            "test_last_issue": "2026-11-24", "fits": fits,
        }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(pd.DataFrame(metrics).round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
