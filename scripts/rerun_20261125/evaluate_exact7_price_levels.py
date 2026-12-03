"""Compare direct 7-calendar-day price forecasts on the paper's evaluation dates."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from importlib.metadata import version
import json
import multiprocessing
from pathlib import Path

from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch

from core import sha
from four_crop_weather_multiyear import DATE, KEYS, LAST, REGIONS, WEATHER, base, fno, lgb, prepare


REFERENCE = base.ROOT / "model_results" / "four_crop_weather_multiyear_v01"
KEY_COLUMNS = KEYS + ["resolved_at", "spike_label", "run_id"]
EVALUATION_STARTS = pd.date_range("2022-01-01", "2026-10-01", freq="QS")
MARKET = ["log_current_price", *lgb.FEATURES]
PRICE_MODELS = ("carry", "ridge_market", "lightgbm_market", "lightgbm_weather",
                "catboost_market", "catboost_weather")
FNO_MODELS = ("fno_market", "fno_weather")


def direct_models():
    return {
        "ridge": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=10.0)),
        "lightgbm": LGBMRegressor(
            objective="quantile", alpha=0.5, n_estimators=220, num_leaves=9,
            min_child_samples=30, learning_rate=0.035, reg_lambda=1.0,
            n_jobs=1, verbosity=-1, random_state=52, deterministic=True, force_col_wise=True,
        ),
        "catboost": CatBoostRegressor(
            loss_function="MAE", iterations=240, depth=5, learning_rate=0.04,
            l2_leaf_reg=4.0, random_seed=52, thread_count=1, verbose=False, allow_writing_files=False,
        ),
    }


@threadpool_limits.wrap(limits=2)
def compare(crop, *, fields, include_fno):
    torch.set_num_threads(2)
    rows, market_seq, weather_seq = prepare(crop, fields)
    rows["log_current_price"] = np.log(rows.origin_price)
    rows["log_endpoint_price"] = rows["log_current_price"] + rows.y_current
    rows["actual_price"] = np.exp(rows.log_endpoint_price)
    assert not rows.duplicated(KEYS).any()
    assert (rows.resolved_at - rows[DATE]).eq(pd.Timedelta(days=7)).all()
    reference = pd.read_csv(
        REFERENCE / crop / "evaluation_predictions.csv",
        parse_dates=[DATE, "resolved_at"], float_precision="round_trip",
    )
    eligible = rows.loc[rows[DATE].ge(EVALUATION_STARTS[0]), KEY_COLUMNS]
    pd.testing.assert_frame_equal(eligible.reset_index(drop=True), reference[KEY_COLUMNS])
    reference = reference.set_index(DATE)

    predictions, audit = [], []
    for start in EVALUATION_STARTS:
        train = rows.loc[rows.resolved_at.lt(start)]
        test = rows.loc[rows[DATE].ge(start) & rows[DATE].lt(start + pd.DateOffset(months=3))]
        assert train.resolved_at.max() < test[DATE].min()
        block = test[KEY_COLUMNS + ["origin_price", "actual_price"]].copy()
        block["carry"] = block.origin_price
        for arm, cols in (("market", MARKET), ("weather", MARKET + fields)):
            for name, model in direct_models().items():
                if arm == "weather" and name == "ridge":
                    continue
                model.fit(train[cols], train.log_endpoint_price)
                block[f"{name}_{arm}"] = np.exp(model.predict(test[cols]))
        record = {
            "item": crop, "quarter": start, "training_rows": len(train), "test_rows": len(test),
            "last_training_target": train.resolved_at.max(), "first_test": test[DATE].min(),
        }
        if include_fno:
            for arm, sequence in (("market", market_seq), ("weather", weather_seq)):
                train_seq, test_seq = fno.normalized(sequence, train.row_id, test.row_id)
                risk, quantiles = fno.fit(
                    train_seq, test_seq, train.y_current.to_numpy(),
                    test.current_cut.to_numpy(), "quantile", return_quantiles=True,
                )
                median = np.flatnonzero(np.isclose(lgb.QUANTILES, 0.5)).item()
                block[f"fno_{arm}"] = block.origin_price * np.exp(quantiles[:, median])
                block[f"fno_tail_{arm}"] = risk
                locked_risk = reference.loc[test[DATE], f"fno_{arm}"].to_numpy()
                record[f"max_archived_risk_diff_{arm}"] = np.max(np.abs(risk - locked_risk))
        predictions.append(block)
        audit.append(record)
        if start.quarter == 4:
            print(f"{crop} {start.year}: {sum(map(len, predictions))} evaluated price dates", flush=True)
    result = pd.concat(predictions, ignore_index=True)
    models = PRICE_MODELS + FNO_MODELS if include_fno else PRICE_MODELS
    assert np.isfinite(result[list(models)].to_numpy()).all()
    assert result[list(models)].gt(0).all().all()
    return result, pd.DataFrame(audit)


def score(sample, model, **labels):
    actual = sample.actual_price.to_numpy()
    prediction = sample[model].to_numpy()
    current = sample.origin_price.to_numpy()
    error = prediction - actual
    relative_error = np.abs(error) / actual
    return {
        **labels, "model": model, "n": len(sample),
        "mae": np.mean(np.abs(error)), "rmse": np.sqrt(np.mean(error**2)),
        "mape_pct": 100 * np.mean(relative_error), "bias": np.mean(error),
        "within_10_pct": 100 * np.mean(relative_error <= .1),
        "underpredicted_pct": 100 * np.mean(error < 0),
        "point_growth_at_least_20_n": np.sum(prediction >= 1.20 * current),
    }


def evaluate(part, crops, models):
    scores, annual = [], []
    for crop in crops:
        rows = part.loc[part.item.eq(crop)]
        populations = {
            "all": rows,
            "spike": rows.loc[rows.spike_label.eq(1)],
            "non_spike": rows.loc[rows.spike_label.eq(0)],
        }
        for model in models:
            scores.extend(score(subset, model, item=crop, population=group)
                          for group, subset in populations.items())
            annual.extend(score(subset, model, item=crop, year=year)
                          for year, subset in rows.groupby(rows[DATE].dt.year))
    return pd.DataFrame(scores), pd.DataFrame(annual)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--include-fno", action="store_true")
    args = parser.parse_args()
    config = json.loads((REFERENCE / "protocol.json").read_text(encoding="utf-8"))
    weather_file = WEATHER / "origin_weather.csv"
    for source, key in ((weather_file, "weather_sha"), (fno.SOURCE, "reference_data_sha"),
                        (base.OFFICIAL, "endpoint_price_sha")):
        if sha(source) != config[key]:
            raise ValueError(f"The paper input has changed: {source}")
    args.out.mkdir(parents=True, exist_ok=False)
    crops = tuple(REGIONS)
    models = PRICE_MODELS + FNO_MODELS if args.include_fno else PRICE_MODELS
    protocol = {
        "target": "natural log of national volume-weighted price exactly 7 calendar days ahead",
        "cutoffs": "expanding quarterly, train only on outcomes before start of prediction quarter",
        "training_start": config["train_start"],
        "evaluation_range": ["2022-01-01", str(LAST.date())],
        "known_spike_definition": config["target"],
        "weather_fields": config["fields"], "observed_weather_through": "day before issue date",
        "models": models, "persistence": "last observed price on issue date",
        "fno_if_included": "existing 11-quantile log-return model, back-transformed median",
        "fno_tail_if_included": "same-fit score interpolated at the 20% log-return cutoff",
        "matched_price_data_sha": [config[key] for key in ("reference_data_sha", "endpoint_price_sha", "weather_sha")],
        "software": {name: version(name) for name in ("lightgbm", "catboost", "scikit-learn", "torch")},
    }
    (args.out / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n",
                                          encoding="utf-8")
    run = partial(compare, fields=config["fields"], include_fno=args.include_fno)
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as executor:
        parts = []
        audits = []
        for crop, (forecast, audit) in zip(crops, executor.map(run, crops), strict=True):
            forecast.to_csv(args.out / f"{crop}_predictions.csv", index=False, encoding="utf-8-sig")
            parts.append(forecast)
            audits.append(audit)
    primary, annual = evaluate(pd.concat(parts, ignore_index=True), crops, models)
    primary.to_csv(args.out / "price_metrics.csv", index=False, encoding="utf-8-sig")
    annual.to_csv(args.out / "annual_metrics.csv", index=False, encoding="utf-8-sig")
    pd.concat(audits, ignore_index=True).to_csv(args.out / "fit_audit.csv", index=False, encoding="utf-8-sig")
    print(primary.round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
