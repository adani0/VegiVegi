"""Run matched price-target and full-sample event checks requested by peer review."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
import multiprocessing
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch

from core import sha
from evaluate_exact7_price_levels import (
    DATE, EVALUATION_STARTS, KEY_COLUMNS, MARKET, REFERENCE, REGIONS, base, direct_models, fno, lgb, prepare,
)
from window_anomaly_fixed_fpr import cutoff
from window_external_cohort import KEYS, PRICE


ROOT = base.ROOT / "model_results"
LEVELS = ROOT / "four_crop_exact7_price_levels_v02"
CLASSICAL = ROOT / "four_crop_exact7_classical_price_v01"
CROPS = tuple(REGIONS)
EVENTS = ("historical_rate", "lr_market", "lr_weather", "fno_tail_market", "fno_tail_weather")
POINTHYPOTHESES = ("lightgbm_market", "lightgbm_weather", "lightgbm_return_market",
                   "lightgbm_return_weather", "fno_matched_return_market", "fno_matched_return_weather",
                   "fno_level_market", "fno_level_weather")
ORIGINAL_POINTS = ("carry", "seasonal_naive", "arima", "ridge_market", "lightgbm_market",
                   "lightgbm_weather", "catboost_market", "catboost_weather", "fno_market", "fno_weather")
UPSHIFTS = (.05, .10, .20)
GROWTH_CUTS = (.15, .20, .25, .30)
BUDGET = .10
MEDIAN_INDEX = np.flatnonzero(np.isclose(lgb.QUANTILES, .5)).item()


def read_price_frames(crop):
    options = dict(parse_dates=[DATE, "resolved_at"], float_precision="round_trip")
    levels = pd.read_csv(LEVELS / f"{crop}_predictions.csv", **options)
    classical = pd.read_csv(CLASSICAL / f"{crop}_classical_predictions.csv", **options)
    keys = KEYS + ["resolved_at", "spike_label", "actual_price"]
    pd.testing.assert_frame_equal(levels[keys], classical[keys])
    return levels.join(classical[["arima", "seasonal_naive"]])


@threadpool_limits.wrap(limits=2)
def additional_fits(crop, *, fields):
    torch.set_num_threads(2)
    rows, market_seq, weather_seq = prepare(crop, fields)
    rows["log_current_price"] = np.log(rows.origin_price)
    rows["log_endpoint_price"] = rows.log_current_price + rows.y_current
    locked = read_price_frames(crop)
    pd.testing.assert_frame_equal(
        rows.loc[rows[DATE].ge(EVALUATION_STARTS[0]), KEY_COLUMNS].reset_index(drop=True), locked[KEY_COLUMNS]
    )
    np.testing.assert_allclose(rows.loc[rows[DATE].ge(EVALUATION_STARTS[0]), "origin_price"], locked.origin_price,
                               rtol=0., atol=1e-9)
    history = pd.read_csv(fno.SOURCE, usecols=KEYS + [PRICE], parse_dates=[DATE], float_precision="round_trip")
    log_close = np.log(history.loc[history.item.eq(crop)].set_index(DATE)[PRICE].sort_index())
    positions = log_close.index.get_indexer(rows[DATE])
    assert (positions >= fno.WINDOW - 1).all()
    window_index = positions[:, None] + np.arange(1 - fno.WINDOW, 1)
    absolute_window = log_close.to_numpy(dtype=np.float32)[window_index][..., None]
    market_seq = np.concatenate([market_seq[rows.row_id], absolute_window], axis=-1)
    weather_seq = np.concatenate([weather_seq[rows.row_id], absolute_window], axis=-1)
    rows["aligned_index"] = np.arange(len(rows))
    volatility = log_close.diff().rolling(28, min_periods=14).std()
    rows["volatility_asof_issue"] = volatility.reindex(rows[DATE]).to_numpy()
    assert rows.volatility_asof_issue.notna().all()
    predictions, audit = [], []
    for start in EVALUATION_STARTS:
        train = rows.loc[rows.resolved_at.lt(start)]
        test = rows.loc[rows[DATE].ge(start) & rows[DATE].lt(start + pd.DateOffset(months=3))]
        assert train.resolved_at.max() < test[DATE].min()
        output = test[KEY_COLUMNS].copy()
        vol_cut = train.volatility_asof_issue.quantile(.75)
        output["high_volatility"] = test.volatility_asof_issue.ge(vol_cut)
        level_center = train.log_endpoint_price.median()
        for arm, columns, sequence in (
            ("market", MARKET, market_seq), ("weather", MARKET + fields, weather_seq),
        ):
            point = direct_models()["lightgbm"]
            point.fit(train[columns], train.y_current)
            output[f"lightgbm_return_{arm}"] = test.origin_price * np.exp(point.predict(test[columns]))

            train_seq, test_seq = fno.normalized(sequence, train.aligned_index, test.aligned_index)
            _, return_quantiles = fno.fit(
                train_seq, test_seq, train.y_current.to_numpy(), test.current_cut.to_numpy(),
                "quantile", return_quantiles=True,
            )
            output[f"fno_matched_return_{arm}"] = test.origin_price * np.exp(return_quantiles[:, MEDIAN_INDEX])
            _, quantiles = fno.fit(
                train_seq, test_seq, (train.log_endpoint_price - level_center).to_numpy(),
                (test.log_current_price + np.log(1.20) - level_center).to_numpy(),
                "quantile", return_quantiles=True,
            )
            output[f"fno_level_{arm}"] = np.exp(level_center + quantiles[:, MEDIAN_INDEX])

            classifier = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                       LogisticRegression(C=1., max_iter=1000, random_state=52))
            classifier.fit(train[columns], train.spike_label)
            output[f"lr_{arm}"] = classifier.predict_proba(test[columns])[:, 1]
        predictions.append(output)
        audit.append({"item": crop, "quarter": start, "last_train_target": train.resolved_at.max(),
                      "first_test": test[DATE].min(), "n_train": len(train), "n_test": len(test),
                      "volatility_lower_cut": vol_cut, "center_log_price": level_center})
        if start.quarter == 4:
            print(f"{crop} {start.year}: matched target and event models fit", flush=True)
    added = pd.concat(predictions, ignore_index=True)
    pd.testing.assert_frame_equal(added[KEY_COLUMNS], locked[KEY_COLUMNS])
    book = locked.join(added.drop(columns=KEY_COLUMNS))
    assert np.isfinite(book[list(POINTHYPOTHESES) + ["lr_market", "lr_weather"]]).all().all()
    return book, audit


def price_reviews(book, crop):
    growth = book.actual_price / book.origin_price - 1
    for shift in UPSHIFTS:
        book[f"fixed_up_{int(100*shift)}"] = (1 + shift) * book.origin_price
    points = ORIGINAL_POINTS + tuple(name for name in POINTHYPOTHESES if name not in ORIGINAL_POINTS)
    points += tuple(f"fixed_up_{int(100*shift)}" for shift in UPSHIFTS)
    groups = {
        "all": book,
        "non_spike_20": book.loc[book.spike_label.eq(0)],
        "high_volatility": book.loc[book.high_volatility],
        "other_volatility": book.loc[~book.high_volatility],
    }
    groups.update({f"spike_{int(100*cut)}": book.loc[growth.ge(cut)] for cut in GROWTH_CUTS})
    for label, sample in groups.items():
        for model in points:
            e = sample[model] - sample.actual_price
            yield {"item": crop, "group": label, "model": model, "n": len(sample),
                   "mae": e.abs().mean(), "rmse": np.sqrt(np.mean(e**2)), "bias": e.mean()}


def calibrated_events(book, crop):
    pieces, audit = [], []
    for year in range(2023, 2027):
        start = pd.Timestamp(year, 1, 1)
        known = book.loc[book.resolved_at.lt(start)]
        past = known.loc[known[DATE].dt.year.eq(year - 1)]
        test = book.loc[book[DATE].dt.year.eq(year)].copy()
        assert known.resolved_at.max() < test[DATE].min()
        neg = past.loc[past.spike_label.eq(0)]
        test["historical_rate"] = known.spike_label.mean()
        test["p_historical_rate"] = test.historical_rate
        for model in EVENTS[1:]:
            # Raw tail scores are ranks. Fit an event-probability mapping on earlier out-of-time scores.
            x = logit(known[model].clip(1e-6, 1-1e-6).to_numpy())[:, None]
            z = logit(test[model].clip(1e-6, 1-1e-6).to_numpy())[:, None]
            calibration = LogisticRegression(C=1., max_iter=1000).fit(x, known.spike_label)
            test[f"p_{model}"] = calibration.predict_proba(z)[:, 1]
            threshold, previous_false = cutoff(neg[model].to_numpy(), BUDGET)
            assert previous_false <= int(np.floor(len(neg) * BUDGET))
            test[f"alert_{model}"] = test[model].ge(threshold)
            audit.append({"item": crop, "year": year, "model": model,
                          "last_calibration_target": known.resolved_at.max(),
                          "last_threshold_target": past.resolved_at.max(),
                          "threshold_negatives": len(neg), "threshold_false": previous_false,
                          "cutoff": threshold})
        pieces.append(test)
    return pd.concat(pieces, ignore_index=True), audit


def event_reviews(book, crop):
    for method in EVENTS:
        yearly = [average_precision_score(g.spike_label, g[method])
                  for _, g in book.groupby(book[DATE].dt.year)]
        positive = book.spike_label.eq(1)
        values = {"item": crop, "model": method, "n": len(book), "events": positive.sum(),
                  "episodes": book.loc[positive, "run_id"].nunique(),
                  "year_mean_ap": np.mean(yearly), "pooled_ap": average_precision_score(positive, book[method]),
                  "brier": brier_score_loss(positive, book[f"p_{method}"])}
        if method != "historical_rate":
            alert = book[f"alert_{method}"]
            values.update(detected_episodes=book.loc[alert & positive, "run_id"].nunique(),
                          true_alerts=(alert & positive).sum(), false_alerts=(alert & ~positive).sum())
        yield values


def annual_reviews(book, crop):
    for year, group in book.groupby(book[DATE].dt.year):
        for model in ORIGINAL_POINTS:
            yield {"item": crop, "year": year, "model": model, "n": len(group),
                   "mae": (group[model] - group.actual_price).abs().mean()}


def exclusions():
    cols = KEYS + [PRICE]
    source = pd.read_csv(fno.SOURCE, usecols=cols, parse_dates=[DATE])
    official = pd.read_csv(base.OFFICIAL, usecols=cols, parse_dates=[DATE])
    outcomes = pd.concat([source, official]).drop_duplicates(KEYS, keep="last").set_index(KEYS)[PRICE]
    for crop in CROPS:
        records = source.loc[source.item.eq(crop) & source[DATE].between("2022-01-01", "2026-11-24")].sort_values(DATE)
        outcomes_at = outcomes.loc[crop].reindex(records[DATE] + pd.Timedelta(days=7))
        known = outcomes_at.notna().to_numpy()
        levels = read_price_frames(crop)
        np.testing.assert_array_equal(levels[DATE], records.loc[known, DATE])
        yield {"item": crop, "available_origins": len(records), "missing_calendar_target": int((~known).sum()),
               "evaluated": int(known.sum())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    metadata = json.loads((REFERENCE / "protocol.json").read_text(encoding="utf-8"))
    for source, key in ((fno.SOURCE, "reference_data_sha"), (base.OFFICIAL, "endpoint_price_sha")):
        assert sha(source) == metadata[key]
    args.out.mkdir(parents=True, exist_ok=False)
    pd.DataFrame(exclusions()).to_csv(args.out / "evaluation_flow.csv", index=False, encoding="utf-8-sig")
    tasks = partial(additional_fits, fields=metadata["fields"])
    outputs = {"price_metrics": [], "event_metrics": [], "annual_price_metrics": [],
               "fit_audit": [], "event_calibration_audit": []}
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("spawn")) as executor:
        for crop, (book, audit) in zip(CROPS, executor.map(tasks, CROPS), strict=True):
            events, event_audit = calibrated_events(book, crop)
            outputs["price_metrics"].extend(price_reviews(book, crop))
            outputs["annual_price_metrics"].extend(annual_reviews(book, crop))
            outputs["event_metrics"].extend(event_reviews(events, crop))
            outputs["fit_audit"].extend(audit)
            outputs["event_calibration_audit"].extend(event_audit)
            book.to_csv(args.out / f"{crop}_price_predictions.csv", index=False, encoding="utf-8-sig")
            retain = KEY_COLUMNS + list(EVENTS) + [f"p_{m}" for m in EVENTS] + [f"alert_{m}" for m in EVENTS[1:]]
            events[retain].to_csv(args.out / f"{crop}_event_predictions.csv", index=False, encoding="utf-8-sig")
    for file, records in outputs.items():
        pd.DataFrame(records).to_csv(args.out / f"{file}.csv", index=False, encoding="utf-8-sig")
    protocol = {"forecast_dates": "2022-01-01 through 2026-11-24; exactly 7 calendar days ahead",
                "events": "observed +20% increase, all observable dates from 2023",
                "high_volatility": "past 28 trading-day log-return SD, upper quartile from each fold's training rows",
                "price_targets": "level and return paired within LightGBM and FNO using fixed settings and absolute log-price information in both arms; original return FNO also retained",
                "point_fits": "quarterly expanding window, use only resolved target dates before each quarter",
                "event_probabilities": "annual sigmoid calibration using only matured earlier out-of-time scores",
                "alert_budget": ".10 on matured non-spike dates from preceding year",
                "fixed_upshift": "diagnostic constant price multipliers applied on all dates; no event information",
                "date_population": "fixed price levels v02 cohort, ARIMA and yearly seasonal controls from classical v01",
                "independence": "retrospective evaluation on previously inspected historical data",
                "source_price_hash": metadata["reference_data_sha"]}
    (args.out / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    print(pd.DataFrame(outputs["event_metrics"]).round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
