"""Evaluate identical temperature/rain additions on the frozen exact-seven-day cohort."""
import argparse
import json
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from build_exact7_price_diff_panel import DIFF_COLUMNS, load_diff_panel
from freeze_exact7_weather_panel import CROPS, DATE, ROOT

WEATHER = ["temp_mean_c_mean_7d_lag3", "rain_reported_sum_7d_lag3"]
KEYS = ["item", DATE, "resolved_at"]
RUN = ROOT / "model_results/four_crop_exact7_common_weather_v01"
REFERENCE = ROOT / "model_results/four_crop_exact7_direct_spike_2026_v01/test_predictions.csv"
CUTOFF = pd.Timestamp("2026-01-01")


def classical(panel, reference, weather, model):
    import evaluate_price_diffs_arima as ar

    order = ar.ORDERS[model]
    dates = pd.DatetimeIndex(reference[DATE])
    y, exog, times = ar.calendar_series(panel.set_index(DATE), reference.resolved_at.max(), weather)
    fitted, last_seen, _ = ar.fit_price_model(y, exog, order)
    return ar.forecast_price_model(fitted, last_seen, y, exog, times, dates)


def nonlinear(panel, reference, weather, model, temporary):
    import evaluate_price_diffs_nonlinear as nl

    rows, sequence, _ = nl.prepare(panel, temporary, weather)
    train = rows.loc[rows.resolved_at.lt(CUTOFF)]
    test = rows.loc[rows[DATE].isin(reference[DATE])]
    pd.testing.assert_frame_equal(test[KEYS].reset_index(drop=True), reference[KEYS])
    assert len(train) > 0
    if model == "fno":
        inputs, queries = nl.fno.normalized(sequence, train.index.to_numpy(), test.index.to_numpy())
        _, quantiles = nl.fno.fit(inputs, queries, train.y_current.to_numpy(), test.current_cut.to_numpy(),
                                  "quantile", return_quantiles=True)
        change = quantiles[:, nl.MEDIAN_INDEX]
    else:
        fields = nl.MARKET + weather + DIFF_COLUMNS
        if model == "xgboost":
            from xgboost import XGBRegressor
            regressor = XGBRegressor(**nl.XGBOOST_PARAMETERS)
        else:
            from lightgbm import LGBMRegressor
            regressor = LGBMRegressor(n_estimators=500, learning_rate=0.03, num_leaves=15,
                                      verbosity=-1, random_state=52, n_jobs=2)
        regressor.fit(train[fields], train.y_current)
        change = regressor.predict(test[fields])
    return test.origin_price.to_numpy() * np.exp(change.astype(float))


def prophet(reference, weather):
    import evaluate_price_diffs_neuralprophet as npet

    npet.torch.set_num_threads(2)
    npet.set_log_level("ERROR")
    rows = npet.eligible_rows(npet.DATA, WEATHER)
    query = rows.loc[rows.item.eq(reference.item.iloc[0]) & rows[DATE].isin(reference[DATE])]
    train = rows.loc[rows.item.eq(reference.item.iloc[0]) & rows.resolved_at.lt(CUTOFF)]
    query = query.sort_values(DATE).reset_index(drop=True)
    pd.testing.assert_frame_equal(query[KEYS], reference[KEYS])
    return npet.fit_predict(train, query, ["log_origin_price", *DIFF_COLUMNS, *weather], 30)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["arima", "sarima", "neuralprophet", "xgboost", "lightgbm", "fno"])
    args = parser.parse_args()
    model = args.model
    panel, manifest = load_diff_panel()
    test = pd.read_csv(REFERENCE, parse_dates=[DATE, "resolved_at"]).sort_values(KEYS)
    assert len(test) == 1099 and not test.duplicated(KEYS).any()
    folder = RUN / model
    folder.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as temporary:
        for crop in CROPS:
            crop_data = panel.loc[panel.item.eq(crop)].sort_values(DATE).reset_index(drop=True)
            reference = test.loc[test.item.eq(crop)].reset_index(drop=True)
            for arm, weather in (("control", []), ("weather", WEATHER)):
                destination = folder / f"{crop}_{arm}.csv"
                if destination.exists():
                    continue
                if model in {"arima", "sarima"}:
                    prediction = classical(crop_data, reference, weather, model)
                elif model == "neuralprophet":
                    prediction = prophet(reference, weather)
                else:
                    prediction = nonlinear(crop_data, reference, weather, model, Path(temporary) / "crop.csv")
                assert np.isfinite(prediction).all() and np.all(np.asarray(prediction) > 0)
                result = reference[KEYS + ["origin_price", "actual_price", "spike_label", "run_id"]].copy()
                result["forecast"] = prediction
                result.to_csv(destination.with_suffix(".tmp"), index=False)
                destination.with_suffix(".tmp").replace(destination)
                error = result.forecast - result.actual_price
                ap = average_precision_score(result.spike_label, result.forecast / result.origin_price - 1)
                print(f"{model} {crop} {arm}: MAE={error.abs().mean():.4f} AP={ap:.4f}", flush=True)
    (folder / "protocol.json").write_text(json.dumps(
        {"data_sha256": manifest["sha256"], "weather": WEATHER, "cutoff": str(CUTOFF.date()),
         "target": "observed price after exactly seven calendar days"}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
