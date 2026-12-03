"""Compare classical price benchmarks on the four-crop seven-day evaluation cohort."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
from threadpoolctl import threadpool_limits

from core import sha
from window_external_cohort import DATE, KEYS, PRICE


ROOT = Path(__file__).resolve().parents[2]
PANEL = ROOT / "data/at_market_rebuilt_exact7_v01/full_panel/national_exact7_with_market_features.csv"
PRICE_RUN = ROOT / "model_results/four_crop_exact7_price_levels_v02"
CROPS = ("배추", "무", "양파", "대파")
DAY = pd.Timedelta(days=1)


def seasonal_naive(observations, target, issued):
    previous_season = target - pd.Timedelta(weeks=52)
    assert (previous_season.to_numpy() < issued.to_numpy()).all()
    forecast = np.empty(len(target))
    for weekday in range(7):
        same_day = previous_season.dt.dayofweek.eq(weekday)
        history = observations.loc[observations.index.dayofweek == weekday]
        forecast[same_day] = history.asof(pd.DatetimeIndex(previous_season[same_day])).to_numpy()
    assert np.isfinite(forecast).all()
    return forecast


def arima(observations, evaluation, crop):
    # Non-trading dates carry the last available close in the model input only.
    calendar = pd.date_range(observations.index.min(), evaluation.index.max() + DAY)
    change = np.log(observations.reindex(calendar, method="ffill")).diff().dropna()
    predictions, audit = [], []
    for quarter, test in evaluation.groupby(evaluation.index.to_period("Q")):
        cut = quarter.start_time
        past = change.loc[change.index < cut]
        model = SARIMAX(past, order=(1, 0, 1), trend="n")
        result = model.fit(disp=False, maxiter=250)
        solver = "lbfgs"
        if not result.mle_retvals["converged"]:
            result = model.fit(disp=False, method="powell", maxiter=250)
            solver = "powell"
        if not result.mle_retvals["converged"]:
            raise RuntimeError(f"ARIMA fit failed to converge for {crop}, {quarter}")

        # Each fitted value is the change forecast before that day's observation.
        first_steps = result.extend(change.loc[cut:test.index.max() + DAY]).fittedvalues
        np.testing.assert_allclose(first_steps.iloc[0], result.forecast(1).iloc[0], atol=1e-9)
        forecast_factor = np.sum(result.params["ar.L1"] ** np.arange(7))
        last_verified = test.index[7]
        verified = result.extend(change.loc[cut:last_verified]).forecast(7).sum()
        np.testing.assert_allclose(verified, first_steps.loc[last_verified + DAY] * forecast_factor, atol=1e-9)
        first_change = first_steps.reindex(test.index + DAY).to_numpy()
        predictions.append(pd.Series(test.origin_price.to_numpy() * np.exp(first_change * forecast_factor),
                                     index=test.index))
        audit.append({"item": crop, "quarter": str(quarter), "last_parameter_fit_date": past.index.max(),
                      "first_evaluation_date": test.index.min(), "optimizer": solver})
    return pd.concat(predictions).reindex(evaluation.index), audit


@threadpool_limits.wrap(limits=1)
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    price_protocol = json.loads((PRICE_RUN / "protocol.json").read_text(encoding="utf-8"))
    source_hash = sha(PANEL)
    assert source_hash == price_protocol["matched_price_data_sha"][0]
    raw = pd.read_csv(PANEL, usecols=KEYS + [PRICE], parse_dates=[DATE], float_precision="round_trip")
    args.out.mkdir(parents=True, exist_ok=False)
    records, fits = [], []
    for crop in CROPS:
        pred = pd.read_csv(PRICE_RUN / f"{crop}_predictions.csv", parse_dates=[DATE, "resolved_at"],
                           float_precision="round_trip").set_index(DATE)
        observations = raw.loc[raw.item.eq(crop)].set_index(DATE)[PRICE].sort_index()
        np.testing.assert_allclose(observations.reindex(pred.index), pred.origin_price, atol=1e-9, rtol=0)
        pred["seasonal_naive"] = seasonal_naive(observations, pred.resolved_at, pred.index)
        pred["arima"], audit = arima(observations, pred, crop)
        fits.extend(audit)
        assert pred[["seasonal_naive", "arima"]].gt(0).all().all()
        models = price_protocol["models"] + ["seasonal_naive", "arima"]
        spike = pred.spike_label.eq(1)
        for label, sample in (("all", pred), ("non_spike", pred.loc[~spike]), ("spike", pred.loc[spike])):
            for method in models:
                error = sample[method] - sample.actual_price
                records.append({"item": crop, "population": label, "model": method, "n": len(sample),
                                "mae": error.abs().mean(), "rmse": np.sqrt(np.mean(error**2)),
                                "bias": error.mean()})
        pred[["item", "resolved_at", "spike_label", "actual_price", "seasonal_naive", "arima"]].to_csv(
            args.out / f"{crop}_classical_predictions.csv", encoding="utf-8-sig")
    summary = pd.DataFrame(records)
    summary.to_csv(args.out / "price_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(fits).to_csv(args.out / "fit_audit.csv", index=False, encoding="utf-8-sig")
    protocol = {"price_run": PRICE_RUN.name, "price_panel_sha": source_hash,
                "seasonal_naive": "target date minus 52 weeks; last same weekday if missing",
                "arima": "fixed log-price ARIMA(1,1,1), parameters fit at quarter starts, state updated to issue",
                "calendar": "past prices carried through non-trading dates for ARIMA input; real outcomes only",
                "evaluation": price_protocol["evaluation_range"], "spike": price_protocol["known_spike_definition"]}
    (args.out / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    print(summary.loc[summary.model.isin(["carry", "seasonal_naive", "arima", "ridge_market", "fno_weather"])].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
