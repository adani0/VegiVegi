"""Classical exact-seven-day price baselines on the frozen four-crop cohort."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
from threadpoolctl import threadpool_limits

from audit_exact7_pooled_vs_crop import metric_rows
from build_exact7_price_paper_tables import CROPS
from evaluate_exact7_classical_price import seasonal_naive
from evaluate_exact7_pooled_lightgbm import CUT
from evaluate_exact7_price_levels import DATE, KEY_COLUMNS, LAST, MARKET, base, direct_models
from freeze_exact7_weather_panel import PANEL, load_frozen_panel
from recheck_exact7_on_2016_release import ROLLING_START, read_frozen_crops


REFERENCE = base.ROOT / "model_results/four_crop_exact7_2016_source_recheck_v01"
PREDICTORS = ["origin_price", "seasonal_52w", "median_same_weekday_4w", "arima_111", "ridge_level", "ridge_change"]
DAY = pd.Timedelta(days=1)


def same_weekday_median(prices, issues):
    """Median of the issue-date price and the preceding three same-weekday weeks."""
    values = np.empty((len(issues), 4))
    for weekday in range(7):
        on_day = issues.dt.dayofweek.eq(weekday)
        known_weekday = prices.loc[prices.index.dayofweek == weekday]
        for lag in range(4):
            dates = issues.loc[on_day] - pd.Timedelta(weeks=lag)
            values[on_day, lag] = known_weekday.asof(pd.DatetimeIndex(dates)).to_numpy()
    assert np.isfinite(values).all()
    return np.median(values, axis=1)


def fit_arima(changes, cut):
    past = changes.loc[changes.index < cut]
    model = SARIMAX(past, order=(1, 0, 1), trend="n")
    for solver in ("lbfgs", "powell"):
        result = model.fit(disp=False, method=solver, maxiter=250)
        if result.mle_retvals["converged"]:
            return result, solver, past.index.max()
    raise RuntimeError(f"Log-price ARIMA(1,1,1) failed to converge at {cut.date()}")


def forecast_arima(fit, changes, cut, issues, prices):
    # The one-step fitted value for t+1 uses states updated through t.
    first_steps = fit.extend(changes.loc[cut:issues.max() + DAY]).fittedvalues
    factor = np.sum(fit.params["ar.L1"] ** np.arange(7))
    for issue in (issues.min(), issues.max()):
        explicit = fit.extend(changes.loc[cut:issue]).forecast(7).sum()
        np.testing.assert_allclose(first_steps.loc[issue + DAY] * factor, explicit, atol=1e-9)
    return prices.to_numpy() * np.exp(first_steps.reindex(issues.to_numpy() + DAY).to_numpy() * factor)


def forecast_group(train, test, observations, changes, cut, arima_fit):
    assert train.resolved_at.max() < cut <= test[DATE].min()
    assert arima_fit[2] < cut
    frame = test[KEY_COLUMNS + ["origin_price"]].assign(actual_price=test.endpoint_price)
    frame["seasonal_52w"] = seasonal_naive(observations, test.resolved_at, test[DATE])
    frame["median_same_weekday_4w"] = same_weekday_median(observations, test[DATE])
    frame["arima_111"] = forecast_arima(arima_fit[0], changes, cut, test[DATE], test.origin_price)
    for mode, target in (("level", "log_actual_price"), ("change", "y_current")):
        ridge = direct_models()["ridge"]
        ridge.fit(train[MARKET], train[target])
        price = np.exp(ridge.predict(test[MARKET]))
        frame[f"ridge_{mode}"] = price * test.origin_price if mode == "change" else price
    assert np.isfinite(frame[PREDICTORS]).all().all() and frame[PREDICTORS].gt(0).all().all()
    return frame


@threadpool_limits.wrap(limits=1)
def compare_crop(job):
    crop, rows, observations = job
    changes = np.log(observations.reindex(
        pd.date_range(observations.index.min(), LAST + DAY), method="ffill"
    )).diff().dropna()
    blocks, audit, fixed = [], [], None
    for regime, org in (
        ("quarterly", pd.date_range(ROLLING_START, LAST, freq="QS")),
        ("fixed_2026", [CUT]),
    ):
        for cut in org:
            train = rows.loc[rows.resolved_at.lt(cut)]
            end = cut + pd.DateOffset(months=3 if regime == "quarterly" else 12)
            test = rows.loc[rows[DATE].ge(cut) & rows[DATE].lt(end)]
            arima_fit = fit_arima(changes, cut)
            prediction = forecast_group(train, test, observations, changes, cut, arima_fit)
            if regime == "quarterly":
                blocks.append(prediction)
            else:
                fixed = prediction
            audit.append({"item": crop, "regime": regime, "cutoff": cut,
                          "ridge_last_training_target": train.resolved_at.max(), "ridge_n": len(train),
                          "arima_last_price_date": arima_fit[2], "arima_solver": arima_fit[1],
                          "test_first": test[DATE].min(), "test_last": test[DATE].max(), "n_test": len(test)})
    print(f"{crop}: quarterly and frozen baselines scored", flush=True)
    assert fixed is not None
    return pd.concat(blocks, ignore_index=True), fixed, audit


def certify_sample(frame, reference):
    cohort = pd.read_csv(REFERENCE / reference, parse_dates=[DATE, "resolved_at"], float_precision="round_trip")
    expected = cohort.sort_values(["item", DATE]).reset_index(drop=True)
    result = frame.sort_values(["item", DATE]).reset_index(drop=True)
    pd.testing.assert_frame_equal(result[KEY_COLUMNS], expected[KEY_COLUMNS], check_dtype=False)
    np.testing.assert_allclose(result[["origin_price", "actual_price"]], expected[["origin_price", "actual_price"]],
                               rtol=0, atol=1e-9)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    rows, manifest = read_frozen_crops()
    data = load_frozen_panel()[0]
    tasks = [
        (crop, rows[crop], data.loc[data.item.eq(crop)].set_index(DATE)["가격_원kg"].sort_index())
        for crop in CROPS
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(compare_crop, tasks))
    args.out.mkdir(parents=True, exist_ok=False)
    for index, name, count in ((0, "rolling", 8422), (1, "fixed_2026", 1099)):
        scored = certify_sample(pd.concat([out[index] for out in results], ignore_index=True), f"{name}_predictions.csv")
        assert len(scored) == count
        metrics = pd.DataFrame(metric_rows(scored, PREDICTORS))
        by_year = [{"year": year, **line} for year, frame in scored.groupby(scored[DATE].dt.year)
                   for line in metric_rows(frame, PREDICTORS)]
        scored.to_csv(args.out / f"{name}_predictions.csv", index=False, encoding="utf-8-sig")
        metrics.to_csv(args.out / f"{name}_metrics.csv", index=False, encoding="utf-8-sig")
        pd.DataFrame(by_year).to_csv(args.out / f"{name}_annual_metrics.csv", index=False, encoding="utf-8-sig")
        print(name, metrics.loc[metrics.item.eq("전체"), ["model", "mae", "rmse"]].round(3).to_string(index=False),
              flush=True)
    pd.DataFrame([row for result in results for row in result[2]]).to_csv(
        args.out / "fit_audit.csv", index=False, encoding="utf-8-sig"
    )
    protocol = {
        "source": str(PANEL.relative_to(base.ROOT)), "source_sha256": manifest["sha256"],
        "rolling_first_quarter": str(ROLLING_START.date()), "fixed_cutoff": str(CUT.date()), "last_issue": str(LAST.date()),
        "cohort_reference": str(REFERENCE.relative_to(base.ROOT)),
        "target": "same crop's observed price exactly seven calendar days after issue",
        "seasonal_52w": "target date minus 52 weeks; latest matching weekday if no trade",
        "median_same_weekday_4w": "median of current price and three preceding same-weekday weeks; latest corresponding weekday if no trade",
        "arima_111": "log-price ARIMA(1,1,1), no drift; parameters fitted strictly before cutoff; daily state uses closes through each issue",
        "ridge": "market inputs; median imputation and standardization fit on each training subset; both representations use alpha=10",
    }
    (args.out / "protocol.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False) + "\n",
                                          encoding="utf-8")


if __name__ == "__main__":
    main()
