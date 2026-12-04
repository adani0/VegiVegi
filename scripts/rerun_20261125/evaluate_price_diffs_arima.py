"""Score fixed-parameter ARIMAX and SARIMAX with causal trading-day differences."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter
import warnings

import numpy as np
import pandas as pd
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.statespace.sarimax import SARIMAX
from threadpoolctl import threadpool_limits

from freeze_exact7_weather_panel import ROOT, sha256


DATA = ROOT / "data/at_four_crop_exact7_weather_diffs_v01/national_exact7_weather_diffs_2016_2026.csv.gz"
REFERENCE = ROOT / "model_results/four_crop_exact7_frozen_paper_v01/fixed_2026_predictions.csv"
DATE = "경매일자"
PRICE = "가격_원kg"
HORIZON = 7
DAY = pd.Timedelta(days=1)
CUT = pd.Timestamp("2026-01-01")
DIFFS = {f"price_diff_obs{days}": days for days in (1, 3, 5, 7)}
ORDERS = {"arima": (0, 0, 0, 0), "sarima": (1, 0, 0, 7)}
COMPARE = ["item", DATE, "resolved_at", "actual_price", "origin_price"]


def calendar_series(rows, final_target, weather=()):
    prices = rows[PRICE]
    for name, step in DIFFS.items():
        np.testing.assert_allclose(rows[name], prices.diff(step), rtol=0, atol=1e-9, equal_nan=True)
    # Keep the exact shared origin warm-up and label eligibility before mapping to target dates.
    ready = prices.shift(28).notna() & rows.target_price.notna()
    labels = rows.loc[ready, ["target_date", "target_price"]].set_index("target_date").target_price
    assert labels.index.is_unique

    # Target-day features use the last complete origin row at or before s minus seven days.
    calendar = pd.date_range(rows.index.min(), final_target, freq="D")
    observed_features = rows[[*DIFFS, *weather]].dropna()
    latest = observed_features.reindex(calendar).ffill()
    feature_time = pd.Series(observed_features.index, index=observed_features.index).reindex(calendar).ffill()
    raw_exog = latest.shift(HORIZON).dropna()
    exog_times = feature_time.shift(HORIZON).loc[raw_exog.index]
    assert (exog_times <= raw_exog.index - HORIZON * DAY).all()
    observed = prices.reindex(raw_exog.index)
    np.testing.assert_allclose(labels, observed.reindex(labels.index), rtol=0, atol=1e-9)

    # State updates after the cutoff can use every actual close already available that day.
    historical = observed.index < CUT
    observed.loc[historical] = labels.reindex(observed.index[historical])
    train_exog = raw_exog.loc[raw_exog.index < CUT]
    scale = train_exog.std()
    assert scale.gt(0).all()
    exog = (raw_exog - train_exog.mean()) / scale
    return np.log(observed), exog, exog_times


def fit_price_model(y, exog, seasonal_order):
    train = y.loc[y.index < CUT]
    train_exog = None if exog is None else exog.loc[train.index]
    model = SARIMAX(train, exog=train_exog, order=(1, 1, 1),
                    seasonal_order=seasonal_order, trend="n")
    attempts = []
    for solver in ("lbfgs", "powell"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            fitted = model.fit(disp=False, method=solver, maxiter=250, cov_type="none")
        attempts.append({"solver": solver, "converged": bool(fitted.mle_retvals["converged"])})
        if attempts[-1]["converged"] and np.isfinite(fitted.params).all():
            return fitted, train.index[-1], attempts
    raise RuntimeError(f"Neither solver converged for seasonal order {seasonal_order}")


def forecast_price_model(fit, last_seen, y, exog, source_dates, issues):
    prices = []
    for issue in issues:
        next_date = last_seen + DAY
        if next_date <= issue:
            observed = y.loc[next_date:issue]
            observed_exog = None if exog is None else exog.loc[observed.index]
            fit = fit.extend(observed, exog=observed_exog)
            last_seen = issue
        target = issue + HORIZON * DAY
        future = None
        assert issue == last_seen
        if exog is not None:
            future = exog.loc[issue + DAY:target]
            assert len(future) == HORIZON
            assert source_dates.loc[future.index].max() <= issue
        prediction = fit.forecast(steps=HORIZON, exog=future)
        assert prediction.index[-1] == target
        prices.append(np.exp(prediction.iloc[-1]))
    result = np.asarray(prices)
    assert np.isfinite(result).all() and (result > 0).all()
    return result


@threadpool_limits.wrap(limits=1)
def compare_crop(job):
    crop, rows, expected, without_diffs = job
    rows = rows.sort_values(DATE).set_index(DATE)
    expected = expected.sort_values(DATE).reset_index(drop=True)
    issues = pd.DatetimeIndex(expected[DATE])
    targets = pd.DatetimeIndex(expected.resolved_at)
    assert (targets - issues == HORIZON * DAY).all()
    np.testing.assert_allclose(expected.origin_price, rows[PRICE].reindex(issues), rtol=0, atol=1e-9)
    np.testing.assert_allclose(expected.actual_price, rows[PRICE].reindex(targets), rtol=0, atol=1e-9)
    y, exog, times = calendar_series(rows, targets.max())
    if without_diffs:
        exog = None
    report = []
    for family, seasonal_order in ORDERS.items():
        model_name = f"{family}_no_added_diffs" if without_diffs else family
        before = perf_counter()
        fitted, last_seen, attempts = fit_price_model(y, exog, seasonal_order)
        expected[model_name] = forecast_price_model(fitted, last_seen, y, exog, times, issues)
        report.append({
            "item": crop, "family": family, "model": model_name,
            "observed_fit_targets": int(y.loc[y.index < CUT].count()),
            "last_fit_target": str(y.loc[y.index < CUT].last_valid_index().date()),
            "first_issue": str(issues.min().date()), "last_issue": str(issues.max().date()),
            "test_rows": len(issues), "solver_attempts": attempts, "seconds": round(perf_counter() - before, 3),
        })
    return expected, report


def paired_comparison(control, with_diffs_file):
    order = ["item", DATE]
    with_diffs = pd.read_csv(with_diffs_file, parse_dates=[DATE, "resolved_at"], float_precision="round_trip")
    with_diffs = with_diffs.sort_values(order, ignore_index=True)
    control = control.sort_values(order, ignore_index=True)
    pd.testing.assert_frame_equal(control[COMPARE], with_diffs[COMPARE])
    comparison = []
    for item, group in [("전체", control), *control.groupby("item")]:
        for family in ORDERS:
            truth = group.actual_price.to_numpy()
            previous = group[f"{family}_no_added_diffs"].to_numpy() - truth
            current = with_diffs.loc[group.index, family].to_numpy() - truth
            mae_before, mae_after = np.abs(previous).mean(), np.abs(current).mean()
            rmse_before, rmse_after = np.sqrt(np.mean(previous ** 2)), np.sqrt(np.mean(current ** 2))
            comparison.append({
                "item": item, "model": family, "n": len(truth), "no_added_diffs_mae": mae_before,
                "with_diffs_mae": mae_after, "mae_change": mae_after - mae_before,
                "no_added_diffs_rmse": rmse_before, "with_diffs_rmse": rmse_after,
                "rmse_change": rmse_after - rmse_before,
            })
    return pd.DataFrame(comparison)


def main():
    start = perf_counter()
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--workers", default=2, type=int)
    cli.add_argument("--without-diffs", action="store_true")
    cli.add_argument("--paired-to", type=Path, help="With-differences predictions for the control comparison")
    args = cli.parse_args()
    if args.paired_to and not args.without_diffs:
        cli.error("--paired-to requires --without-diffs")
    data = pd.read_csv(DATA, usecols=["item", DATE, PRICE, "target_date", "target_price", *DIFFS],
                       parse_dates=[DATE, "target_date"], float_precision="round_trip")
    known = pd.read_csv(REFERENCE, usecols=COMPARE, parse_dates=[DATE, "resolved_at"], float_precision="round_trip")
    assert not data.duplicated(["item", DATE]).any()
    jobs = ((crop, data.loc[data.item.eq(crop)], expected, args.without_diffs)
            for crop, expected in known.groupby("item"))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(compare_crop, jobs))
    table = pd.concat([pair[0] for pair in results], ignore_index=True)
    audit = [row for pair in results for row in pair[1]]
    for family in ORDERS:
        assert sum(row["observed_fit_targets"] for row in audit if row["family"] == family) == 12048
    assert len(table) == len(known) == 1099
    pd.testing.assert_frame_equal(table[COMPARE].sort_values(["item", DATE], ignore_index=True),
                                  known[COMPARE].sort_values(["item", DATE], ignore_index=True))
    args.out.mkdir(parents=True, exist_ok=False)
    table.to_csv(args.out / "predictions.csv", index=False, encoding="utf-8-sig")
    model_names = [f"{family}_no_added_diffs" if args.without_diffs else family for family in ORDERS]
    protocol = {
        "source": str(DATA.relative_to(ROOT)), "source_sha256": sha256(DATA),
        "cohort": str(REFERENCE.relative_to(ROOT)), "parameter_cutoff": str(CUT.date()),
        "target": "Same crop's price exactly seven calendar days after the forecast issue",
        "orders": {"arima": [1, 1, 1], "sarima": [[1, 1, 1], [1, 0, 0, 7]]},
        "target_transform": "natural log price level, then inverse transform",
        "exogenous_inputs": [] if args.without_diffs else list(DIFFS),
        "exogenous_alignment": None if args.without_diffs else "Target day s uses raw differences from the latest complete origin at or before s minus seven calendar days; standardization estimated from pre-cutoff rows.",
        "price_state_updates": "The fit uses the common 12,048 observed targets before 2026. The shared daily response leaves all other pre-cutoff days missing; no price interpolation or forward fill is applied. After the cut, update the filter using actual closes up to each forecast origin while holding parameters fixed; nontrading days stay missing.",
        "statsmodels_version": version("statsmodels"), "fit_audit": audit,
        "elapsed_seconds": round(perf_counter() - start, 3),
    }
    if args.paired_to:
        comparison = paired_comparison(table, args.paired_to)
        comparison.to_csv(args.out / "paired_comparison.csv", index=False, encoding="utf-8-sig")
        protocol["paired_with_diff_predictions"] = str(args.paired_to.resolve().relative_to(ROOT))
    (args.out / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n",
                                          encoding="utf-8")
    print(f"Verified {len(table):,} rows; elapsed {protocol['elapsed_seconds']:.1f}s.", flush=True)
    errors = table[["origin_price", *model_names]].sub(table.actual_price, axis=0)
    print(pd.DataFrame({"MAE": errors.abs().mean(), "RMSE": errors.pow(2).mean().pow(.5)}).round(4).to_string())


if __name__ == "__main__":
    main()
