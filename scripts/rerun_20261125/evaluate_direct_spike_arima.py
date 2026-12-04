"""Fit ARIMA and SARIMA to resolved exact-seven-day binary spike outcomes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.statespace.sarimax import SARIMAX
from threadpoolctl import threadpool_limits

from build_exact7_price_diff_panel import DIFF_COLUMNS, PANEL, load_diff_panel
from evaluate_price_diffs_arima import DATE, DAY, HORIZON, ORDERS, PRICE, REFERENCE
from freeze_exact7_weather_panel import ROOT, sha256


KEYS = ["item", DATE, "resolved_at"]
CHECK = [*KEYS, "spike_label", "origin_price", "actual_price"]
VALIDATION_REFERENCE = REFERENCE.with_name("rolling_predictions.csv")
VALIDATION_CUTOFF = pd.Timestamp("2025-01-01")
TEST_CUTOFF = pd.Timestamp("2026-01-01")
THRESHOLD = 1.20
ARIMA_ORDER = (1, 0, 1)
HISTORY = 28


def load_lock(path):
    return pd.read_csv(path, usecols=CHECK, parse_dates=[DATE, "resolved_at"],
                       float_precision="round_trip")


def calendar_series(rows, end):
    eligible = rows[PRICE].shift(HISTORY).notna() & rows.target_price.notna()
    mature = rows.loc[eligible, "target_date"]
    assert mature.is_unique and ((pd.DatetimeIndex(mature) - mature.index) == HORIZON * DAY).all()
    observed = rows.loc[eligible, "target_price"].ge(THRESHOLD * rows.loc[eligible, PRICE])
    observed.index = pd.DatetimeIndex(mature)

    # Only the predictors for an unresolved day are carried forward when its origin did not trade.
    # The binary outcome itself remains missing on days without a valid label.
    calendar = pd.date_range(rows.index.min(), end, freq="D")
    known = rows[DIFF_COLUMNS].dropna()
    exog = known.reindex(calendar).ffill().shift(HORIZON).dropna()
    source_dates = pd.Series(known.index, index=known.index).reindex(calendar).ffill()
    source_dates = source_dates.shift(HORIZON).loc[exog.index]
    assert (source_dates <= exog.index - HORIZON * DAY).all()
    return observed.reindex(exog.index).astype(float), exog, source_dates


def fit_model(train, train_exog, seasonal_order):
    model = SARIMAX(train, exog=train_exog, order=ARIMA_ORDER,
                    seasonal_order=seasonal_order, trend="n")
    attempts = []
    for solver in ("lbfgs", "powell"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            fitted = model.fit(disp=False, method=solver, maxiter=250, cov_type="none")
        attempts.append({"solver": solver, "converged": bool(fitted.mle_retvals["converged"])})
        if attempts[-1]["converged"] and np.isfinite(fitted.params).all():
            return fitted, attempts
    raise RuntimeError(f"Neither solver converged for seasonal order {seasonal_order}")


def forecast(fitted, last_seen, outcomes, exog, source_dates, issues):
    scores = []
    for issue in issues:
        if last_seen < issue:
            available = outcomes.loc[last_seen + DAY:issue]
            assert len(available) == (issue - last_seen).days
            fitted = fitted.extend(available, exog=exog.loc[available.index])
            last_seen = issue
        target = issue + HORIZON * DAY
        future = exog.loc[issue + DAY:target]
        assert len(future) == HORIZON and source_dates.loc[future.index].max() <= issue
        predicted = fitted.forecast(HORIZON, exog=future)
        assert predicted.index[-1] == target
        scores.append(predicted.iloc[-1])
    scores = np.asarray(scores)
    assert np.isfinite(scores).all()
    return scores


@threadpool_limits.wrap(limits=1)
def fit_crop(job):
    crop, raw, lock, cutoff = job
    rows = raw.sort_values(DATE).set_index(DATE)
    frame = lock.sort_values(DATE, ignore_index=True).copy()
    issues = pd.DatetimeIndex(frame[DATE])
    targets = pd.DatetimeIndex(frame.resolved_at)
    assert issues.is_unique and issues.min() >= cutoff
    assert ((targets - issues) == HORIZON * DAY).all()
    np.testing.assert_allclose(frame.origin_price, rows[PRICE].reindex(issues), rtol=0, atol=1e-9)
    np.testing.assert_allclose(frame.actual_price, rows[PRICE].reindex(targets), rtol=0, atol=1e-9)
    outcomes, inputs, source_dates = calendar_series(rows, targets.max())
    np.testing.assert_array_equal(outcomes.reindex(targets), frame.spike_label)

    train = outcomes.loc[outcomes.index < cutoff]
    seen = inputs.loc[train.dropna().index]
    scale = seen.std()
    assert scale.gt(0).all()
    exog = (inputs - seen.mean()) / scale
    exog["mean"] = 1.0
    train_exog = exog.loc[train.index]
    audit = []
    for name, seasonal_order in ORDERS.items():
        start = perf_counter()
        fitted, attempts = fit_model(train, train_exog, seasonal_order)
        frame[f"score_{name}"] = forecast(fitted, train.index[-1], outcomes, exog, source_dates, issues)
        audit.append({
            "item": crop, "family": name, "cutoff": str(cutoff.date()),
            "first_fitted_label": str(train.first_valid_index().date()),
            "last_fitted_label": str(train.last_valid_index().date()),
            "observed_fit_targets": int(train.count()), "positive_fit_targets": int(train.sum()),
            "first_issue": str(issues.min().date()), "last_issue": str(issues.max().date()),
            "scored_rows": len(frame), "solver_attempts": attempts,
            "seconds": round(perf_counter() - start, 3), "parameters": fitted.params.to_dict(),
        })
    return frame, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", default=2, type=int)
    args = parser.parse_args()
    start = perf_counter()
    panel, manifest = load_diff_panel()
    panel = panel[["item", DATE, PRICE, "target_date", "target_price", *DIFF_COLUMNS]]
    assert not panel.duplicated(["item", DATE]).any()
    rolling = load_lock(VALIDATION_REFERENCE)
    validation = rolling.loc[rolling[DATE].dt.year.eq(2025) & rolling.resolved_at.lt(TEST_CUTOFF)]
    test = load_lock(REFERENCE)
    assert len(test) == 1099 and test.spike_label.sum() == 126
    tables = {}
    audit = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for split, cutoff, lock in (("validation", VALIDATION_CUTOFF, validation),
                                    ("test", TEST_CUTOFF, test)):
            jobs = [(crop, panel.loc[panel.item.eq(crop)], group, cutoff) for crop, group in lock.groupby("item")]
            results = list(pool.map(fit_crop, jobs))
            scored = pd.concat([pair[0] for pair in results], ignore_index=True)
            pd.testing.assert_frame_equal(
                scored[CHECK].sort_values(KEYS, ignore_index=True),
                lock[CHECK].sort_values(KEYS, ignore_index=True),
            )
            batch_audit = [row for pair in results for row in pair[1]]
            if split == "test":
                for name in ORDERS:
                    assert sum(row["observed_fit_targets"] for row in batch_audit if row["family"] == name) == 12048
            audit.extend(batch_audit)
            tables[split] = scored
            for name in ORDERS:
                ap = average_precision_score(scored.spike_label, scored[f"score_{name}"])
                auc = roc_auc_score(scored.spike_label, scored[f"score_{name}"])
                print(f"{split} {name} rows={len(scored)} positives={scored.spike_label.sum()} AP={ap:.6f} AUC={auc:.6f}",
                      flush=True)

    args.out.mkdir(parents=True, exist_ok=False)
    for split, frame in tables.items():
        frame.to_csv(args.out / f"{split}_scores.csv", index=False, encoding="utf-8-sig")
    protocol = {
        "source": str(PANEL.relative_to(ROOT)), "source_sha256": manifest["sha256"],
        "validation_lock": str(VALIDATION_REFERENCE.relative_to(ROOT)), "validation_lock_sha256": sha256(VALIDATION_REFERENCE),
        "test_lock": str(REFERENCE.relative_to(ROOT)), "test_lock_sha256": sha256(REFERENCE),
        "validation_cutoff": str(VALIDATION_CUTOFF.date()), "test_cutoff": str(TEST_CUTOFF.date()),
        "target": "1 if observed same-crop price exactly seven calendar days after the issue is at least 1.20 times the issue-day price, else 0 when both prices exist",
        "history_observations": HISTORY, "response_clock": "outcome resolution date",
        "orders": {name: {"order": ARIMA_ORDER, "seasonal_order": order} for name, order in ORDERS.items()},
        "trend": "constant included in the regression mean", "estimation": "Gaussian likelihood on the binary response with missing observations kept missing",
        "score_definition": "Unclipped conditional mean forecast of the binary response at horizon seven, used as a ranking score. The Gaussian forecast is not a calibrated probability and may fall outside [0, 1].",
        "exogenous_inputs": DIFF_COLUMNS,
        "exogenous_alignment": "A resolved-date row uses the latest available complete origin-difference vector at or before resolved date minus seven days. Each split uses pre-cutoff rows with observed labels to fit exogenous centering and scaling.",
        "state_updates": "Parameters are estimated separately per crop using only outcomes resolved before the split cutoff. During evaluation the fixed-parameter filter updates through the issue day using labels already resolved by then, and forecasts seven calendar days ahead. Missing labels remain missing.",
        "validation_rows": len(validation), "test_rows": len(test),
        "statsmodels_version": version("statsmodels"), "fit_audit": audit,
        "elapsed_seconds": round(perf_counter() - start, 3),
    }
    (args.out / "protocol.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                                            encoding="utf-8")


if __name__ == "__main__":
    main()
