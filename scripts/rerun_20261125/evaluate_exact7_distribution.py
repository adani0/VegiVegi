"""Calibrate exact-day-seven forecast scores in 2025 and evaluate untouched 2026 outcomes."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm
import torch

from build_exact7_price_diff_panel import load_diff_panel
from evaluate_common_exact7_weather import KEYS, REFERENCE, WEATHER
from freeze_exact7_weather_panel import CROPS, DATE, ROOT
from summarize_direct_spike_2026 import metrics, select_alerts

OUT = ROOT / "model_results/four_crop_exact7_distribution_v01"
VALIDATION = REFERENCE.with_name("validation_predictions.csv")
VOLUME = "거래물량_kg"
PRICE = "가격_원kg"
Q = np.arange(1, 10) / 10
Z = norm.ppf(Q)
H = 7
CONTEXT = 128
VARIANTS = (
    "arima", "chronos_price", "chronos_volume", "chronos_volume_weather",
    "timesfm_separate", "timesfm_separate_weather", "timesfm_joint", "timesfm_joint_weather",
    "tirex_price", "tirex_change7",
)


def cohorts():
    val = pd.read_csv(VALIDATION, parse_dates=[DATE, "resolved_at"]).assign(split="validation")
    test = pd.read_csv(REFERENCE, parse_dates=[DATE, "resolved_at"]).assign(split="test")
    assert len(val) == 1191 and len(test) == 1099
    assert val.resolved_at.max() < test[DATE].min()
    columns = [*KEYS, "origin_price", "actual_price", "spike_label", "run_id", "split"]
    data = pd.concat([val[columns], test[columns]], ignore_index=True).sort_values(KEYS, ignore_index=True)
    assert (data.resolved_at - data[DATE]).eq(pd.Timedelta(days=H)).all()
    assert data.spike_label.eq(data.actual_price.ge(1.2 * data.origin_price)).all()
    return data


def arima_scores(panel, cohort):
    import evaluate_price_diffs_arima as arima

    parts = []
    for split, group in cohort.groupby("split"):
        arima.CUT = pd.Timestamp("2025-01-01" if split == "validation" else "2026-01-01")
        for crop, rows in group.groupby("item"):
            observations = panel.loc[panel.item.eq(crop)].set_index(DATE).sort_index()
            y, x, visible = arima.calendar_series(observations, cohort.resolved_at.max())
            fit, last, _ = arima.fit_price_model(y, x, arima.ORDERS["arima"])
            estimates = []
            for issue in rows[DATE]:
                if last < issue:
                    update = slice(last + arima.DAY, issue)
                    fit = fit.extend(y.loc[update], exog=x.loc[update])
                    last = issue
                window = slice(issue + arima.DAY, issue + H * arima.DAY)
                assert visible.loc[window].max() <= issue
                distribution = fit.get_forecast(steps=H, exog=x.loc[window])
                estimates.append((distribution.predicted_mean.iloc[-1], distribution.se_mean.iloc[-1]))
            center, scale = np.asarray(estimates).T
            assert (scale > 0).all()
            start = np.log(rows.origin_price)
            parts.append(rows.assign(
                forecast=np.exp(center), median_score=np.expm1(center - start),
                quantile_score=norm.sf((start + np.log(1.2) - center) / scale),
            ))
    return pd.concat(parts, ignore_index=True)


def quantile_score(quantiles, threshold):
    """Interpolate in normal-score space, extending either tail from two outer knots."""
    q = np.sort(np.asarray(quantiles, dtype=float))
    knots, inverses = np.unique(q, return_inverse=True)
    if len(knots) == 1:
        return float(threshold <= knots[0])
    z = np.bincount(inverses, weights=Z) / np.bincount(inverses)
    lo = np.searchsorted(knots, threshold).clip(1, len(knots) - 1) - 1
    at_threshold = z[lo] + (threshold - knots[lo]) * (z[lo + 1] - z[lo]) / (knots[lo + 1] - knots[lo])
    return float(norm.sf(at_threshold))


def score_frame(rows, forecasts):
    matrix = np.asarray(forecasts, dtype=float)
    assert matrix.shape == (len(rows), len(Q)) and np.isfinite(matrix).all()
    matrix.sort(axis=1)
    start = np.log(rows.origin_price.to_numpy())
    return rows.assign(
        forecast=np.exp(matrix[:, 4]), median_score=np.expm1(matrix[:, 4] - start),
        quantile_score=[quantile_score(q, t) for q, t in zip(matrix, start + np.log(1.2), strict=True)],
        **{f"log_q{int(percentile * 100)}": matrix[:, i] for i, percentile in enumerate(Q)},
    )


def predictor(variant):
    if variant.startswith("chronos"):
        from chronos import BaseChronosPipeline

        model = BaseChronosPipeline.from_pretrained("amazon/chronos-2", device_map="cpu")

        def predict(targets, covariates):
            inputs = [
                {"target": target[0], "past_covariates": extra}
                if extra else target
                for target, extra in zip(targets, covariates, strict=True)
            ]
            q, _ = model.predict_quantiles(inputs, prediction_length=H, quantile_levels=Q.tolist())
            return np.stack([item[:, H - 1, :].numpy() for item in q])

    elif variant.startswith("timesfm"):
        from timesfm3 import ModelConfig, TimesFM3Evaluator

        model = TimesFM3Evaluator(ModelConfig(
            checkpoint_path="google/timesfm-3.0-pytorch", device="cpu", per_core_batch_size=8,
        ))

        def predict(targets, covariates):
            extra = [np.stack(list(row.values())) if row else None for row in covariates]
            q = model.predict_batch(
                targets, horizon=H, past_only_covariates=extra,
                return_quantiles=True, use_symmetric_averaging=False, make_positive=False,
            )
            return np.stack([np.atleast_2d(item.quantiles).reshape(-1, H, len(Q))[:, H - 1, :] for item in q])

    else:
        from tirex import load_model

        model = load_model("NX-AI/TiRex", device="cpu", backend="torch")

        def predict(targets, covariates):
            q, _ = model.forecast(torch.from_numpy(np.stack(targets)[:, 0, :]), prediction_length=H)
            return np.asarray(q)[:, None, H - 1, :]

    return predict


def history_scores(variant, panel, cohort, folder):
    joint = variant.startswith("timesfm_joint")
    covariates = [VOLUME] if "volume" in variant else []
    if variant.endswith("weather"):
        covariates += WEATHER
    grid = pd.date_range(panel[DATE].min(), cohort[DATE].max())
    history = {}
    for crop, rows in panel.groupby("item"):
        daily = rows.set_index(DATE)[[PRICE, *covariates]].sort_index().reindex(grid).ffill()
        log_price = np.log(daily.pop(PRICE))
        daily[PRICE] = log_price.diff(H) if variant == "tirex_change7" else log_price
        if VOLUME in daily:
            daily[VOLUME] = np.log1p(daily[VOLUME])
        history[crop] = daily

    by_date = {date: rows for date, rows in cohort.groupby(DATE)}
    if joint:
        groups = [(date, tuple(CROPS)) for date in by_date]
    else:
        groups = list(zip(cohort[DATE], ((crop,) for crop in cohort.item), strict=True))
    cohort_index = cohort.set_index([DATE, "item"])
    model = predictor(variant)
    size = 8 if joint else 32
    for start in range(0, len(groups), size):
        path = folder / f"batch_{start:04d}.csv"
        if path.exists():
            continue
        batch = groups[start:start + size]
        targets, extras = [], []
        for date, crops in batch:
            end = grid.get_loc(date)
            past = slice(end + 1 - CONTEXT, end + 1)
            targets.append(np.stack([history[crop][PRICE].iloc[past] for crop in crops]).astype(np.float32))
            extras.append({
                f"{i}_{field}": history[crop][field].iloc[past].to_numpy(dtype=np.float32)
                for i, crop in enumerate(crops) for field in covariates
            })
        assert all(np.isfinite(arr).all() for arr in targets)
        assert all(np.isfinite(arr).all() for vals in extras for arr in vals.values())
        with torch.inference_mode():
            output = model(targets, extras)
        indices, quantiles = [], []
        for (date, crops), q in zip(batch, output, strict=True):
            for crop, row in zip(crops, q, strict=True):
                if (date, crop) in cohort_index.index:
                    indices.append((date, crop))
                    if variant == "tirex_change7":
                        row = row + np.log(cohort_index.loc[(date, crop), "origin_price"])
                    quantiles.append(row)
        rows = cohort_index.loc[indices].reset_index()
        frame = score_frame(rows, quantiles)
        frame.to_csv(path.with_suffix(".tmp"), index=False)
        path.with_suffix(".tmp").replace(path)
        print(variant, min(start + size, len(groups)), "/", len(groups), flush=True)
    files = sorted(folder.glob("batch_*.csv"))
    return pd.concat([pd.read_csv(file, parse_dates=[DATE, "resolved_at"]) for file in files], ignore_index=True)


def evaluate(variant, frame, cohort, folder):
    frame = frame.sort_values(KEYS, ignore_index=True)
    pd.testing.assert_frame_equal(frame[KEYS], cohort[KEYS])
    for column in ("origin_price", "actual_price"):
        np.testing.assert_allclose(frame[column], cohort[column], rtol=0, atol=1e-8)
    val = frame.loc[frame.split.eq("validation")]
    test = frame.loc[frame.split.eq("test")].copy()
    scores, thresholds = [], []
    for method in ("median_score", "quantile_score"):
        audit = select_alerts(val, test, variant, method, method, f"alert_{method}")
        thresholds.extend(audit)
        for crop, subset in [("전체", test), *test.groupby("item")]:
            measured = metrics(subset, subset[method].to_numpy(), subset[f"alert_{method}"].to_numpy(dtype=bool))
            scores.append(dict(model=variant, item=crop, method=method, **measured,
                               mae=(subset.forecast - subset.actual_price).abs().mean()))
    pd.DataFrame(scores).to_csv(folder / "metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(thresholds).to_csv(folder / "thresholds.csv", index=False, encoding="utf-8-sig")
    pd.concat([val, test], ignore_index=True).to_csv(folder / "predictions.csv", index=False, encoding="utf-8-sig")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("variant", choices=VARIANTS)
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    panel, _ = load_diff_panel()
    cohort = cohorts()
    folder = OUT / args.variant
    folder.mkdir(parents=True, exist_ok=True)
    if args.variant == "arima":
        frame = arima_scores(panel, cohort)
    else:
        frame = history_scores(args.variant, panel, cohort, folder)
    evaluate(args.variant, frame, cohort, folder)


if __name__ == "__main__":
    main()
