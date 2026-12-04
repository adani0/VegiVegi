"""Fixed-sample exact-seven-day benchmark for the official TimesFM 3.0 checkpoint."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from freeze_exact7_weather_panel import CROPS, DATE, ROOT, load_frozen_panel

WEATHER = ["temp_mean_c_mean_7d_lag3", "rain_reported_sum_7d_lag3"]
SOURCE = ROOT / "model_results/four_crop_exact7_direct_spike_2026_v01/test_predictions.csv"


def main():
    from timesfm3 import ModelConfig, TimesFM3Evaluator

    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="google/timesfm-3.0-pytorch")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--arm", choices=["price", "weather"], required=True)
    parser.add_argument("--separate", action="store_true")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    panel, _ = load_frozen_panel()
    test = pd.read_csv(SOURCE, parse_dates=[DATE, "resolved_at"])
    assert len(test) == 1099 and not test.duplicated(["item", DATE]).any()
    assert (test.resolved_at - test[DATE]).eq(pd.Timedelta(days=7)).all()
    grid = pd.date_range(panel[DATE].min(), test[DATE].max())
    columns = ["가격_원kg", *WEATHER]
    series = {
        crop: rows.set_index(DATE)[columns].reindex(grid).ffill()
        for crop, rows in panel.groupby("item")
    }
    prices = np.stack([np.log(series[crop][columns[0]]) for crop in CROPS])
    weather = np.concatenate([series[crop][WEATHER].to_numpy().T for crop in CROPS])
    days = pd.DatetimeIndex(test[DATE].unique()).sort_values()
    indices = grid.get_indexer(days)
    context = 128
    assert indices.min() >= context - 1
    forecaster = TimesFM3Evaluator(ModelConfig(
        checkpoint_path=args.checkpoint, device="cpu", per_core_batch_size=8
    ))
    out = ROOT / "model_results/four_crop_exact7_timesfm3_v01"
    if args.separate:
        out = out.with_name("four_crop_exact7_timesfm3_separate_v01")
    if args.out is not None:
        out = args.out
    out.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(days), 8):
        dates = days[start:start + 8]
        path = out / f"{args.arm}_{dates[0]:%Y%m%d}.csv"
        if path.exists():
            continue
        windows = [slice(i + 1 - context, i + 1) for i in indices[start:start + 8]]
        inputs = [prices[:, w].astype(np.float32) for w in windows]
        cov = [weather[:, w].astype(np.float32) for w in windows] if args.arm == "weather" else None
        rows = []
        if args.separate:
            for crop_index, crop in enumerate(CROPS):
                crop_inputs = [values[crop_index] for values in inputs]
                crop_cov = [values[2 * crop_index:2 * crop_index + 2] for values in cov] if cov is not None else None
                predictions = forecaster.predict_batch(
                    crop_inputs, horizon=7, past_only_covariates=crop_cov, return_quantiles=False,
                    use_symmetric_averaging=False, make_positive=False,
                )
                for date, prediction in zip(dates, predictions, strict=True):
                    log_price = np.asarray(prediction.forecast).reshape(-1)[6]
                    rows.append({"item": crop, DATE: date, "forecast": float(np.exp(log_price))})
        else:
            predictions = forecaster.predict_batch(
                inputs, horizon=7, past_only_covariates=cov, return_quantiles=False,
                use_symmetric_averaging=False, make_positive=False,
            )
            for date, prediction in zip(dates, predictions, strict=True):
                for crop, log_price in zip(CROPS, prediction.forecast[:, 6], strict=True):
                    rows.append({"item": crop, DATE: date, "forecast": float(np.exp(log_price))})
        pending = path.with_suffix(".tmp")
        pd.DataFrame(rows).to_csv(pending, index=False)
        pending.replace(path)
        print(args.arm, dates[-1].date(), flush=True)

    forecasts = pd.concat([pd.read_csv(file, parse_dates=[DATE]) for file in sorted(out.glob(f"{args.arm}_2*.csv"))])
    merged = test.merge(forecasts, on=["item", DATE], how="left", validate="one_to_one")
    assert merged.forecast.gt(0).all() and np.isfinite(merged.forecast).all()
    estimates = {"ARIMA_diffs": merged.origin_price * (1 + merged.price_arima), f"TimesFM3_{args.arm}": merged.forecast}
    rows = []
    for name, forecast in estimates.items():
        score = forecast / merged.origin_price - 1
        error = forecast - merged.actual_price
        for crop in ["전체", *CROPS]:
            keep = np.ones(len(merged), dtype=bool) if crop == "전체" else merged.item.eq(crop)
            y, s = merged.spike_label[keep], score[keep]
            alerts = s.ge(0.20)
            rows.append(dict(model=name, item=crop, n=len(y), mae=error[keep].abs().mean(),
                             rmse=np.sqrt(error[keep].pow(2).mean()), ap=average_precision_score(y, s),
                             auc=roc_auc_score(y, s), hits=int((alerts & y.eq(1)).sum()),
                             false_alerts=int((alerts & y.eq(0)).sum()),
                             episodes=merged.loc[s.index[alerts & y.eq(1)], "run_id"].nunique()))
    pd.DataFrame(rows).to_csv(out / f"metrics_{args.arm}.csv", index=False)
    merged[["item", DATE, "resolved_at", "actual_price", "origin_price", "spike_label", "run_id", "forecast"]].to_csv(
        out / f"predictions_{args.arm}.csv", index=False
    )


if __name__ == "__main__":
    main()
