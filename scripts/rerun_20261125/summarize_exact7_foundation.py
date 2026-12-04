"""Compare locked ARIMA with zero-shot foundation model price forecasts."""
import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from evaluate_exact7_foundation import CHECKPOINTS, DATE, KEYS, OUT, REFERENCE, ROOT


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("models", nargs="+", choices=CHECKPOINTS)
    args = cli.parse_args()
    test = pd.read_csv(REFERENCE, parse_dates=[DATE, "resolved_at"]).sort_values(KEYS).reset_index(drop=True)
    estimates = {"ARIMA": test.origin_price * (1 + test.price_arima)}
    previous = ROOT / "model_results/four_crop_exact7_common_weather_v01/timesfm3/predictions_price.csv"
    files = {"TimesFM-3": previous, **{m: OUT / f"{m}_predictions.csv" for m in args.models}}
    for name, path in files.items():
        frame = pd.read_csv(path, parse_dates=[DATE, "resolved_at"]).sort_values(KEYS).reset_index(drop=True)
        pd.testing.assert_frame_equal(test[KEYS], frame[KEYS])
        np.testing.assert_allclose(test[["actual_price","origin_price"]], frame[["actual_price","origin_price"]],
                                   atol=1e-8, rtol=0)
        estimates[name] = frame.forecast
    metrics = []
    for name, forecast in estimates.items():
        data = test.assign(error=forecast - test.actual_price, score=forecast / test.origin_price - 1)
        for crop, rows in [("전체", data), *data.groupby("item")]:
            positive = rows.spike_label.eq(1)
            alert = rows.score.ge(.2)
            event_keys = ["item", "run_id"]
            metrics.append({
                "model": name, "item": crop, "n": len(rows), "mae": rows.error.abs().mean(),
                "rmse": np.sqrt(rows.error.pow(2).mean()),
                "ap": average_precision_score(positive, rows.score), "roc_auc": roc_auc_score(positive, rows.score),
                "detected_episodes": len(rows.loc[positive & alert, event_keys].drop_duplicates()),
                "total_episodes": len(rows.loc[positive, event_keys].drop_duplicates()),
                "false_alerts": int((alert & ~positive).sum()),
            })
    result = pd.DataFrame(metrics)
    result.to_csv(OUT / "metrics.csv", index=False, encoding="utf-8-sig")
    print(result.loc[result.item.eq("전체")].to_string(index=False))


if __name__ == "__main__":
    main()
