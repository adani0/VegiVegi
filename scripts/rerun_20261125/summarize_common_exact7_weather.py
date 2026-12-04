"""Summarize paired weather comparisons on the locked 2026 test cohort."""
import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from evaluate_common_exact7_weather import KEYS, REFERENCE, RUN
from freeze_exact7_weather_panel import CROPS, DATE


def read_forecasts(model, arm):
    if model == "timesfm3":
        folder = RUN / "timesfm3"
        variant = "price" if arm == "control" else "weather"
        files = [folder / f"predictions_{variant}.csv"]
    elif model == "qwen":
        files = [RUN / f"qwen_{arm}" / "predictions.csv"]
    else:
        files = [RUN / model / f"{crop}_{arm}.csv" for crop in CROPS]
    return pd.concat([pd.read_csv(f, parse_dates=[DATE, "resolved_at"]) for f in files]).rename(
        columns={"qwen": "forecast"}
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("models", nargs="+")
    args = p.parse_args()
    test = pd.read_csv(REFERENCE, parse_dates=[DATE, "resolved_at"])
    parts = []
    for model in args.models:
        for arm in ("control", "weather"):
            forecasts = read_forecasts(model, arm)
            columns = ["actual_price", "origin_price"]
            data = test.merge(forecasts[[*KEYS, *columns, "forecast"]], on=KEYS,
                              how="outer", validate="one_to_one", suffixes=("", "_from_model"))
            assert len(data) == 1099 and np.isfinite(data.forecast).all()
            for name in columns:
                np.testing.assert_allclose(data[name], data[f"{name}_from_model"], rtol=0, atol=1e-8)
            groups = [("전체", data), *data.groupby("item")]
            for crop, sample in groups:
                error = sample.forecast - sample.actual_price
                score = sample.forecast / sample.origin_price - 1
                target = sample.spike_label
                hits = score.ge(.2) & target.eq(1)
                parts.append(dict(model=model, arm=arm, item=crop, n=len(sample),
                                  mae=error.abs().mean(), rmse=np.sqrt(error.pow(2).mean()),
                                  ap=average_precision_score(target, score), auc=roc_auc_score(target, score),
                                  detected_episodes=len(sample.loc[hits, ["item", "run_id"]].drop_duplicates()),
                                  total_episodes=len(sample.loc[target.eq(1), ["item", "run_id"]].drop_duplicates()),
                                  false_alerts=int((score.ge(.2) & target.eq(0)).sum())))
    table = pd.DataFrame(parts)
    path = RUN / ("metrics.csv" if len(args.models) == 8 else "metrics_partial.csv")
    table.to_csv(path, index=False, encoding="utf-8-sig")
    print(table.loc[table.item.eq("전체")].to_string(index=False))


if __name__ == "__main__":
    main()
