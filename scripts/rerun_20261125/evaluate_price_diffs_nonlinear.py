"""Fit XGBoost or FNO on the fixed 2026 price test with trading-day differences."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch

from audit_exact7_pooled_vs_crop import metric_rows
from build_exact7_price_diff_panel import DIFF_COLUMNS, PANEL, load_diff_panel
from evaluate_exact7_pooled_lightgbm import CUT
from evaluate_exact7_price_levels import DATE, KEY_COLUMNS, LAST, MARKET, fno, lgb
from freeze_exact7_weather_panel import CROPS, ROOT
from paired_origin_weather_release import prepare_release


LOCKED = ROOT / "model_results/four_crop_exact7_frozen_paper_v01/fixed_2026_predictions.csv"
MEDIAN_INDEX = np.flatnonzero(np.isclose(lgb.QUANTILES, .5)).item()
XGBOOST_PARAMETERS = {
    "objective": "reg:quantileerror", "quantile_alpha": .5, "tree_method": "hist",
    "max_depth": 4, "min_child_weight": 20, "n_estimators": 300, "learning_rate": .035,
    "reg_lambda": 1., "n_jobs": 2, "random_state": 52,
}


def prepare(panel, path, weather_fields):
    panel.to_csv(path, index=False)
    rows, _, weather_seq = prepare_release(path, weather_fields)
    rows = rows.reset_index(drop=True)
    rows["log_current_price"] = np.log(rows.origin_price)
    rows[DIFF_COLUMNS] = panel.set_index(DATE)[DIFF_COLUMNS].reindex(rows[DATE]).to_numpy()
    assert np.isfinite(rows[DIFF_COLUMNS]).all().all()
    positions = pd.Index(panel[DATE]).get_indexer(rows[DATE])
    assert (positions >= fno.WINDOW - 1).all()
    window = positions[:, None] + np.arange(1 - fno.WINDOW, 1)
    assert np.array_equal(panel[DATE].to_numpy()[window[:, -1]], rows[DATE].to_numpy())
    series = panel.assign(log_current_price=np.log(panel["가격_원kg"]))
    extra = series[["log_current_price", *DIFF_COLUMNS]].to_numpy(dtype=np.float32)[window]
    with_weather = weather_seq[rows.feature_index.to_numpy()]
    control_sequence = np.concatenate([with_weather, extra[:, :, :1]], axis=-1)
    sequence = np.concatenate([control_sequence, extra[:, :, 1:]], axis=-1)
    return rows, sequence, control_sequence


def forecast_xgboost(train, test, weather_fields):
    from xgboost import XGBRegressor

    common = MARKET + weather_fields
    fitted = {}
    for name, fields in (("xgboost", common + DIFF_COLUMNS), ("xgboost_no_added_diffs", common)):
        model = XGBRegressor(**XGBOOST_PARAMETERS)
        model.fit(train[fields], train.y_current)
        fitted[name] = test.origin_price.to_numpy() * np.exp(model.predict(test[fields]).astype(np.float64))
    return fitted


def forecast_fno(train, test, with_diffs, control):
    fitted = {}
    for name, windows in (("fno", with_diffs), ("fno_no_added_diffs", control)):
        train_seq, test_seq = fno.normalized(windows, train.index.to_numpy(), test.index.to_numpy())
        _, quantiles = fno.fit(train_seq, test_seq, train.y_current.to_numpy(), test.current_cut.to_numpy(),
                               "quantile", return_quantiles=True)
        fitted[name] = test.origin_price.to_numpy() * np.exp(quantiles[:, MEDIAN_INDEX].astype(np.float64))
    return fitted


@threadpool_limits.wrap(limits=2)
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", required=True, choices=["xgboost", "fno"])
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    torch.set_num_threads(2)
    panel, manifest = load_diff_panel()
    weather_fields = manifest["weather_columns"]
    locked = pd.read_csv(LOCKED, parse_dates=[DATE, "resolved_at"], float_precision="round_trip")
    parts, audit = [], []
    with TemporaryDirectory(prefix="crop-price-diffs-") as temp:
        for crop in CROPS:
            crop_panel = panel.loc[panel.item.eq(crop)].sort_values(DATE, ignore_index=True)
            rows, sequence, control = prepare(crop_panel, Path(temp) / f"{crop}.csv.gz", weather_fields)
            train = rows.loc[rows.resolved_at.lt(CUT)]
            test = rows.loc[rows[DATE].between(CUT, LAST)]
            assert train.resolved_at.max() < CUT <= test[DATE].min()
            values = (forecast_xgboost(train, test, weather_fields) if args.model == "xgboost"
                      else forecast_fno(train, test, sequence, control))
            assert all(np.isfinite(values[name]).all() and (values[name] > 0).all() for name in values)
            part = test[KEY_COLUMNS + ["origin_price"]].assign(actual_price=test.endpoint_price, **values)
            expected = locked.loc[locked.item.eq(crop)].reset_index(drop=True)
            pd.testing.assert_frame_equal(part[KEY_COLUMNS].reset_index(drop=True), expected[KEY_COLUMNS])
            np.testing.assert_allclose(part.actual_price, expected.actual_price, rtol=0, atol=1e-9)
            parts.append(part)
            audit.append({"item": crop, "train_n": len(train), "test_n": len(test),
                          "first_train_origin": str(train[DATE].min().date()),
                          "last_train_target": str(train.resolved_at.max().date())})
            print(f"{crop}: {args.model} with and without four added differences scored", flush=True)
    merged = pd.concat(parts, ignore_index=True)
    assert len(merged) == len(locked) == 1099 and sum(row["train_n"] for row in audit) == 12048
    args.out.mkdir(parents=True, exist_ok=False)
    merged.to_csv(args.out / "predictions.csv", index=False, encoding="utf-8-sig")
    metric = pd.DataFrame(metric_rows(merged, ["origin_price", *values]))
    metric.to_csv(args.out / "metrics.csv", index=False, encoding="utf-8-sig")
    settings = (XGBOOST_PARAMETERS if args.model == "xgboost" else
                {"window_trades": fno.WINDOW, "seeds": fno.SEEDS, "epochs": fno.EPOCHS,
                 "modes": fno.ARM.modes, "quantiles": lgb.QUANTILES.tolist()})
    protocol = {
        "data": str(PANEL.relative_to(ROOT)), "data_sha256": manifest["sha256"],
        "model": args.model, "version": version("xgboost" if args.model == "xgboost" else "torch"),
        "scope": "one model per crop", "target": "log ratio of observed exact-day-7 price to current price",
        "fixed_test_issue_first": str(CUT.date()), "fixed_test_issue_last": str(LAST.date()),
        "added_variables": DIFF_COLUMNS, "weather_variables": weather_fields, "settings": settings,
        "control": "same settings and inputs apart from the four added difference columns",
        "cohorts": audit,
    }
    (args.out / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(metric.loc[metric.item.eq("전체")].round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
