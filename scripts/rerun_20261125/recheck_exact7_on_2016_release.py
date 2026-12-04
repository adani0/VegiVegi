"""Recheck the price comparisons on the rebuilt 2016–2026 shipment dataset."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from audit_exact7_pooled_vs_crop import comparisons, fit_predict, metric_rows, score_training_scopes
from build_exact7_price_paper_tables import CROPS
from evaluate_exact7_pooled_lightgbm import CUT
from evaluate_exact7_price_levels import DATE, KEY_COLUMNS, LAST, MARKET, base
from paired_origin_weather_release import WEATHER, prepare_release
from freeze_exact7_weather_panel import PANEL, load_frozen_panel


WEATHER_INPUTS = [f"{column}_lag3" for column in WEATHER]
ROLLING_START = pd.Timestamp("2020-01-01")


def read_crop(path):
    frame, _, _ = prepare_release(path, WEATHER_INPUTS)
    frame = frame.reset_index(drop=True)
    trades = pd.read_csv(path, usecols=[DATE, "가격_원kg"], parse_dates=[DATE], float_precision="round_trip")
    price = trades.set_index(DATE)["가격_원kg"]
    assert price.index.min() == pd.Timestamp("2016-01-05")
    assert price.index.max() == pd.Timestamp("2026-12-01")
    expected = price.reindex(frame.resolved_at).to_numpy()
    np.testing.assert_allclose(frame.endpoint_price, expected, rtol=0, atol=1e-9)
    assert (frame.resolved_at - frame[DATE]).eq(pd.Timedelta(days=7)).all()
    assert np.isfinite(frame[WEATHER_INPUTS]).all().all()
    return frame.assign(log_current_price=np.log(frame.origin_price), log_actual_price=np.log(frame.endpoint_price))


def read_frozen_crops():
    panel, manifest = load_frozen_panel()
    assert WEATHER_INPUTS == manifest["weather_columns_for_common_point_forecast"]
    with TemporaryDirectory(prefix="exact7-crop-input-") as directory:
        frames = {}
        for crop in CROPS:
            path = Path(directory) / f"{crop}_release.csv.gz"
            panel.loc[panel.item.eq(crop)].to_csv(path, index=False)
            frames[crop] = read_crop(path)
    return frames, manifest


def rolling_predictions(frames):
    columns = ["origin_price", "level_market", "change_market", "level_weather", "change_weather"]
    parts, audit = [], []
    for crop, rows in frames.items():
        for quarter in pd.date_range(ROLLING_START, LAST, freq="QS"):
            train = rows.loc[rows.resolved_at.lt(quarter)]
            test = rows.loc[rows[DATE].ge(quarter) & rows[DATE].lt(quarter + pd.DateOffset(months=3))]
            assert train.resolved_at.max() < quarter <= test[DATE].min()
            pred = test[KEY_COLUMNS + ["origin_price"]].assign(actual_price=test.endpoint_price)
            for arm, features in (("market", MARKET), ("weather", MARKET + WEATHER_INPUTS)):
                for target in ("level", "change"):
                    pred[f"{target}_{arm}"] = fit_predict(train, test, features, target)
            parts.append(pred)
            audit.append({"item": crop, "quarter": quarter, "train_rows": len(train),
                          "last_train_target": train.resolved_at.max(), "test_rows": len(test)})
        print(f"{crop}: completed quarterly comparisons", flush=True)
    merged = pd.concat(parts, ignore_index=True)
    assert np.isfinite(merged[columns]).all().all()
    return merged, columns, audit


@threadpool_limits.wrap(limits=2)
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    frames, manifest = read_frozen_crops()
    all_rows = pd.concat(frames.values(), ignore_index=True)
    train = all_rows.loc[all_rows.resolved_at.lt(CUT)]
    test = all_rows.loc[all_rows[DATE].between(CUT, LAST)].reset_index(drop=True)
    assert train.resolved_at.max() < CUT <= test[DATE].min()
    fixed, fixed_columns = score_training_scopes(train, test, WEATHER_INPUTS)
    fixed_metrics = pd.DataFrame(metric_rows(fixed, fixed_columns))
    fixed_ranges = pd.DataFrame(comparisons(fixed))
    fixed.to_csv(args.out / "fixed_2026_predictions.csv", index=False, encoding="utf-8-sig")
    fixed_metrics.to_csv(args.out / "fixed_2026_metrics.csv", index=False, encoding="utf-8-sig")
    fixed_ranges.to_csv(args.out / "fixed_2026_ranges.csv", index=False)
    print(f"training rows={len(train)}; testing rows={len(test)}", flush=True)
    print(fixed_metrics.pivot(index="model", columns="item", values="mae").round(3).to_string(), flush=True)
    roll, roll_columns, audit = rolling_predictions(frames)
    annual = [{"year": year, **record} for year, group in roll.groupby(roll[DATE].dt.year)
              for record in metric_rows(group, roll_columns)]
    roll.to_csv(args.out / "rolling_predictions.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(annual).to_csv(args.out / "rolling_annual_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(metric_rows(roll, roll_columns)).to_csv(args.out / "rolling_all_metrics.csv",
                                                        index=False, encoding="utf-8-sig")
    pd.DataFrame(audit).to_csv(args.out / "rolling_fit_audit.csv", index=False, encoding="utf-8-sig")
    protocol = {
        "source": str(PANEL.relative_to(base.ROOT)),
        "source_sha256": manifest["sha256"],
        "training_first_origin": str(train[DATE].min().date()),
        "fixed_train_rows": len(train), "fixed_last_training_target": str(train.resolved_at.max().date()),
        "fixed_test_first_origin": str(test[DATE].min().date()), "fixed_test_last_origin": str(test[DATE].max().date()),
        "rolling_first_quarter": str(ROLLING_START.date()), "rolling_quarters": len(audit) // len(CROPS),
        "price_target": "observed wholesale price exactly seven calendar days after issue",
        "weather": "existing causally filled shipment-weighted values, ending three calendar days before issue",
    }
    (args.out / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n",
                                          encoding="utf-8")


if __name__ == "__main__":
    main()
