"""Compare crop-specific and pooled LightGBMs under the same fixed 2026 split."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from build_exact7_price_paper_tables import CROPS, block_range
from core import sha
from evaluate_exact7_pooled_lightgbm import CUT
from evaluate_exact7_price_levels import (
    DATE, KEY_COLUMNS, LAST, MARKET, REFERENCE, WEATHER, base, direct_models, fno, prepare,
)


ARCHIVE = base.ROOT / "model_results/four_crop_exact7_pooled_lightgbm_2026_v01"
TARGETS = {"level": "log_actual_price", "change": "y_current"}


def fit_predict(train, test, features, target):
    model = direct_models()["lightgbm"]
    model.fit(train[features], train[TARGETS[target]])
    pred = np.exp(model.predict(test[features]))
    return pred * test.origin_price.to_numpy() if target == "change" else pred


def metric_rows(book, columns):
    for crop, frame in [("전체", book), *((crop, book.loc[book.item.eq(crop)]) for crop in CROPS)]:
        carry = (frame.origin_price - frame.actual_price).abs().mean()
        for model in columns:
            error = frame[model] - frame.actual_price
            mae = error.abs().mean()
            yield {"item": crop, "model": model, "n": len(frame), "mae": mae,
                   "rmse": np.sqrt(error.pow(2).mean()), "mae_reduction_pct": 100 * (1 - mae / carry)}


def comparisons(book):
    pairs = [("pooled_change_weather", "origin_price"), ("separate_change_weather", "origin_price")]
    for arm in ("market", "weather"):
        pairs.extend((f"pooled_{target}_{arm}", f"separate_{target}_{arm}") for target in TARGETS)
        pairs.extend((f"{scope}_change_{arm}", f"{scope}_level_{arm}") for scope in ("pooled", "separate"))
    pairs.extend((f"{scope}_change_weather", f"{scope}_change_market") for scope in ("pooled", "separate"))
    for left, right in pairs:
        delta = (book[left] - book.actual_price).abs() - (book[right] - book.actual_price).abs()
        for days in (14, 28):
            lo, hi = block_range(book, delta, np.ones(len(book)), days, np.random.default_rng(83))
            yield {"candidate": left, "reference": right, "block_days": days, "mae_difference": delta.mean(),
                   "lower": lo, "upper": hi}


def score_training_scopes(train, test, weather):
    book = test[KEY_COLUMNS + ["origin_price"]].assign(actual_price=np.exp(test.log_actual_price))
    columns = ["origin_price"]
    for arm, features in (("market", MARKET), ("weather", MARKET + weather)):
        for target in TARGETS:
            pooled = f"pooled_{target}_{arm}"
            separate = f"separate_{target}_{arm}"
            book[pooled] = fit_predict(train, test, features, target)
            for crop in CROPS:
                in_crop = test.item.eq(crop)
                book.loc[in_crop, separate] = fit_predict(train.loc[train.item.eq(crop)], test.loc[in_crop],
                                                          features, target)
            columns.extend((pooled, separate))
    assert np.isfinite(book[columns]).all().all()
    return book, columns


@threadpool_limits.wrap(limits=2)
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    meta = json.loads((REFERENCE / "protocol.json").read_text(encoding="utf-8"))
    for source, key in ((fno.SOURCE, "reference_data_sha"), (base.OFFICIAL, "endpoint_price_sha"),
                        (WEATHER / "origin_weather.csv", "weather_sha")):
        if sha(source) != meta[key]:
            raise ValueError(f"Unexpected input snapshot: {source}")
    frames = []
    for crop in CROPS:
        rows, _, _ = prepare(crop, meta["fields"])
        frames.append(rows.assign(log_current_price=np.log(rows.origin_price)))
    data = pd.concat(frames, ignore_index=True)
    data["log_actual_price"] = data.log_current_price + data.y_current
    train = data.loc[data.resolved_at.lt(CUT)]
    test = data.loc[data[DATE].between(CUT, LAST)].reset_index(drop=True)
    assert train.resolved_at.max() < CUT <= test[DATE].min()
    assert (test.resolved_at - test[DATE]).eq(pd.Timedelta(days=7)).all()
    book, columns = score_training_scopes(train, test, meta["fields"])
    locked = pd.read_csv(ARCHIVE / "predictions.csv", parse_dates=[DATE, "resolved_at"], float_precision="round_trip")
    pd.testing.assert_frame_equal(book[KEY_COLUMNS], locked[KEY_COLUMNS])
    np.testing.assert_allclose(book.actual_price, locked.actual_price, rtol=0, atol=1e-9)
    np.testing.assert_allclose(book.pooled_change_weather, locked.predicted_price, rtol=0, atol=1e-10)
    metrics = pd.DataFrame(metric_rows(book, columns))
    bands = pd.DataFrame(comparisons(book))
    args.out.mkdir(parents=True, exist_ok=False)
    book.to_csv(args.out / "predictions.csv", index=False, encoding="utf-8-sig")
    metrics.to_csv(args.out / "metrics.csv", index=False, encoding="utf-8-sig")
    bands.to_csv(args.out / "paired_ranges.csv", index=False)
    protocol = {"cutoff": str(CUT.date()), "last_training_target": str(train.resolved_at.max().date()),
                "training_by_crop": train.item.value_counts().to_dict(), "test_origin_last": str(LAST.date()),
                "training_scope": "pooled versus crop-specific", "point_model": "fixed LightGBM median loss",
                "targets": TARGETS, "input_options": ["market + crop flags", "market + crop flags + weather"]}
    (args.out / "protocol.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(metrics.pivot(index="model", columns="item", values="mae").round(3).to_string(), flush=True)
    print(bands.loc[bands.block_days.eq(14)].round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
