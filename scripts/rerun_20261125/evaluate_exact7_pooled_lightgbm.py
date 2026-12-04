"""Fit one frozen four-crop LightGBM for the 2026 seven-day price forecast."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from build_exact7_price_paper_tables import CROPS, block_range
from build_exact7_peer_review_tables import ROOT as REVIEW_RESULTS
from core import sha
from evaluate_exact7_price_levels import DATE, KEY_COLUMNS, LAST, MARKET, REFERENCE, WEATHER, base, direct_models, fno, prepare


CUT = pd.Timestamp("2026-01-01")


def summary(book):
    model_error = (book.predicted_price - book.actual_price).abs()
    carry_error = (book.origin_price - book.actual_price).abs()
    return {"rows": len(book), "mae": model_error.mean(), "carry_mae": carry_error.mean(),
            "mae_reduction_pct": 100 * (1 - model_error.mean() / carry_error.mean())}


@threadpool_limits.wrap(limits=2)
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    meta = json.loads((REFERENCE / "protocol.json").read_text(encoding="utf-8"))
    for source, key in ((fno.SOURCE, "reference_data_sha"), (base.OFFICIAL, "endpoint_price_sha"),
                        (WEATHER / "origin_weather.csv", "weather_sha")):
        if sha(source) != meta[key]:
            raise ValueError(f"Input differs from the manuscript snapshot: {source}")
    weather = meta["fields"]
    features = MARKET + weather
    frames = []
    for crop in CROPS:
        frame, _, _ = prepare(crop, weather)
        frames.append(frame.assign(log_current_price=np.log(frame.origin_price)))
    data = pd.concat(frames, ignore_index=True)
    train = data.loc[data.resolved_at.lt(CUT)]
    test = data.loc[data[DATE].between(CUT, LAST)].reset_index(drop=True)
    assert train.resolved_at.max() < CUT <= test[DATE].min()
    assert (test.resolved_at - test[DATE]).eq(pd.Timedelta(days=7)).all()
    assert train.item.nunique() == test.item.nunique() == len(CROPS)
    model = direct_models()["lightgbm"]
    model.fit(train[features], train.y_current)
    book = test[KEY_COLUMNS + ["origin_price"]].assign(
        actual_price=test.origin_price * np.exp(test.y_current),
        predicted_price=test.origin_price * np.exp(model.predict(test[features])),
    )
    for crop in CROPS:
        review = pd.read_csv(REVIEW_RESULTS / f"{crop}_price_predictions.csv",
                             parse_dates=[DATE, "resolved_at"], float_precision="round_trip")
        locked = review.loc[review[DATE].ge(CUT)].reset_index(drop=True)
        scored = book.loc[book.item.eq(crop)].reset_index(drop=True)
        pd.testing.assert_frame_equal(scored[KEY_COLUMNS], locked[KEY_COLUMNS])
        np.testing.assert_allclose(scored.actual_price, locked.actual_price, rtol=0, atol=1e-9)
    metrics = pd.DataFrame([{"item": "전체", **summary(book)}, *(
        {"item": crop, **summary(book.loc[book.item.eq(crop)])} for crop in CROPS
    )])
    delta = (book.predicted_price - book.actual_price).abs() - (book.origin_price - book.actual_price).abs()
    intervals = []
    for days in (14, 28):
        lo, hi = block_range(book, delta, np.ones(len(book)), days, np.random.default_rng(83))
        intervals.append({"days": days, "difference": delta.mean(), "lower": lo, "upper": hi})
    args.out.mkdir(parents=True, exist_ok=False)
    book.to_csv(args.out / "predictions.csv", index=False, encoding="utf-8-sig")
    metrics.to_csv(args.out / "metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(intervals).to_csv(args.out / "paired_ranges.csv", index=False)
    model.booster_.save_model(str(args.out / "lightgbm.txt"))
    protocol = {
        "fits": 1, "input_features": features, "target": "log price change at exactly seven calendar days",
        "training_first_origin": str(train[DATE].min().date()), "training_rows": len(train),
        "last_training_target": str(train.resolved_at.max().date()),
        "test_first_origin": str(book[DATE].min().date()), "test_last_origin": str(book[DATE].max().date()),
        "summary": "MAE across all eligible crop-issue-date pairs", "baseline": "issue-date price",
    }
    (args.out / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(metrics.round(3).to_string(index=False), flush=True)
    print(pd.DataFrame(intervals).round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
