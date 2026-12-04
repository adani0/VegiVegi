"""Verify a common price test set and score all six difference-feature forecasts."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from build_exact7_price_paper_tables import block_range
from freeze_exact7_weather_panel import CROPS, DATE, ROOT
from build_exact7_price_diff_panel import PANEL, load_diff_panel


LOCKED = ROOT / "model_results/four_crop_exact7_frozen_paper_v01/fixed_2026_predictions.csv"
CANDIDATES = {
    "arima_sarima": ("arima", "sarima"),
    "neuralprophet": ("neuralprophet",),
    "xgboost": ("xgboost",),
    "qwen": ("qwen",),
    "fno": ("fno",),
}
KEYS = ["item", DATE, "resolved_at"]
PRICES = ["origin_price", "actual_price"]
READ = dict(parse_dates=[DATE, "resolved_at"], float_precision="round_trip")


def checked_predictions(path, book):
    pred = pd.read_csv(path, **READ).sort_values(KEYS, ignore_index=True)
    assert len(pred) == len(book) and not pred.duplicated(KEYS).any()
    pd.testing.assert_frame_equal(pred[KEYS], book[KEYS], check_dtype=False)
    np.testing.assert_allclose(pred[PRICES], book[PRICES], rtol=0, atol=1e-8)
    return pred


def attach_predictions(root, book):
    names = []
    controls = []
    for folder, variants in CANDIDATES.items():
        directory = root / folder
        pred = checked_predictions(directory / "predictions.csv", book)
        control_path = (root / "arima_sarima_controls" / "predictions.csv" if folder == "arima_sarima"
                        else directory / "no_new_diffs_predictions.csv")
        if control_path.is_file():
            control = checked_predictions(control_path, book)
            for name in variants:
                original_name = f"{name}_no_added_diffs" if folder == "arima_sarima" else f"{name}_no_new_diffs"
                if original_name in control:
                    pred[f"{name}_no_added_diffs"] = control[original_name]
        extras = [f"{name}_no_added_diffs" for name in variants if f"{name}_no_added_diffs" in pred]
        values = pred[[*variants, *extras]]
        assert values.gt(0).all().all() and np.isfinite(values.to_numpy()).all()
        book = book.join(values, validate="one_to_one")
        names.extend(variants)
        controls.extend(extras)
    return book, names, controls


def measures(book, definitions):
    for crop, frame in [("전체", book), *((crop, book.loc[book.item.eq(crop)]) for crop in CROPS)]:
        carry_mae = (frame.origin_price - frame.actual_price).abs().mean()
        for model in definitions:
            residual = frame[model] - frame.actual_price
            mae = residual.abs().mean()
            trend = frame[model] - frame.origin_price
            true_trend = frame.actual_price - frame.origin_price
            yield {"item": crop, "model": model, "n": len(frame), "mae": mae,
                   "rmse": np.sqrt(residual.pow(2).mean()), "bias": residual.mean(),
                   "direction_accuracy": trend.gt(0).eq(true_trend.gt(0)).mean(),
                   "mae_reduction_pct_vs_carry": 100 * (1 - mae / carry_mae)}


def paired(book, model, reference):
    errors = (book[model] - book.actual_price).abs() - (book[reference] - book.actual_price).abs()
    for days in (14, 28):
        low, high = block_range(book, errors, np.ones(len(book)), days, np.random.default_rng(83))
        yield {"model": model, "reference": reference, "block_days": days, "n": len(book),
               "mae_difference": errors.mean(), "lower": low, "upper": high}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", required=True, type=Path)
    args = parser.parse_args()
    book = pd.read_csv(LOCKED, **READ)[KEYS + PRICES].sort_values(KEYS, ignore_index=True)
    assert len(book) == 1099 and (book.resolved_at - book[DATE]).eq(pd.Timedelta(days=7)).all()
    panel, meta = load_diff_panel()
    sample = book.merge(panel[["item", DATE, "target_price", *meta["new_columns"]]], on=["item", DATE],
                        how="left", validate="one_to_one")
    assert np.isfinite(sample[meta["new_columns"]].to_numpy()).all()
    np.testing.assert_allclose(sample.actual_price, sample.target_price, rtol=0, atol=1e-8)
    book, models, controls = attach_predictions(args.runs, book)
    assert len(models) == 6
    scores = pd.DataFrame(measures(book, ["origin_price", *models, *controls]))
    comparisons = [(model, "origin_price") for model in models]
    comparisons.extend((name.removesuffix("_no_added_diffs"), name) for name in controls)
    effects = pd.DataFrame([row for model, reference in comparisons for row in paired(book, model, reference)])
    book.to_csv(args.runs / "matched_predictions.csv", index=False, encoding="utf-8-sig")
    scores.to_csv(args.runs / "scorecard.csv", index=False, encoding="utf-8-sig")
    effects.to_csv(args.runs / "paired_differences.csv", index=False)
    metadata = {
        "panel": str(PANEL.relative_to(ROOT)), "panel_sha256": meta["sha256"], "matched_rows": len(book),
        "models": models, "paired_difference_controls": controls,
        "train_end_target": "2025-12-31", "first_test_origin": str(book[DATE].min().date()),
        "last_test_origin": str(book[DATE].max().date()),
    }
    (args.runs / "summary_protocol.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(scores.loc[scores.item.eq("전체")].sort_values("mae").round(3).to_string(index=False))


if __name__ == "__main__":
    main()
