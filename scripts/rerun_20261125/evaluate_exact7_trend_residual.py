"""Evaluate direction and past-calibrated upper-tail alerts from a price forecast."""
import argparse
import json
from pathlib import Path

from lightgbm import LGBMRegressor
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, balanced_accuracy_score

from core import sha
from window_anomaly_fixed_fpr import cutoff
from window_external_cohort import DATE, KEYS, PRICE


ROOT = Path(__file__).resolve().parents[2]
PRICE_LEVELS = ROOT / "model_results/four_crop_exact7_price_levels_v02"
PAPER = ROOT / "model_results/four_crop_weather_multiyear_v01"
MARKET_PANEL = ROOT / "data/at_market_rebuilt_exact7_v01/full_panel/national_exact7_with_market_features.csv"
CROPS = ("배추", "무", "양파", "대파")
IDENTITY = KEYS + ["resolved_at", "spike_label", "run_id"]
LIMIT = np.log(1.2)
QUANTILE = .9
BUDGET = .10
METHODS = ("recent_move", "fno_trend", "fno_smoothed_trend", "fno_residual_vol",
           "fno_residual_lgbm", "same_fit_fno_tail", "trend_tail_average", "paper_fno_weather")
CONDITIONS = ("fno_trend", "recent_move", "recent_volatility", "volume_ratio", "year_sin", "year_cos")
FIRST_RESIDUAL_SCORE_YEAR = 2023
FIRST_EVAL_YEAR = 2024
LAST_YEAR = 2026


def load(crop, panel):
    forecasts = pd.read_csv(PRICE_LEVELS / f"{crop}_predictions.csv",
                            parse_dates=[DATE, "resolved_at"], float_precision="round_trip")
    original = pd.read_csv(PAPER / crop / "evaluation_predictions.csv",
                           parse_dates=[DATE, "resolved_at"], float_precision="round_trip")
    pd.testing.assert_frame_equal(forecasts[IDENTITY], original[IDENTITY])
    book = forecasts.assign(same_fit_fno_tail=forecasts.fno_tail_weather,
                            paper_fno_weather=original.fno_weather,
                            alert_paper_fno_weather=original.alert_fno_weather).set_index(DATE)
    assert book.index.is_monotonic_increasing and book.index.is_unique
    history = panel.loc[panel.item.eq(crop)].set_index(DATE).sort_index()
    np.testing.assert_allclose(book.origin_price, history.loc[book.index, PRICE], atol=1e-9, rtol=0)
    log_price = np.log(history[PRICE])
    lagged = log_price.reindex(book.index - pd.Timedelta(days=7), method="ffill")
    book["recent_move"] = np.log(book.origin_price) - lagged.to_numpy()
    book["recent_volatility"] = log_price.diff().rolling(28, min_periods=14).std().reindex(book.index)
    book["volume_ratio"] = np.log(history.volume_vs_past28.where(history.volume_vs_past28.gt(0))).reindex(book.index)
    year_angle = 2 * np.pi * (book.index.dayofyear - 1) / 365.25
    book["year_sin"], book["year_cos"] = np.sin(year_angle), np.cos(year_angle)

    book["actual_move"] = np.log(book.actual_price / book.origin_price)
    book["fno_trend"] = np.log(book.fno_weather / book.origin_price)
    book["fno_smoothed_trend"] = book.fno_trend.rolling("7D", min_periods=1).mean()
    book["ridge_trend"] = np.log(book.ridge_market / book.origin_price)
    book["residual"] = book.actual_move - book.fno_trend
    assert np.isfinite(book[["recent_move", "recent_volatility", "residual"]]).all().all()
    assert np.array_equal(book.actual_move.ge(LIMIT), book.spike_label.eq(1))
    return book


def direction(book, crop):
    labels = book.actual_move.gt(0)
    values = []
    for name in ("recent_move", "ridge_trend", "fno_trend", "fno_smoothed_trend"):
        move = book[name]
        price = book.origin_price * np.exp(move)
        values.append({
            "item": crop, "method": name, "n": len(book),
            "balanced_direction_accuracy": balanced_accuracy_score(labels, move.gt(0)),
            "direction_accuracy": np.mean(labels == move.gt(0)),
            "price_pearson": book.actual_price.corr(price),
            "move_spearman": book.actual_move.corr(move, method="spearman"),
            "price_mae": (book.actual_price - price).abs().mean(),
        })
    return values


def residual_scores(book):
    results, audit = [], []
    for year in range(FIRST_RESIDUAL_SCORE_YEAR, LAST_YEAR + 1):
        start = pd.Timestamp(year, 1, 1)
        train = book.loc[book.resolved_at.lt(start)]
        test = book.loc[book.index.year == year].copy()
        assert train.resolved_at.max() < test.index.min()
        floor = max(.001, train.recent_volatility.quantile(.1))
        scaled_residual = train.residual / train.recent_volatility.clip(lower=floor)
        upper = scaled_residual.quantile(QUANTILE)
        test["fno_residual_vol"] = test.fno_trend + upper * test.recent_volatility.clip(lower=floor)
        booster = LGBMRegressor(objective="quantile", alpha=QUANTILE,
                                n_estimators=120, num_leaves=5, min_child_samples=25,
                                learning_rate=.035, reg_lambda=1., n_jobs=1,
                                random_state=52, verbosity=-1, deterministic=True, force_col_wise=True)
        booster.fit(train[list(CONDITIONS)], train.residual)
        test["fno_residual_lgbm"] = test.fno_trend + booster.predict(test[list(CONDITIONS)])
        results.append(test)
        audit.append({"item": test.item.iloc[0], "year": year, "training_n": len(train),
                      "last_train_target": train.resolved_at.max(), "first_scored_date": test.index.min()})
    return pd.concat(results), audit


def decisions(book, crop):
    test_years, calibrations = [], []
    for year in range(FIRST_EVAL_YEAR, LAST_YEAR + 1):
        start = pd.Timestamp(year, 1, 1)
        past = book.loc[(book.index.year == year - 1) & book.resolved_at.lt(start)].copy()
        test = book.loc[book.index.year == year].copy()
        references = {name: np.sort(past[name].to_numpy()) for name in ("fno_trend", "same_fit_fno_tail")}
        for frame in (past, test):
            ranks = [np.searchsorted(reference, frame[name], side="right") / len(reference)
                     for name, reference in references.items()]
            frame["trend_tail_average"] = (ranks[0] + ranks[1]) / 2
        negative = past.loc[past.spike_label.eq(0)]
        for model in METHODS:
            if model == "paper_fno_weather":
                continue
            assert np.isfinite(negative[model]).all() and np.isfinite(test[model]).all()
            threshold, prior_false = cutoff(negative[model].to_numpy(), BUDGET)
            assert prior_false <= int(np.floor(BUDGET * len(negative)))
            test[f"alert_{model}"] = test[model].ge(threshold)
            calibrations.append({
                "item": crop, "year": year, "method": model, "cal_negatives": len(negative),
                "cal_false_alerts": prior_false, "cutoff": threshold,
                "last_calibration_target": past.resolved_at.max(),
            })
        test_years.append(test)
    return pd.concat(test_years), calibrations


def summarize(book, crop, year):
    positive = book.spike_label.eq(1)
    original = book.loc[positive & book.alert_paper_fno_weather].reset_index().groupby("run_id")[DATE].min()
    matched = book.loc[positive & book.alert_same_fit_fno_tail].reset_index().groupby("run_id")[DATE].min()
    values = []
    for model in METHODS:
        alert = book[f"alert_{model}"]
        first = book.loc[positive & alert].reset_index().groupby("run_id")[DATE].min()
        common = first.index.intersection(original.index)
        common_fit = first.index.intersection(matched.index)
        values.append({
            "item": crop, "period": year, "method": model, "n": len(book),
            "spike_dates": int(positive.sum()), "spike_episodes": book.loc[positive, "run_id"].nunique(),
            "detected_episodes": len(first), "true_alerts": int((positive & alert).sum()),
            "false_alerts": int((~positive & alert).sum()), "ap": average_precision_score(positive, book[model]),
            "new_vs_paper": len(first.index.difference(original.index)),
            "lost_vs_paper": len(original.index.difference(first.index)),
            "earlier_vs_paper": int(first.loc[common].lt(original.loc[common]).sum()),
            "later_vs_paper": int(first.loc[common].gt(original.loc[common]).sum()),
            "new_vs_same_fit": len(first.index.difference(matched.index)),
            "lost_vs_same_fit": len(matched.index.difference(first.index)),
            "earlier_vs_same_fit": int(first.loc[common_fit].lt(matched.loc[common_fit]).sum()),
            "later_vs_same_fit": int(first.loc[common_fit].gt(matched.loc[common_fit]).sum()),
        })
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    prior = json.loads((PAPER / "protocol.json").read_text(encoding="utf-8"))
    if sha(MARKET_PANEL) != prior["reference_data_sha"]:
        raise ValueError("Price history differs from the paper's frozen inputs.")
    panel = pd.read_csv(MARKET_PANEL, usecols=KEYS + [PRICE, "volume_vs_past28"],
                        parse_dates=[DATE], float_precision="round_trip")
    args.out.mkdir(parents=True, exist_ok=False)
    direction_rows, event_rows, fits, cuts = [], [], [], []
    for crop in CROPS:
        book = load(crop, panel)
        direction_rows.extend(direction(book, crop))
        predicted, fit = residual_scores(book)
        evaluated, calibration = decisions(predicted, crop)
        fits.extend(fit)
        cuts.extend(calibration)
        event_rows.extend(summarize(evaluated, crop, "2024-2026"))
        for year, block in evaluated.groupby(evaluated.index.year):
            event_rows.extend(summarize(block, crop, str(year)))
        evaluated.to_csv(args.out / f"{crop}_predictions.csv", encoding="utf-8-sig")
    for name, rows in (("direction_metrics", direction_rows), ("alert_metrics", event_rows),
                       ("fit_audit", fits), ("calibration_audit", cuts)):
        pd.DataFrame(rows).to_csv(args.out / f"{name}.csv", index=False, encoding="utf-8-sig")
    protocol = {
        "target": "exactly 7 calendar days ahead, >=20% growth of national wholesale price",
        "direction_evaluation": "2022-01-01 through 2026-11-24; upward change vs all other outcomes",
        "price_forecast": f"{PRICE_LEVELS.name} FNO weather median",
        "residual_training": "prior rolling price-forecast errors resolved before January 1",
        "residual_oos_scores_start": FIRST_RESIDUAL_SCORE_YEAR,
        "alert_evaluation": [FIRST_EVAL_YEAR, LAST_YEAR],
        "alert_calibration": "past-year out-of-time non-event dates resolved before January 1",
        "alert_calibration_fpr": BUDGET, "upper_residual_quantile": QUANTILE,
        "smoothed_trend": "trailing 7 calendar days of available FNO return forecasts",
        "rank_scores": "forecast log returns or trend plus estimated upper residual quantile",
        "same_fit_comparison": "risk from the same FNO fit that supplied the median price forecast",
        "trend_tail_average": "mean of prior-year ranks for median change and same-fit FNO tail score",
        "paper_baseline": "archived alerts from the paper on exactly the same evaluation dates",
        "input_hashes": {"price": sha(MARKET_PANEL), "price_protocol": sha(PRICE_LEVELS / "protocol.json"),
                         "paper_protocol": sha(PAPER / "protocol.json")},
    }
    (args.out / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n",
                                          encoding="utf-8")
    print(pd.DataFrame(direction_rows).round(3).to_string(index=False))
    summary = pd.DataFrame(event_rows).query("period == '2024-2026'")
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
