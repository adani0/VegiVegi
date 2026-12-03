"""Generate the manuscript's tables from the frozen price and alert experiments."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2] / "model_results"
PRICE = ROOT / "four_crop_exact7_price_levels_v02"
CLASSICAL = ROOT / "four_crop_exact7_classical_price_v01"
TREND = ROOT / "four_crop_exact7_trend_residual_v02"
ORIGINAL = ROOT / "four_crop_weather_multiyear_v01"
CROPS = ("배추", "무", "양파", "대파")
GROUPS = ("all", "non_spike", "spike")
LABELS = {
    "carry": "현재가 유지", "seasonal_naive": "전년 계절 기준", "arima": "ARIMA",
    "ridge_market": "능형회귀", "lightgbm_market": "LightGBM", "lightgbm_weather": "LightGBM+기상",
    "catboost_market": "CatBoost", "catboost_weather": "CatBoost+기상",
    "fno_market": "FNO", "fno_weather": "FNO+기상",
}
ALERTS = {
    "recent_move": "최근 7일 변화율", "fno_trend": "FNO 예상 변화율",
    "fno_smoothed_trend": "FNO 변화율 평활", "fno_residual_vol": "변동성 기반 오차 상단",
    "fno_residual_lgbm": "LightGBM 오차 상단", "same_fit_fno_tail": "동일 FNO 급등점수",
    "trend_tail_average": "예상 변화율·급등점수 결합", "paper_fno_weather": "기존 기상 FNO 경보",
}
DATE = "경매일자"


def block_range(rows, delta, relevant, length, generator):
    samples, counts = np.zeros(4000), np.zeros(4000)
    for _, year in rows.assign(delta=delta, weight=relevant).groupby(rows[DATE].dt.year):
        block = (year[DATE] - year[DATE].min()).dt.days // length
        totals = year.assign(weighted=year.delta * year.weight).groupby(block)[["weighted", "weight"]].sum()
        choices = generator.integers(len(totals), size=(len(samples), len(totals)))
        samples += totals.weighted.to_numpy()[choices].sum(axis=1)
        counts += totals.weight.to_numpy()[choices].sum(axis=1)
    return np.quantile(samples[counts > 0] / counts[counts > 0], [.025, .975])


def uncertainty(stats):
    output = []
    for crop in CROPS:
        rows = pd.read_csv(PRICE / f"{crop}_predictions.csv", parse_dates=[DATE, "resolved_at"])
        assert not rows[DATE].duplicated().any()
        assert (rows.resolved_at - rows[DATE]).eq(pd.Timedelta(days=7)).all()
        spike = rows.spike_label.eq(1)
        masks = {"all": np.ones(len(rows), dtype=bool), "non_spike": ~spike, "spike": spike}
        for reference, candidate in (("carry", "fno_weather"), ("fno_market", "fno_weather")):
            delta = (rows[candidate] - rows.actual_price).abs() - (rows[reference] - rows.actual_price).abs()
            for group, mask in masks.items():
                expected = stats.loc[(crop, group, candidate), "mae"] - stats.loc[(crop, group, reference), "mae"]
                np.testing.assert_allclose(delta[mask].mean(), expected, atol=1e-9)
                for length in (14, 28):
                    lo, hi = block_range(rows, delta, mask, length, np.random.default_rng(83))
                    output.append({"crop": crop, "group": group, "reference": reference,
                                   "candidate": candidate, "days": length, "difference": expected,
                                   "lower": lo, "upper": hi})
    return pd.DataFrame(output)


def emit(name, rows):
    return "\\newcommand{\\" + name + "}{%\n" + "\n".join(" & ".join(map(str, row)) + r"\\" for row in rows) + "\n}\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    stats = pd.read_csv(CLASSICAL / "price_metrics.csv").set_index(["item", "population", "model"]).sort_index()
    events = pd.read_csv(TREND / "alert_metrics.csv").query("period == '2024-2026'").set_index(["item", "method"])
    direction = pd.read_csv(TREND / "direction_metrics.csv").set_index(["item", "method"])
    classic_fits = pd.read_csv(CLASSICAL / "fit_audit.csv", parse_dates=["last_parameter_fit_date", "first_evaluation_date"])
    model_fits = pd.read_csv(PRICE / "fit_audit.csv", parse_dates=["last_training_target", "first_test"])
    assert len(classic_fits) == len(model_fits) == 80
    assert classic_fits.last_parameter_fit_date.lt(classic_fits.first_evaluation_date).all()
    assert model_fits.last_training_target.lt(model_fits.first_test).all()
    spread = uncertainty(stats)
    indexed_spread = spread.set_index(["crop", "group", "reference", "days"])
    sections = []
    samples = []
    for crop in CROPS:
        total, ordinary, spike = [int(stats.loc[(crop, group, "carry"), "n"]) for group in GROUPS]
        assert total == ordinary + spike
        samples.append([crop, f"{total:,}", f"{ordinary:,}", f"{spike:,}", f"{100 * spike / total:.1f}"])
    assert sum(int(row[1].replace(",", "")) for row in samples) == 5985
    sections.append(emit("SampleRows", samples))

    scores = []
    for name, label in LABELS.items():
        cells = []
        for crop in CROPS:
            row = stats.loc[(crop, "all", name)]
            cell = f"{row.mae:.1f} / {row.rmse:.1f}"
            if row.mae == stats.loc[(crop, "all"), "mae"].min():
                cell = r"\textbf{" + f"{row.mae:.1f}" + "} / " + f"{row.rmse:.1f}"
            cells.append(cell)
        scores.append([label, *cells])
    sections.append(emit("PriceRows", scores))

    errors, ranges, weather = [], [], []
    for crop in CROPS:
        error_cells, interval_cells = [], []
        for group in ("non_spike", "spike"):
            for method in ("carry", "fno_weather"):
                error_cells.append(f"{stats.loc[(crop, group, method), 'mae']:.1f}")
            error_cells.append(f"{stats.loc[(crop, group, 'fno_weather'), 'bias']:+.1f}")
        for group in GROUPS:
            row = indexed_spread.loc[(crop, group, "carry", 14)]
            interval_cells.append(f"{row.difference:+.1f} [{row.lower:.1f}, {row.upper:.1f}]")
        weather_cells = [
            f"{stats.loc[(crop, 'all', arm + '_weather'), 'mae'] - stats.loc[(crop, 'all', arm + '_market'), 'mae']:+.1f}"
            for arm in ("lightgbm", "catboost", "fno")
        ]
        for group in ("non_spike", "spike"):
            weather_cells.append(f"{indexed_spread.loc[(crop, group, 'fno_market', 14), 'difference']:+.1f}")
        errors.append([crop, *error_cells])
        ranges.append([crop, *interval_cells])
        weather.append([crop, *weather_cells])
    sections.extend([emit("RegimeRows", errors), emit("IntervalRows", ranges), emit("WeatherRows", weather)])

    def count_cell(crop, method):
        row = events.loc[(crop, method)]
        return f"{row.detected_episodes} / {row.false_alerts}"

    sections.append(emit("AlertRows", [
        [crop, events.loc[(crop, "same_fit_fno_tail"), "spike_episodes"],
         *(count_cell(crop, method) for method in ("same_fit_fno_tail", "fno_trend", "trend_tail_average"))]
        for crop in CROPS
    ]))
    sections.append(emit("AllAlertRows", [[label, *(count_cell(crop, method) for crop in CROPS)]
                                         for method, label in ALERTS.items()]))
    sections.append(emit("DirectionRows", [
        [crop, *(f"{100 * direction.loc[(crop, method), 'direction_accuracy']:.1f}"
                 for method in ("recent_move", "ridge_trend", "fno_trend", "fno_smoothed_trend"))]
        for crop in CROPS
    ]))

    prior = pd.read_csv(ORIGINAL / "paired_results.csv").query("scope == '품목 전체'").set_index(["item", "model"])
    sections.append(emit("PriorAlertRows", [
        [crop, *(f"{prior.loc[(crop, model), f'{arm}_episodes']} / {prior.loc[(crop, model), f'{arm}_fp']}"
                 for model in ("fno", "lightgbm") for arm in ("market", "weather"))]
        for crop in CROPS
    ]))

    (args.out / "tables.tex").write_text("\n".join(sections), encoding="utf-8")
    spread.to_csv(args.out / "paired_block_ranges.csv", index=False, encoding="utf-8-sig")
    print(spread.round(2).query("days == 14").to_string(index=False))


if __name__ == "__main__":
    main()
