"""Run the matched target, training scope, and weather comparisons for the paper."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from audit_exact7_pooled_vs_crop import fit_predict, metric_rows, score_training_scopes
from build_exact7_price_paper_tables import CROPS, block_range
from evaluate_exact7_pooled_lightgbm import CUT
from evaluate_exact7_price_levels import DATE, LAST, MARKET
from freeze_exact7_weather_panel import PANEL, ROOT, SOURCE
from recheck_exact7_on_2016_release import ROLLING_START, WEATHER_INPUTS, read_frozen_crops


ANCHOR = "origin_price"
REFERENCE = ROOT / "model_results/four_crop_exact7_2016_source_recheck_v01"


def forecast_period(data, starts):
    parts, fit_records = [], []
    for start, end in starts:
        train = data.loc[data.resolved_at.lt(start)]
        query = data.loc[data[DATE].ge(start) & data[DATE].lt(end)].reset_index(drop=True)
        assert train.resolved_at.max() < start <= query[DATE].min()
        book, columns = score_training_scopes(train, query, WEATHER_INPUTS)
        grouped = train.groupby("item")
        book["past_origin_price_p95"] = book.item.map(grouped.origin_price.quantile(.95))
        book["past_origin_price_max"] = book.item.map(grouped.origin_price.max())
        book["past_target_price_max"] = book.item.map(grouped.endpoint_price.max())
        book["fit_cutoff"] = start
        parts.append(book)
        for crop, fit in grouped:
            fit_records.append({
                "item": crop, "cutoff": start, "last_known_target": fit.resolved_at.max(),
                "n_train": len(fit), "n_test": int(query.item.eq(crop).sum()),
            })
        if start.month == 10 or end > LAST:
            print(f"Completed fits through forecast block {start.date()}", flush=True)
    return pd.concat(parts, ignore_index=True), columns, fit_records


def check_cohort(book, reference):
    columns = ["item", DATE, "resolved_at", "spike_label", "run_id"]
    locked = pd.read_csv(REFERENCE / reference, parse_dates=[DATE, "resolved_at"], float_precision="round_trip")
    checked = book.sort_values(["item", DATE], ignore_index=True)
    locked = locked.sort_values(["item", DATE], ignore_index=True)
    pd.testing.assert_frame_equal(checked[columns], locked[columns])
    np.testing.assert_allclose(checked.actual_price, locked.actual_price, rtol=0, atol=1e-9)


def losses(metrics, frame, columns, **labels):
    series = dict(
        [(("전체", model), (frame[model] - frame.actual_price).abs().median()) for model in columns]
        + [((crop, model), (part[model] - part.actual_price).abs().median())
           for crop, part in frame.groupby("item") for model in columns]
    )
    for result in metric_rows(frame, columns):
        if result["n"] == 0:
            continue
        key = (result["item"], result["model"])
        metrics.append({**labels, **result, "median_absolute_error": series[key]})


def effect_pairs():
    for inputs in ("market", "weather"):
        for scope in ("pooled", "separate"):
            yield "target", f"{scope}_change_{inputs}", f"{scope}_level_{inputs}"
        for target in ("level", "change"):
            yield "training_scope", f"pooled_{target}_{inputs}", f"separate_{target}_{inputs}"
    for scope in ("pooled", "separate"):
        for target in ("level", "change"):
            yield "weather", f"{scope}_{target}_weather", f"{scope}_{target}_market"


def paired_effects(periods):
    for period, frame in periods.items():
        for effect, model, reference in effect_pairs():
            delta = (frame[model] - frame.actual_price).abs() - (frame[reference] - frame.actual_price).abs()
            for days in (14, 28):
                lo, hi = block_range(frame, delta, np.ones(len(frame)), days, np.random.default_rng(83))
                yield {"period": period, "effect": effect, "model": model, "reference": reference,
                       "block_days": days, "n": len(frame), "mae_difference": delta.mean(),
                       "lower": lo, "upper": hi}


def selection(metrics):
    for label, prefix in (("any_scope", ("pooled_", "separate_")), ("one_shared_model", ("pooled_",)),
                          ("weather_only", ("pooled_", "separate_"))):
        eligible = metrics.loc[metrics.item.eq("전체") & metrics.model.str.startswith(prefix)]
        if label == "weather_only":
            eligible = eligible.loc[eligible.model.str.endswith("_weather")]
        ranking = eligible.loc[eligible.period.eq("development_2020_25")].set_index("model")
        chosen = ranking.mae.idxmin()
        fixed = eligible.loc[eligible.period.eq("fixed_2026")].set_index("model").loc[chosen]
        yield {"candidate_pool": label, "chosen": chosen, "development_mae": ranking.at[chosen, "mae"],
               "fixed_2026_mae": fixed.mae, "fixed_2026_reduction_pct": fixed.mae_reduction_pct}


def price_support_diagnostics(periods):
    records = []
    cols = [ANCHOR, "separate_level_weather", "separate_change_weather"]
    for period, book in periods.items():
        p95 = book.origin_price.gt(book.past_origin_price_p95)
        origin_max = book.origin_price.gt(book.past_origin_price_max)
        target_max = book.origin_price.gt(book.past_target_price_max)
        groups = {"at_or_below_train_origin_p95": ~p95, "above_train_origin_p95": p95,
                  "above_train_origin_max": origin_max, "above_train_target_max": target_max,
                  "at_or_below_train_target_max": ~target_max}
        for label, mask in groups.items():
            if mask.any():
                losses(records, book.loc[mask], cols, period=period, regime=label)
    return records


def imputation_sensitivity(data, predictions, model):
    filled = pd.read_csv(SOURCE / "imputed_daily_cells.csv", parse_dates=["date"])
    keys = (
        filled.loc[filled.feature.isin(WEATHER_INPUTS), ["item", "date"]]
        .drop_duplicates()
        .rename(columns={"date": DATE})
        .assign(imputed=True)
    )
    marked = data.merge(keys, on=["item", DATE], how="left", validate="one_to_one")
    train = marked.loc[marked.resolved_at.lt(CUT)]
    test = marked.loc[marked[DATE].between(CUT, LAST)].reset_index(drop=True)
    assert not test.imputed.eq(True).any()
    keep = train.loc[~train.imputed.eq(True)]
    scope, target, _ = model.split("_")
    fields = MARKET + WEATHER_INPUTS
    if scope == "pooled":
        revised = fit_predict(keep, test, fields, target)
    else:
        revised = np.empty(len(test))
        for crop in CROPS:
            part = test.item.eq(crop)
            revised[part] = fit_predict(keep.loc[keep.item.eq(crop)], test.loc[part], fields, target)
    pd.testing.assert_frame_equal(test[["item", DATE]], predictions[["item", DATE]])
    side_by_side = predictions[["item", DATE, "actual_price", model]].assign(complete_training_only=revised)
    error = side_by_side[model] - side_by_side.actual_price
    updated = side_by_side.complete_training_only - side_by_side.actual_price
    return side_by_side, {
        "model": model, "train_removed": len(train) - len(keep), "test_rows": len(test),
        "mae_with_frozen_fill": error.abs().mean(), "mae_complete_training_only": updated.abs().mean(),
    }


@threadpool_limits.wrap(limits=2)
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    frames, manifest = read_frozen_crops()
    data = pd.concat(frames.values(), ignore_index=True)
    crossing = data[DATE].lt(CUT) & data.resolved_at.ge(CUT)
    protocol = {
        "panel": str(PANEL.relative_to(ROOT)), "panel_sha256": manifest["sha256"],
        "first_origin_with_history": str(data[DATE].min().date()), "eligible_rows": len(data), "forecast_days": 7,
        "rolling_first_quarter": str(ROLLING_START.date()), "fixed_first_test": str(CUT.date()),
        "last_test_origin": str(LAST.date()), "fixed_train_rows": int(data.resolved_at.lt(CUT).sum()),
        "fixed_boundary_rows_excluded": int(crossing.sum()),
        "candidates": "pooled or separate × log level or log change × market or market+weather",
        "model_selection": "lowest 2020–2025 rolling MAE within the candidate pool",
        "paired_sampling": "same calendar day block across crops, 4,000 draws within year",
    }
    (args.out / "protocol.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    fixed, columns, fixed_audit = forecast_period(data, [(CUT, LAST + pd.Timedelta(days=1))])
    check_cohort(fixed, "fixed_2026_predictions.csv")
    fixed.to_csv(args.out / "fixed_2026_predictions.csv", index=False, encoding="utf-8-sig")
    rolling, _, rolling_audit = forecast_period(data, [
        (q, q + pd.DateOffset(months=3)) for q in pd.date_range(ROLLING_START, LAST, freq="QS")
    ])
    check_cohort(rolling, "rolling_predictions.csv")
    rolling.to_csv(args.out / "rolling_predictions.csv", index=False, encoding="utf-8-sig")
    periods = {
        "rolling_all": rolling, "development_2020_25": rolling.loc[rolling[DATE].lt(CUT)],
        "rolling_2026": rolling.loc[rolling[DATE].ge(CUT)], "fixed_2026": fixed,
        "development_except_2021": rolling.loc[rolling[DATE].lt(CUT) & rolling[DATE].dt.year.ne(2021)],
    }
    records, yearly = [], []
    for name, frame in periods.items():
        losses(records, frame, columns, period=name)
    metrics = pd.DataFrame(records)
    choices = pd.DataFrame(selection(metrics))
    for year, frame in rolling.groupby(rolling[DATE].dt.year):
        losses(yearly, frame, columns, year=year)
    pd.DataFrame(yearly).to_csv(args.out / "annual_metrics.csv", index=False, encoding="utf-8-sig")
    metrics.to_csv(args.out / "metrics.csv", index=False, encoding="utf-8-sig")
    choices.to_csv(args.out / "selection.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(paired_effects(periods)).to_csv(args.out / "paired_effects.csv", index=False)
    pd.DataFrame(price_support_diagnostics(periods)).to_csv(args.out / "by_prior_price_range.csv",
                                                            index=False, encoding="utf-8-sig")
    pd.DataFrame([*({**row, "period": "fixed_2026"} for row in fixed_audit),
                  *({**row, "period": "rolling"} for row in rolling_audit)]).to_csv(
        args.out / "fit_audit.csv", index=False, encoding="utf-8-sig"
    )
    chosen_weather = choices.set_index("candidate_pool").at["weather_only", "chosen"]
    comparison, audit = imputation_sensitivity(data, fixed, chosen_weather)
    comparison.to_csv(args.out / "weather_imputation_predictions.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([audit]).to_csv(args.out / "weather_imputation_sensitivity.csv", index=False)
    print(metrics.loc[metrics.item.eq("전체")].pivot(index="model", columns="period", values="mae").round(3).to_string())
    print(choices.round(3).to_string(index=False))
    print(audit, flush=True)


if __name__ == "__main__":
    main()
