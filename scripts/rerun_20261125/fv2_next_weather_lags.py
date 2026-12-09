"""Compare causal weather exposure windows and shipment weights on the locked fv2 data."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from evaluate_exact7_matched_alert_budget import (
    DATE, DRAWS, KEYS, ROOT, TARGETS, read_frame, resample_weights, top_budget as bootstrap_budget,
)
from fv2_next_dynamic_cutoff import order_stat_cutoff
from fv2_next_weather_preprocess import (
    DIFFS, FOLDS, MODELS, RAW, REFERENCE, SEEDS, aggregate, first_hits, held, json_write, load_panel,
    model_score, raw_weather, sha, stats, top_budget,
)

OUT = ROOT / "model_results/fv2_next_weather_lags"
OLD_DAYS = ROOT / "data/at_market_rebuilt_exact7_v01/full_panel/national_exact7_with_market_features.csv"
SOURCES = (
    RAW / "station_observations.csv.gz", RAW / "origin_station_weights.csv.gz",
    RAW / "origin_daily.csv.gz", RAW / "origin_station_map.csv", OLD_DAYS,
    SEEDS, REFERENCE / "validation_raw.csv",
)
BASELINE = "t03_weight7"
TIMING = {
    "t03_weight7": (3, 7, 0),
    "t01_weight7": (1, 7, 0),
    "t07_weight7": (7, 7, 0),
    "t10_weight7": (10, 7, 0),
    "t14_weight7": (14, 7, 0),
    "t17_weight7": (17, 7, 0),
    "t03_weight28": (3, 28, 0),
    "t07_weight28": (7, 28, 0),
    "t07_weight7_aligned": (7, 7, 6),
    "t14_weight7_aligned": (14, 7, 13),
}
ARMS = (
    BASELINE, "t01_weight7", "t07_weight7", "t14_weight7", "two_windows",
    "three_windows", "t03_weight28", "t07_weight28", "t07_weight7_aligned", "t14_weight7_aligned",
    "spatial_heat_rain",
)
PHYSICAL = ("varying_heat7", "varying_rain7", "coexposure_heat_rain7")


def shipment_windows(index, data, out):
    """Rebuild 7- and 28-calendar-day shares from signed origin kilogram records."""
    origin = pd.read_csv(SOURCES[2], parse_dates=["day"], keep_default_na=False,
                         usecols=["day", "item", "origin", "kg"])
    mapping = pd.read_csv(SOURCES[3], keep_default_na=False)
    station = pd.to_numeric(mapping.set_index("origin").station_id, errors="coerce")
    archive = pd.read_csv(SOURCES[1], parse_dates=["day"])
    old = pd.read_csv(OLD_DAYS, usecols=["item", DATE], parse_dates=[DATE])
    observed_sites = sorted(archive.station_id.unique())
    matrix, audits = {}, []
    for crop, crop_days in data.groupby("item")[DATE]:
        quantity = origin.loc[origin.item.eq(crop)]
        day_kg = quantity.pivot(index="day", columns="origin", values="kg").reindex(index).fillna(0)
        originally_reported = pd.DatetimeIndex(old.loc[old.item.eq(crop), DATE])
        missing_day = originally_reported.difference(quantity.day.unique()).intersection(index)
        day_kg.loc[missing_day] = np.nan
        for length in (7, 28):
            history = day_kg.rolling(length, min_periods=length).sum().shift(1).clip(lower=0)
            total = history.sum(axis=1, min_count=1)
            by_station = history.T.groupby(station.reindex(history.columns)).sum().T
            share = by_station.reindex(columns=observed_sites, fill_value=0).div(total.where(total.gt(0)), axis=0)
            assert share.sum(axis=1).le(1 + 1e-10).all()
            assert share.stack().ge(0).all()
            matrix[crop, length] = share
        original = (archive.loc[archive.item.eq(crop)]
                    .pivot(index="day", columns="station_id", values="prior7_national_share")
                    .reindex(index=index, columns=observed_sites).fillna(0))
        recreated = matrix[crop, 7].fillna(0)
        np.testing.assert_allclose(recreated, original, atol=1e-10, rtol=1e-10)
        audits.append({
            "item": crop, "calendar_days": len(index), "frozen_trade_days": len(crop_days),
            "historical_source_gaps": len(missing_day), "weight7_positive_cells": int(recreated.gt(0).sum().sum()),
            "weight28_available_trade_days": int(matrix[crop, 28].reindex(crop_days).sum(axis=1).gt(0).sum()),
            "weight7_max_abs_reproduction_difference": float((recreated - original).abs().max().max()),
        })
    pd.DataFrame(audits).to_csv(out / "shipment_window_audit.csv", index=False)
    return matrix


def aligned_values(station, issue_index, sites, lag):
    dates = issue_index - pd.Timedelta(days=lag)
    assert (dates < issue_index).all()
    return station.reindex(index=dates, columns=sites).set_axis(issue_index)


def weight_sensitivity(data, weather, out):
    station, raw_days = raw_weather()
    raw_index = next(iter(station.values())).index
    shares = shipment_windows(raw_index, data, out)
    seeds = pd.read_csv(SEEDS).set_index("feature").value
    frames, audits = [], []
    for crop, rows in data.groupby("item"):
        frame = rows.set_index(DATE).sort_index()
        dates = pd.DatetimeIndex(frame.index)
        key_values = {"item": crop, DATE: dates}
        for arm, (lag, window, offset) in TIMING.items():
            weight_source_index = dates - pd.Timedelta(days=offset)
            weight = shares[crop, window].reindex(weight_source_index).set_axis(dates)
            assert ((weight_source_index - pd.Timedelta(days=1)) < dates).all()
            for field in weather:
                name = field.removesuffix("_lag3")
                climate = aligned_values(station[name], dates, weight.columns, lag)
                value = aggregate(climate, weight)
                filled = value.ffill().fillna(float(seeds[field]))
                if arm == BASELINE:
                    np.testing.assert_allclose(filled, frame[field], atol=5e-10, rtol=5e-10)
                    filled = frame[field]
                key_values[f"{arm}__{field}"] = filled.to_numpy()
                audits.append({
                    "item": crop, "variant": arm, "source_field": field, "weather_ends_t_minus": lag,
                    "shipment_first_t_minus": window + offset, "shipment_last_t_minus": offset + 1,
                    "raw_missing": int(value.isna().sum()), "imputed_by_prior_value": int(
                        (value.isna() & value.ffill().notna()).sum()),
                    "imputed_by_2015_seed": int(value.ffill().isna().sum()),
                })

        # Define the shared local weather exposure before aggregating across stations.
        weight = shares[crop, 7].reindex(dates)
        heat = aligned_values(station["hot30_days_7d"], dates, weight.columns, 3)
        wet = np.log1p(aligned_values(station["rain_reported_sum_7d"], dates, weight.columns, 3))
        extras = (
            np.sqrt((aggregate(heat ** 2, weight) - aggregate(heat, weight) ** 2).clip(lower=0)),
            np.sqrt((aggregate(wet ** 2, weight) - aggregate(wet, weight) ** 2).clip(lower=0)),
            aggregate(heat * wet, weight),
        )
        for name, value in zip(PHYSICAL, extras, strict=True):
            key_values[name] = value.ffill().fillna(0.).to_numpy()
        frames.append(pd.DataFrame(key_values))
    features = pd.concat(frames, ignore_index=True)
    assert len(features) == len(data)
    assert np.isfinite(features.drop(columns=["item", DATE])).all().all()
    pd.DataFrame(audits).to_csv(out / "weather_window_availability.csv", index=False)
    features.to_csv(out / "weather_lag_features.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    return features, raw_days


def lag_fields(arm, weather):
    return [f"{arm}__{column}" for column in weather]


def feature_panel(data, weather, lagged):
    frame = data.merge(lagged, on=["item", DATE], validate="one_to_one")
    frame["log_price"] = np.log(frame.origin_price)
    logs = frame.groupby("item").log_price
    prices = {f"price_lag{lag}": logs.shift(lag) for lag in range(28)}
    crop = pd.get_dummies(frame.item, prefix="crop", dtype=float)
    frame["history_start"] = frame.groupby("item")[DATE].shift(27)
    frame["spike_label"] = frame.actual_price.ge(1.2 * frame.origin_price).astype(int)
    levels = lag_fields(BASELINE, weather)
    differences = {
        f"diff_w{ordinal}_{field}": frame[f"{recent}__{field}"] - frame[f"{older}__{field}"]
        for ordinal, (recent, older) in enumerate(((BASELINE, "t10_weight7"), ("t10_weight7", "t17_weight7")), start=1)
        for field in weather
    }
    features = {arm: lag_fields(arm, weather) for arm in ARMS if arm in TIMING}
    features.update(
        two_windows=levels + [f"diff_w1_{name}" for name in weather],
        three_windows=levels + list(differences),
        spatial_heat_rain=levels + list(PHYSICAL),
    )
    core = list(prices) + list(crop.columns) + DIFFS
    features = {arm: core + features[arm] for arm in ARMS}
    frame = pd.concat([frame, pd.DataFrame(prices), crop, pd.DataFrame(differences)], axis=1)
    frame = frame.loc[frame.history_start.notna() & frame.actual_price.notna()].copy()
    assert np.isfinite(frame[list(dict.fromkeys(sum(features.values(), [])))]).all().all()
    return frame, features


def fit_validation(frame, features, validation, out):
    metrics = []
    for begin, end in zip(FOLDS[:-1], FOLDS[1:], strict=True):
        train = frame.loc[frame.resolved_at.lt(begin)]
        valid = validation.loc[validation[DATE].ge(begin) & validation[DATE].lt(end)]
        for model in MODELS:
            for arm in ARMS:
                score = model_score(model, train, valid, features[arm], begin)
                metrics.append({"model": model, "weather": arm, "fold": str(begin.date()),
                                **stats(score, top_budget(score))})
        print(f"Completed {begin.date()} weather lag validation block, n={len(valid)}.", flush=True)
    by_fold = pd.DataFrame(metrics)
    table = (by_fold.groupby("weather", as_index=False)
             .agg(tp=("tp", "sum"), ap=("ap", "mean"), fp=("fp", "sum"), episodes=("detected_episodes", "sum")))
    table["n_features"] = table.weather.map(lambda arm: len(features[arm]))
    table = table.sort_values(
        ["tp", "ap", "n_features", "weather"], ascending=[False, False, True, True], ignore_index=True
    )
    selected = table.iloc[0].weather
    table["selected"] = table.weather.eq(selected)
    by_fold.to_csv(out / "validation_fold_metrics.csv", index=False)
    table.to_csv(out / "validation_selection.csv", index=False)
    return selected


def fit_test(frame, features, validation, test, selected, out):
    end_previous, end_valid = FOLDS[0], FOLDS[-1]
    vtrain = frame.loc[frame.resolved_at.lt(end_previous)]
    full_train = frame.loc[frame.resolved_at.lt(end_valid)]
    base = pd.read_csv(OUT.parent / "fv2_next_weather_preprocess/test_metrics.csv")
    quota = (validation.groupby("item").size() // 10).to_dict()
    metrics, forecasts = [], []
    for model in MODELS:
        for arm in ARMS:
            reference = model_score(model, vtrain, validation, features[arm], end_previous)
            cutoffs = {crop: order_stat_cutoff(grp.loc[grp.spike_label.eq(0), "score"].to_numpy(), 90)
                       for crop, grp in reference.groupby("item")}
            score = model_score(model, full_train, test, features[arm], end_valid)
            fixed = score.score.ge(score.item.map(cutoffs)).to_numpy()
            equal = top_budget(score, quota)
            for policy, alerts in (("fixed_2025_non_spike", fixed), ("equal_116", equal)):
                row = stats(score, alerts)
                if arm == BASELINE:
                    expect = base.loc[base.model.eq(model) & base.weather.eq("raw_18_weighted") & base.policy.eq(policy)].iloc[0]
                    for field in row:
                        assert np.isclose(row[field], expect[field], atol=1e-12, rtol=0), (model, policy, field)
                metrics.append({"model": model, "weather": arm, "policy": policy, "selected_in_2025": arm == selected, **row})
            forecasts.append(score.assign(model=model, weather=arm, threshold=score.item.map(cutoffs),
                                          fixed_2025_non_spike=fixed, equal_116=equal))
    result = pd.DataFrame(metrics)
    result.to_csv(out / "test_metrics.csv", index=False)
    all_scores = pd.concat(forecasts, ignore_index=True)
    all_scores.to_csv(out / "test_scores.csv", index=False)
    audit_changes(all_scores, quota, out)
    print(result.loc[result.policy.eq("equal_116"),
                     ["model", "weather", "ap", "alerts", "tp", "fp", "f1", "detected_episodes"]].to_string(index=False))


def audit_changes(scores, quota, out):
    changes, episodes = [], []
    for model, model_scores in scores.groupby("model"):
        panels = {arm: rows.sort_values(KEYS, ignore_index=True) for arm, rows in model_scores.groupby("weather")}
        base = panels[BASELINE]
        weights, blocks = resample_weights(base, DRAWS)
        index = base.groupby("item", sort=True).indices
        for arm, new in panels.items():
            if arm == BASELINE:
                continue
            pd.testing.assert_frame_equal(base[KEYS + TARGETS], new[KEYS + TARGETS])
            delta = np.zeros(DRAWS)
            for crop, rows in index.items():
                n = quota[crop]
                old_hit = bootstrap_budget(base, rows, [n], weights)[n][1]
                new_hit = bootstrap_budget(new, rows, [n], weights)[n][1]
                delta += new_hit - old_hit
            low, high = np.quantile(delta, [.025, .975])
            for policy in ("fixed_2025_non_spike", "equal_116"):
                a, b = first_hits(base, policy), first_hits(new, policy)
                common, added, lost = a.index.intersection(b.index), b.index.difference(a.index), a.index.difference(b.index)
                shifts = b.loc[common] - a.loc[common]
                changes.append({
                    "model": model, "weather": arm, "policy": policy,
                    "retained_episodes": len(common), "new_episodes": len(added), "lost_episodes": len(lost),
                    "earlier_retained": int(shifts.lt(pd.Timedelta(0)).sum()),
                    "later_retained": int(shifts.gt(pd.Timedelta(0)).sum()),
                    "bootstrap_blocks": blocks if policy == "equal_116" else None,
                    "equal_alert_hit_delta_95_low": low if policy == "equal_116" else None,
                    "equal_alert_hit_delta_95_high": high if policy == "equal_116" else None,
                })
                for status, items in (("retained", common), ("lost", lost), ("gained", added)):
                    for crop, episode in items:
                        episodes.append({
                            "model": model, "weather": arm, "policy": policy, "item": crop, "run_id": episode,
                            "status": status, "baseline_first_hit": a.get((crop, episode)),
                            "variant_first_hit": b.get((crop, episode)),
                        })
    pd.DataFrame(changes).to_csv(out / "episode_change_summary.csv", index=False)
    pd.DataFrame(episodes).to_csv(out / "episode_first_alerts.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    frozen, weather, manifest = load_panel()
    lagged, n_stations = weight_sensitivity(frozen, weather, args.out)
    frame, features = feature_panel(frozen, weather, lagged)
    validation = held(frame, "validation")
    with threadpool_limits(limits=2):
        selected = fit_validation(frame, features, validation, args.out)
        json_write(args.out / "protocol_before_test.json", {
            "source_panel_sha256": manifest["sha256"],
            "source_files": {str(path.relative_to(ROOT)): sha(path) for path in SOURCES},
            "target": "same item actual national price >= 1.20 x issue price exactly 7 calendar days later",
            "cohorts": "same 1191 valid 2025 rows and 1099 2026 rows with original labels and episode IDs",
            "station_observation_rows": n_stations,
            "timing": {name: dict(weather_ends_t_minus=k, shipment_window=w, shipment_weights_asof_t_minus=s)
                       for name, (k, w, s) in TIMING.items()},
            "missingness": "fill each channel from earlier issue dates; 2015 station median if no past value",
            "weather_histories": "t-3 summary plus t-3 minus t-10 and optionally t-10 minus t-17 summaries",
            "spatial_feature_definition": "shipment-weighted spatial SD of hot days and log of reported 7-day rainfall, and weighted product of those station-level summaries",
            "compared_arms": list(ARMS), "model_families": list(MODELS),
            "selection_before_2026_evaluation": "2025-only summed validation top-10%-budget alerts across both models and four quarterly fits, then pooled AP and lower feature count",
            "selected": selected,
            "literature": {
                "crop_growth_stage_price": "https://doi.org/10.37727/jkdas.2022.24.5.1667",
                "crop_production_area_weather": "https://www.ki-it.com/_common/do.php?a=full&aidx=42034&b=22&bidx=3814",
                "lagged_environmental_features": "https://doi.org/10.1002/sim.3940",
            },
        })
        print(f"Frozen chosen weather timing from 2025: {selected}.", flush=True)
        test = held(frame, "test")
        assert len(test.loc[test.spike_label.eq(1), ["item", "run_id"]].drop_duplicates()) == 54
        fit_test(frame, features, validation, test, selected, args.out)


if __name__ == "__main__":
    main()

