"""Audit and vary weather preprocessing on the immutable fv2 exact-seven-day cohorts."""
from __future__ import annotations

import argparse
from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from evaluate_exact7_matched_alert_budget import (
    DATE, DRAWS, KEYS, ROOT, TARGETS, read_frame, resample_weights, top_budget as bootstrap_budget,
)
from fv2_next_dynamic_cutoff import order_stat_cutoff

DATA = ROOT / "data/at_four_crop_exact7_weather_diffs_v01"
RAW = ROOT / "data/at_four_crop_origin_weather_v01"
SEEDS = ROOT / "data/at_four_crop_origin_weather_interpolated_v01/initial_weather_values.csv"
REFERENCE = ROOT / "model_results/four_crop_exact7_factorial_direct_v01/arima/long/both"
OUT = ROOT / "model_results/fv2_next_weather_preprocess"
PRICE = "가격_원kg"
DIFFS = [f"price_diff_obs{k}" for k in (1, 3, 5, 7)]
WEATHER2 = ["temp_mean_c_mean_7d_lag3", "rain_reported_sum_7d_lag3"]
SOURCE_FIELDS = ("temp_mean_c", "temp_min_c", "temp_max_c", "humidity_pct", "sunshine_h", "cloud_tenths")
FOLDS = pd.date_range("2025-01-01", "2026-01-01", freq="QS")
MODELS = ("logistic", "histgb")
ARMS = (
    "price_diff", "raw_2_weighted", "raw_18_weighted", "raw_16_weather_only",
    "raw_18_equal_active", "station_anomaly_18_weighted", "station_anomaly_18_equal_active",
    "raw_2_plus_station_anomalies", "raw_2_plus_robust_crop_anomalies",
)
REPORT_DAYS = ("rain_reported_days",)
HALF_WINDOW = 15
MIN_CLIMATOLOGY = 15


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def json_write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_panel():
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    path = DATA / manifest["panel"]
    assert sha(path) == manifest["sha256"]
    columns = manifest["weather_columns"]
    data = pd.read_csv(
        path, usecols=["item", DATE, PRICE, "target_date", "target_price", *columns, *DIFFS],
        parse_dates=[DATE, "target_date"], float_precision="round_trip",
    ).rename(columns={"target_date": "resolved_at", "target_price": "actual_price", PRICE: "origin_price"})
    data = data.sort_values(["item", DATE], ignore_index=True)
    assert not data.duplicated(["item", DATE]).any()
    assert (data.resolved_at - data[DATE]).eq(pd.Timedelta(days=7)).all()
    assert (len(data), int(data.actual_price.notna().sum()), len(columns)) == (13598, 13274, 18)
    assert np.isfinite(data[columns]).all().all()
    return data, columns, manifest


def raw_weather():
    raw = pd.read_csv(RAW / "station_observations.csv.gz", parse_dates=["observation_day"])
    assert not raw.duplicated(["station_id", "observation_day"]).any()
    days = pd.date_range(raw.observation_day.min(), raw.observation_day.max())
    wide = {field: raw.pivot(index="observation_day", columns="station_id", values=field).reindex(days)
            for field in (*SOURCE_FIELDS, "rain_mm")}
    summaries = {}
    for field in SOURCE_FIELDS:
        for days, minimum in ((3, 2), (7, 5)):
            summaries[f"{field}_mean_{days}d"] = wide[field].rolling(days, min_periods=minimum).mean()
    for name, field, compare in (("hot30", "temp_max_c", lambda v: v.ge(30)),
                                 ("frost", "temp_min_c", lambda v: v.lt(0))):
        values = wide[field]
        summaries[f"{name}_days_7d"] = compare(values).where(values.notna()).astype(float).rolling(7, min_periods=5).sum()
    rain = wide["rain_mm"]
    for days in (7, 28):
        summaries[f"rain_reported_sum_{days}d"] = rain.rolling(days, min_periods=1).sum()
        summaries[f"rain_reported_days_{days}d"] = rain.notna().astype(float).rolling(days, min_periods=days).sum()
    return summaries, raw.shape[0]


def month_day_index(dates):
    # A leap-year template keeps the same month/day aligned across years.
    return (pd.to_datetime("2000-" + dates.strftime("%m-%d")).dayofyear - 1).to_numpy()


def smooth_phase(values):
    padded = np.pad(values, ((HALF_WINDOW, HALF_WINDOW), (0, 0)), mode="wrap")
    rolling = np.vstack([np.zeros((1, values.shape[1])), padded]).cumsum(axis=0)
    width = 2 * HALF_WINDOW + 1
    return rolling[width:] - rolling[:-width]


def station_anomalies(frame, rain):
    """Standardize each station against that station's same-season past years only."""
    season = month_day_index(frame.index)
    years = frame.index.year.to_numpy()
    observed = frame.to_numpy()
    if rain:
        observed = np.log1p(observed)
    anomaly = np.full_like(observed, np.nan)
    total = np.zeros((366, observed.shape[1]))
    squared = np.zeros_like(total)
    count = np.zeros_like(total)
    for year in np.unique(years):
        rows = years == year
        season_rows, current = season[rows], observed[rows]
        available = np.isfinite(current)
        denominator = smooth_phase(count)[season_rows]
        qualified = denominator >= MIN_CLIMATOLOGY
        mean = np.divide(smooth_phase(total)[season_rows], denominator,
                         out=np.zeros_like(current), where=qualified)
        mean_sq = np.divide(smooth_phase(squared)[season_rows], denominator,
                            out=np.zeros_like(current), where=qualified)
        sd = np.sqrt(np.maximum(mean_sq - mean ** 2, 0))
        # A scale of one in transformed units avoids amplifying near-zero variance.
        sd = np.maximum(sd, 1.)
        this_year = np.where(qualified & available, (current - mean) / sd, np.nan)
        anomaly[rows] = np.clip(this_year, -8, 8)
        values = np.where(available, current, 0.)
        np.add.at(total, season_rows, values)
        np.add.at(squared, season_rows, values ** 2)
        np.add.at(count, season_rows, available)
    return pd.DataFrame(anomaly, index=frame.index, columns=frame.columns)


def robust_crop_anomalies(frame, weather):
    """Median/MAD of the same seasonal window across earlier years for each crop."""
    transformed = frame[weather].to_numpy(copy=True)
    rainfall = [i for i, col in enumerate(weather) if col.startswith("rain_reported_sum")]
    transformed[:, rainfall] = np.log1p(transformed[:, rainfall])
    output = np.zeros_like(transformed)
    years = frame[DATE].dt.year.to_numpy()
    phase = month_day_index(pd.DatetimeIndex(frame[DATE]))
    for year in np.unique(years):
        earlier = np.flatnonzero(years < year)
        current = np.flatnonzero(years == year)
        for position in current:
            distance = np.abs(phase[earlier] - phase[position])
            matching = earlier[np.minimum(distance, 366 - distance) <= HALF_WINDOW]
            if len(matching) < MIN_CLIMATOLOGY:
                continue
            samples = transformed[matching]
            median = np.median(samples, axis=0)
            mad = 1.4826 * np.median(np.abs(samples - median), axis=0)
            output[position] = (transformed[position] - median) / np.maximum(mad, 1.)
    return np.clip(output, -8, 8)


def aggregate(matrix, weights):
    available = weights.where(matrix.notna())
    denominator = available.sum(axis=1, min_count=1)
    return (weights * matrix).sum(axis=1, min_count=1) / denominator.where(denominator.gt(0))


def shipment_audit(weights, data):
    """Recompute a predeclared middle, fully observed date of each crop/year from origin-level kg."""
    path = RAW / "origin_daily.csv.gz"
    origins = pd.read_csv(path, parse_dates=["day"], keep_default_na=False,
                          usecols=["day", "item", "origin", "kg"])
    mapping = pd.read_csv(RAW / "origin_station_map.csv", keep_default_na=False)
    mapping["station_id"] = pd.to_numeric(mapping.station_id, errors="coerce")
    assert not mapping.duplicated("origin").any()
    station_ids = mapping.set_index("origin").station_id
    audits = []
    for crop, rows in data.groupby("item"):
        crop_weights = weights.loc[weights.item.eq(crop)]
        by_day = crop_weights.groupby("day")
        history = origins.loc[origins.item.eq(crop)]
        trade_days = set(history.day)
        for year, year_rows in rows.groupby(rows[DATE].dt.year):
            dates = year_rows[DATE].tolist()
            typical = dates[len(dates) // 2]
            eligible = [day for day in dates if day in by_day.groups and
                        all(trade in trade_days for trade in pd.date_range(day - pd.Timedelta(days=7),
                                                                           day - pd.Timedelta(days=1))
                            if trade.weekday() != 6)]
            if not eligible:
                continue
            issue = min(eligible, key=lambda day: abs(day - typical))
            start, stop = issue - pd.Timedelta(days=7), issue - pd.Timedelta(days=1)
            old = history.loc[history.day.between(start, stop)]
            qty = old.groupby("origin").kg.sum().clip(lower=0)
            by_station = qty.groupby(station_ids.reindex(qty.index)).sum()
            measured = by_station / qty.sum()
            saved = by_day.get_group(issue).set_index("station_id").prior7_national_share
            combined = pd.concat([measured, saved], axis=1).fillna(0)
            error = float(np.max(np.abs(combined.iloc[:, 0] - combined.iloc[:, 1])))
            assert error < 1e-8, (crop, issue, error)
            audits.append({"item": crop, "issue": issue, "first_trade_day_used": old.day.min(),
                           "last_trade_day_used": old.day.max(), "source_rows": len(old),
                           "max_absolute_station_share_difference": error})
    return pd.DataFrame(audits)


def prepare(data, weather, out):
    station, station_rows = raw_weather()
    assert {f"{key}_lag3" for key in station} == set(weather)
    weights = pd.read_csv(RAW / "origin_station_weights.csv.gz", parse_dates=["day"])
    assert not weights.duplicated(["item", "day", "station_id"]).any()
    assert weights.prior7_national_share.gt(0).all()
    assert weights.groupby(["item", "day"]).prior7_national_share.sum().le(1 + 1e-10).all()
    audit = shipment_audit(weights, data)
    audit.to_csv(out / "shipment_weight_audit.csv", index=False)
    initial = pd.read_csv(SEEDS).set_index("feature").value
    station_z = {
        name: station_anomalies(frame, rain=name.startswith("rain_reported_sum"))
        for name, frame in station.items()
    }
    crops, audit_rows = [], []
    for crop, raw_crop in data.groupby("item"):
        part = raw_crop.set_index(DATE).sort_index().copy()
        shares = (weights.loc[weights.item.eq(crop)]
                  .pivot(index="day", columns="station_id", values="prior7_national_share")
                  .reindex(part.index))
        equal = shares.gt(0).astype(float)
        assert (shares.index == part.index).all()
        raw_equal, weighted_z, equal_z = {}, {}, {}
        for col in weather:
            name = col.removesuffix("_lag3")
            vintage = station[name].shift(3).reindex(index=part.index, columns=shares.columns)
            vintage_z = station_z[name].shift(3).reindex(index=part.index, columns=shares.columns)
            weighted_weather = aggregate(vintage, shares)
            carried = weighted_weather.ffill()
            recreated = carried.fillna(float(initial[col]))
            np.testing.assert_allclose(recreated, part[col], atol=5e-10, rtol=5e-10)
            raw_equal[f"equal_{col}"] = aggregate(vintage, equal).ffill().fillna(float(initial[col]))
            weighted_z[f"weighted_z_{col}"] = aggregate(vintage_z, shares).ffill().fillna(0.)
            equal_z[f"equal_z_{col}"] = aggregate(vintage_z, equal).ffill().fillna(0.)
            audit_rows.append({
                "item": crop, "feature": col, "rows": len(part), "raw_missing": int(weighted_weather.isna().sum()),
                "past_fill": int((weighted_weather.isna() & carried.notna()).sum()),
                "initial_seed": int(carried.isna().sum()),
                "max_absolute_reproduction_difference": float((recreated - part[col]).abs().max()),
            })
        reset = part.reset_index()
        robust = pd.DataFrame(robust_crop_anomalies(reset, weather), index=part.index,
                              columns=[f"robust_z_{col}" for col in weather])
        crops.append(pd.concat([part, pd.DataFrame(raw_equal), pd.DataFrame(weighted_z),
                                pd.DataFrame(equal_z), robust], axis=1).reset_index())
    result = pd.concat(crops, ignore_index=True).sort_values(["item", DATE], ignore_index=True)
    quality = pd.DataFrame(audit_rows)
    assert quality.raw_missing.sum() == 644
    quality.to_csv(out / "weather_reproduction_audit.csv", index=False)
    return result, {"source_station_rows": station_rows, "station_count": int(weights.station_id.nunique()),
                    "weights": len(weights), "shipment_dates_checked": len(audit)}


def features(data, weather):
    data = data.copy()
    data["log_price"] = np.log(data.origin_price)
    price = data.groupby("item").log_price
    price_lags = {f"price_lag{k}": price.shift(k) for k in range(28)}
    crops = pd.get_dummies(data.item, prefix="crop", dtype=float)
    baseline = list(price_lags) + list(crops.columns) + DIFFS
    data["history_start"] = data.groupby("item")[DATE].shift(27)
    data["spike_label"] = data.actual_price.ge(1.2 * data.origin_price).astype(int)
    rows = pd.concat([data, crops, pd.DataFrame(price_lags)], axis=1)
    rows = rows.loc[rows.history_start.notna() & rows.actual_price.notna()].copy()
    columns = {
        "price_diff": baseline,
        "raw_2_weighted": baseline + WEATHER2,
        "raw_18_weighted": baseline + weather,
        "raw_16_weather_only": baseline + [name for name in weather if not name.startswith(REPORT_DAYS)],
        "raw_18_equal_active": baseline + [f"equal_{name}" for name in weather],
        "station_anomaly_18_weighted": baseline + [f"weighted_z_{name}" for name in weather],
        "station_anomaly_18_equal_active": baseline + [f"equal_z_{name}" for name in weather],
        "raw_2_plus_station_anomalies": baseline + WEATHER2 + [f"weighted_z_{name}" for name in weather],
        "raw_2_plus_robust_crop_anomalies": baseline + WEATHER2 + [f"robust_z_{name}" for name in weather],
    }
    assert tuple(columns) == ARMS
    assert np.isfinite(rows[list(dict.fromkeys(sum(columns.values(), [])))].to_numpy()).all()
    return rows, columns


def held(rows, split):
    frame = read_frame(REFERENCE / f"{split}_raw.csv")
    target = (1191, 133) if split == "validation" else (1099, 126)
    assert (len(frame), int(frame.spike_label.sum())) == target
    match = frame[KEYS + ["run_id"]].merge(rows, on=KEYS, how="left", validate="one_to_one")
    pd.testing.assert_series_equal(match.spike_label, frame.spike_label, check_dtype=False)
    np.testing.assert_allclose(match.origin_price, frame.origin_price, rtol=1e-12)
    np.testing.assert_allclose(match.actual_price, frame.actual_price, rtol=1e-12)
    return match


def model_score(model, train, target, columns, cutoff):
    assert train.resolved_at.max() < cutoff <= target[DATE].min()
    if model == "logistic":
        estimator = make_pipeline(StandardScaler(), LogisticRegression(C=.12, max_iter=500))
    else:
        estimator = HistGradientBoostingClassifier(
            learning_rate=.06, max_iter=120, max_leaf_nodes=15, min_samples_leaf=35,
            l2_regularization=2., early_stopping=False, random_state=3017,
        )
    estimator.fit(train[columns], train.spike_label)
    return target[KEYS + TARGETS].assign(score=estimator.predict_proba(target[columns])[:, 1])


def top_budget(score, fixed=None):
    ordered = score.sort_values(["item", "score", DATE], ascending=[True, False, True], kind="stable")
    selected = []
    for crop, group in ordered.groupby("item", sort=False):
        quota = len(group) // 10 if fixed is None else fixed[crop]
        selected.extend(group.index[:quota])
    return score.index.isin(selected)


def stats(score, alert):
    y = score.spike_label.to_numpy(bool)
    tp, fp = int((y & alert).sum()), int((~y & alert).sum())
    per_crop = [average_precision_score(group.spike_label, group.score)
                for _, group in score.groupby("item") if group.spike_label.any()]
    return {
        "n": len(score), "spikes": int(y.sum()), "ap": average_precision_score(y, score.score),
        "macro_crop_ap": float(np.mean(per_crop)), "alerts": tp + fp, "tp": tp, "fp": fp,
        "f1": 2 * tp / max(1, int(y.sum()) + tp + fp),
        "detected_episodes": len(score.loc[y & alert, ["item", "run_id"]].drop_duplicates()),
        "episodes": len(score.loc[y, ["item", "run_id"]].drop_duplicates()),
    }


def select(rows, columns, validation, out):
    results = []
    training = {}
    for fold, stop in zip(FOLDS[:-1], FOLDS[1:], strict=True):
        train = rows.loc[rows.resolved_at.lt(fold)]
        query = validation.loc[validation[DATE].ge(fold) & validation[DATE].lt(stop)]
        training[str(fold.date())] = {"n": len(train), "last_resolved": str(train.resolved_at.max().date())}
        for model in MODELS:
            for arm in ARMS:
                scored = model_score(model, train, query, columns[arm], fold)
                results.append({"fold": str(fold.date()), "model": model, "weather": arm,
                                **stats(scored, top_budget(scored))})
        print(f"Completed {fold.date()} validation block on {len(query)} common rows.", flush=True)
    metrics = pd.DataFrame(results)
    summary = (metrics.groupby("weather", as_index=False)
               .agg(total_validation_true_alerts=("tp", "sum"), mean_ap=("ap", "mean"),
                    total_validation_false_alerts=("fp", "sum"), total_validation_episodes=("detected_episodes", "sum")))
    summary["feature_count"] = summary.weather.map(lambda arm: len(columns[arm]))
    summary = summary.sort_values(
        ["total_validation_true_alerts", "mean_ap", "feature_count", "weather"], ascending=[False, False, True, True]
    )
    selected = summary.iloc[0].weather
    summary["selected"] = summary.weather.eq(selected)
    summary.to_csv(out / "validation_selection.csv", index=False)
    metrics.to_csv(out / "validation_fold_metrics.csv", index=False)
    return selected, training


def test_models(rows, columns, validation, test, selected, out):
    validation_cutoff, test_cutoff = FOLDS[0], FOLDS[-1]
    old_train = rows.loc[rows.resolved_at.lt(validation_cutoff)]
    train = rows.loc[rows.resolved_at.lt(test_cutoff)]
    fixed_quota = (validation.groupby("item").size() // 10).to_dict()
    metrics, predictions = [], []
    for model in MODELS:
        for arm in ARMS:
            old_scores = model_score(model, old_train, validation, columns[arm], validation_cutoff)
            cutoff = {crop: order_stat_cutoff(group.loc[group.spike_label.eq(0), "score"].to_numpy(), 90)
                      for crop, group in old_scores.groupby("item")}
            scored = model_score(model, train, test, columns[arm], test_cutoff)
            archived_rule = scored.score.ge(scored.item.map(cutoff)).to_numpy()
            same_alerts = top_budget(scored, fixed_quota)
            comparisons = {"fixed_2025_non_spike": archived_rule, "equal_116": same_alerts}
            for policy, alert in comparisons.items():
                metrics.append({"model": model, "weather": arm, "policy": policy,
                                "selected_in_2025": arm == selected, **stats(scored, alert)})
            predictions.append(scored.assign(model=model, weather=arm, fixed_cutoff=archived_rule,
                                             equal_116=same_alerts, threshold=scored.item.map(cutoff)))
    result = pd.DataFrame(metrics)
    result.to_csv(out / "test_metrics.csv", index=False)
    scored_rows = pd.concat(predictions, ignore_index=True)
    scored_rows.to_csv(out / "test_scores.csv", index=False)
    audit_paired_changes(scored_rows, fixed_quota, out)
    print(result.loc[result.policy.eq("equal_116"),
                     ["model", "weather", "ap", "alerts", "tp", "fp", "f1", "detected_episodes"]].to_string(index=False))


def first_hits(rows, policy):
    return rows.loc[rows.spike_label.eq(1) & rows[policy]].groupby(["item", "run_id"])[DATE].min()


def audit_paired_changes(scored_rows, quota, out):
    changes, episodes = [], []
    contrasts = (
        ("raw_2_weighted", "raw_18_weighted"),
        ("price_diff", "raw_18_weighted"),
        ("raw_18_equal_active", "raw_18_weighted"),
    )
    for model in MODELS:
        scored = {key: frame.sort_values(KEYS, ignore_index=True) for key, frame in
                  scored_rows.loc[scored_rows.model.eq(model)].groupby("weather")}
        reference = scored["price_diff"]
        weights, blocks = resample_weights(reference, DRAWS)
        groups = reference.groupby("item", sort=True).indices
        draws_by_arm = {}
        for key in {arm for pair in contrasts for arm in pair}:
            frame = scored[key]
            pd.testing.assert_frame_equal(reference[KEYS + TARGETS], frame[KEYS + TARGETS])
            results = [bootstrap_budget(frame, inds, [quota[crop]], weights)[quota[crop]][1]
                       for crop, inds in groups.items()]
            draws_by_arm[key] = np.sum(results, axis=0)
        for base, changed in contrasts:
            old, new = scored[base], scored[changed]
            interval = np.quantile(draws_by_arm[changed] - draws_by_arm[base], [.025, .975])
            for policy in ("fixed_cutoff", "equal_116"):
                old_hits, new_hits = first_hits(old, policy), first_hits(new, policy)
                shared = old_hits.index.intersection(new_hits.index)
                got = new_hits.index.difference(old_hits.index)
                lost = old_hits.index.difference(new_hits.index)
                shifts = new_hits.loc[shared] - old_hits.loc[shared]
                changes.append({
                    "model": model, "base": base, "changed": changed, "policy": policy,
                    "retained_episodes": len(shared), "new_episodes": len(got), "lost_episodes": len(lost),
                    "shared_earlier_first_alert": int(shifts.lt(pd.Timedelta(0)).sum()),
                    "shared_later_first_alert": int(shifts.gt(pd.Timedelta(0)).sum()),
                    "bootstrap_28day_blocks": blocks if policy == "equal_116" else None,
                    "equal_budget_hit_delta_95_low": float(interval[0]) if policy == "equal_116" else None,
                    "equal_budget_hit_delta_95_high": float(interval[1]) if policy == "equal_116" else None,
                })
                for status, ids in (("gained", got), ("lost", lost), ("retained", shared)):
                    for crop, episode in ids:
                        episodes.append({
                            "model": model, "base": base, "changed": changed, "policy": policy,
                            "item": crop, "run_id": episode, "status": status,
                            "base_first_issue": old_hits.get((crop, episode)),
                            "changed_first_issue": new_hits.get((crop, episode)),
                        })
    pd.DataFrame(changes).to_csv(out / "paired_change_audit.csv", index=False)
    pd.DataFrame(episodes).to_csv(out / "paired_episode_audit.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    data, weather, manifest = load_panel()
    expanded, audit = prepare(data, weather, args.out)
    derived = [f"{prefix}{column}" for prefix in ("equal_", "weighted_z_", "equal_z_", "robust_z_")
               for column in weather]
    expanded[["item", DATE, *weather, *derived]].to_csv(
        args.out / "weather_features.csv.gz", index=False, compression={"method": "gzip", "mtime": 0}
    )
    rows, columns = features(expanded, weather)
    validation = held(rows, "validation")
    print(f"Recreated all weather fields on {len(expanded)} rows; {audit['shipment_dates_checked']} shipment-day audits match.", flush=True)
    with threadpool_limits(limits=2):
        selected, training = select(rows, columns, validation, args.out)
        json_write(args.out / "protocol_before_test.json", {
            "frozen_panel_sha256": manifest["sha256"],
            "sources": {str(path.relative_to(ROOT)): sha(path) for path in [
                RAW / "station_observations.csv.gz", RAW / "origin_station_weights.csv.gz",
                RAW / "origin_daily.csv.gz", RAW / "origin_station_map.csv", SEEDS,
                REFERENCE / "validation_raw.csv",
            ]},
            "same_target": "exact t+7 calendar-day observed price >= 1.20 times issue price",
            "weather_cutoff": "station summaries end at t-3; origin trade kg comes from t-7 through t-1",
            "climatology": "preceding calendar years only; +/-15 calendar phase days, station mean/SD or crop median/MAD",
            "rain_transform_for_anomaly": "log1p of reported rainfall totals; source missing rainfall treatment unchanged",
            "equal_station_weights": "same positive past-shipment stations, equal weights over available summaries",
            "cold_start_anomaly": "past-value carry within crop, then neutral zero before enough history exists",
            "models": list(MODELS), "arms": list(ARMS), "training_by_fold": training,
            "selection": "sum of top-10%-budget hits across two fixed learners and four 2025 folds; ties by mean AP, smaller dimension and name",
            "selected_in_2025": selected, "weather_audit": audit,
            "test_comparison": "report all predeclared variants; selection uses only 2025; equal budget uses test-wide rank retrospectively",
        })
        print(f"Frozen weather selection from 2025: {selected}", flush=True)
        test = held(rows, "test")
        assert len(test.loc[test.spike_label.eq(1), ["item", "run_id"]].drop_duplicates()) == 54
        test_models(rows, columns, validation, test, selected, args.out)


if __name__ == "__main__":
    main()

