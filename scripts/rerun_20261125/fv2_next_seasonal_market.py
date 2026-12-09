"""Controlled feature ablations on the frozen exact-seven-day vegetable-price cohort."""
from __future__ import annotations

import json
import os
from itertools import product

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "2")

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline

from build_exact7_price_diff_panel import DIFF_COLUMNS, PANEL, PRICE, load_diff_panel
from fv2_next_score_ensemble import (
    DATE, KEYS, ROOT, fixed_count, hash_file, label_scores, summarize, threshold_alert,
    validation_thresholds, weighted_metrics,
)
from evaluate_exact7_matched_alert_budget import BLOCK_DAYS, DRAWS, resample_weights

OUT = ROOT / "model_results/fv2_next_seasonal_market"
MARKETS = ROOT / "data/at_four_crop_origin_weather_v01/market_daily.csv.gz"
ARTIFACTS = ROOT / "model_results/four_crop_exact7_factorial_direct_v01"
THROUGH = pd.Timestamp("2026-01-01")
FOLDS = pd.date_range("2025-01-01", "2026-01-01", freq="QS")
WEATHER = ["temp_mean_c_mean_7d_lag3", "rain_reported_sum_7d_lag3"]
VOLUME = "거래물량_kg"
AMOUNT = "거래금액_원"
W = ("1obs", "3obs", "7days")
BREADTH = ("up", "up5", "median_move", "iqr_move")
MIX = ("within", "mix")
COVERAGE = ("common_markets", "current_share", "prior_share")
SEASONAL = ("season_deviation", "season_scaled_deviation", "season_return_median",
            "season_return_q90", "season_rise_share", "season_log_count")
FAMILIES = ("hist_boost", "extra_trees")
OUTCOME = ("log_return", "spike_label")


def market_features(panel, market):
    trade = market.groupby(["item", DATE])[["kg", "won"]].sum().reset_index()
    joined = panel[["item", DATE, VOLUME, AMOUNT]].merge(trade, on=["item", DATE], how="left", validate="one_to_one")
    joined["reconciled"] = np.isclose(joined[VOLUME], joined.kg, rtol=0, atol=1.e-5) & np.isclose(
        joined[AMOUNT], joined.won, rtol=0, atol=.001)
    exact = joined.loc[joined.reconciled, ["item", DATE]]
    assert market.market_code.nunique() == 32 and not market.duplicated(["item", DATE, "market_code"]).any()
    source = market.merge(exact, on=["item", DATE], validate="many_to_one").copy()
    valid = source.kg.gt(0) & source.won.gt(0)
    source["price"] = source.won.where(valid) / source.kg.where(valid)
    source["kg"] = source.kg.where(valid)
    features = []
    for item, national in panel.groupby("item"):
        rows = source.loc[source.item.eq(item)]
        dates = pd.DatetimeIndex(national[DATE])
        p = rows.pivot(index=DATE, columns="market_code", values="price").reindex(dates)
        q = rows.pivot(index=DATE, columns="market_code", values="kg").reindex(dates)
        result = pd.DataFrame({"item": item, DATE: dates})
        shares = q.div(q.sum(axis=1, min_count=1), axis=0)
        result["market_hhi"] = shares.pow(2).sum(axis=1, min_count=1).to_numpy()
        result["market_highest_share"] = shares.max(axis=1).to_numpy()
        result["market_active"] = q.notna().sum(axis=1).where(q.notna().any(axis=1)).to_numpy()
        for window, prior_p, prior_q in (
            ("1obs", p.shift(1), q.shift(1)), ("3obs", p.shift(3), q.shift(3)),
            ("7days", p.reindex(dates - pd.Timedelta(days=7)).set_axis(dates),
             q.reindex(dates - pd.Timedelta(days=7)).set_axis(dates)),
        ):
            matched = p.notna() & prior_p.notna()
            actual, previous = p.where(matched), prior_p.where(matched)
            actual_qty, previous_qty = q.where(matched), prior_q.where(matched)
            actual_total = actual_qty.sum(axis=1, min_count=1)
            prior_total = previous_qty.sum(axis=1, min_count=1)
            count = matched.sum(axis=1).where(matched.any(axis=1))
            current_coverage = actual_total / q.sum(axis=1, min_count=1)
            prior_coverage = prior_total / prior_q.sum(axis=1, min_count=1)
            current_weights = actual_qty.div(actual_total, axis=0)
            previous_weights = previous_qty.div(prior_total, axis=0)
            relative = actual / previous - 1
            reference = (previous_weights * previous).sum(axis=1, min_count=1)
            within = ((current_weights + previous_weights) * (actual - previous) * .5).sum(
                axis=1, min_count=1) / reference
            mix = ((current_weights - previous_weights) * (actual + previous) * .5).sum(
                axis=1, min_count=1) / reference
            change = (current_weights * actual).sum(axis=1, min_count=1).div(reference) - 1
            np.testing.assert_allclose(within + mix, change, atol=1.e-12, equal_nan=True)
            covered = count.ge(10) & current_coverage.ge(.8) & prior_coverage.ge(.8)
            variables = {
                "up": relative.gt(0).sum(axis=1) / count,
                "up5": relative.ge(.05).sum(axis=1) / count,
                "median_move": relative.median(axis=1),
                "iqr_move": relative.quantile(.75, axis=1) - relative.quantile(.25, axis=1),
                "within": within, "mix": mix,
            }
            result[f"common_markets_{window}"] = count.to_numpy()
            result[f"current_share_{window}"] = current_coverage.to_numpy()
            result[f"prior_share_{window}"] = prior_coverage.to_numpy()
            for name, values in variables.items():
                result[f"{name}_{window}"] = values.where(covered).to_numpy()
        features.append(result)
    return pd.concat(features, ignore_index=True), joined


def seasonal_features(panel):
    result = []
    for _, rows in panel.groupby("item"):
        dates = pd.DatetimeIndex(rows[DATE])
        logprice = rows.log_price.to_numpy()
        returned = rows.log_return.to_numpy()
        resolved = rows.resolved_at.to_numpy()
        old = {}
        for distance in range(1, 6):
            prior = dates - pd.DateOffset(years=distance)
            old[distance] = (
                dates.searchsorted(prior - pd.Timedelta(days=14), side="left"),
                dates.searchsorted(prior + pd.Timedelta(days=14), side="right"),
            )
        features = np.full((len(rows), len(SEASONAL)), np.nan)
        for i, day in enumerate(dates):
            idx = np.concatenate([np.arange(lo[i], hi[i]) for lo, hi in old.values()])
            if not len(idx):
                continue
            assert dates[idx].max() < day
            known = idx[np.isfinite(returned[idx])]
            assert (resolved[known] < day.to_datetime64()).all()
            q1, midpoint, q3 = np.quantile(logprice[idx], [.25, .5, .75])
            difference = logprice[i] - midpoint
            features[i, :2] = difference, difference / max(q3 - q1, .04)
            if len(known):
                features[i, 2:] = (
                    np.median(returned[known]), np.quantile(returned[known], .9),
                    np.mean(returned[known] >= np.log1p(.2)), np.log1p(len(known)),
                )
        result.append(pd.DataFrame(features, index=rows.index, columns=SEASONAL))
    return pd.concat(result).sort_index()


def build():
    panel, manifest = load_diff_panel()
    panel = panel.rename(columns={"target_date": "resolved_at"}).sort_values(["item", DATE], ignore_index=True)
    panel["origin_price"] = panel[PRICE]
    panel["actual_price"] = panel.target_price
    panel["log_price"] = np.log(panel.origin_price)
    panel["log_return"] = np.log(panel.actual_price / panel.origin_price)
    panel["spike_label"] = panel.actual_price.ge(1.2 * panel.origin_price).astype(int)
    panel["history_start"] = panel.groupby("item")[DATE].shift(27)
    market = pd.read_csv(MARKETS, dtype={"day": str, "market_code": str})
    market[DATE] = pd.to_datetime(market.pop("day"), format="%Y%m%d")
    market_x, coverage = market_features(panel, market)
    annual = seasonal_features(panel)
    lags = {f"lag_{k}": panel.groupby("item").log_price.shift(k) for k in range(28)}
    turns = 2 * np.pi * (panel[DATE].dt.dayofyear - 1) / 365.2425
    dow = 2 * np.pi * panel[DATE].dt.dayofweek / 7
    log_volume = np.log1p(panel[VOLUME])
    volume_center = log_volume.groupby(panel.item).rolling(28).median().droplevel(0).reindex(panel.index)
    additional = {"annual_sin": np.sin(turns), "annual_cos": np.cos(turns), "weekday_sin": np.sin(dow),
                  "weekday_cos": np.cos(dow), "volume_anomaly": log_volume - volume_center}
    items = pd.get_dummies(panel.item, prefix="crop", dtype=float)
    frame = pd.concat([panel, annual, pd.DataFrame(lags), pd.DataFrame(additional), items], axis=1).merge(
        market_x, on=["item", DATE], how="left", validate="one_to_one")
    frame = frame.loc[frame.actual_price.notna() & frame.history_start.notna()].copy()
    base = [*lags, *additional, *WEATHER, *DIFF_COLUMNS, *items]
    cov = [f"{name}_{span}" for name in COVERAGE for span in W] + [
        "market_hhi", "market_highest_share", "market_active",
    ]
    breadth = [f"{name}_{span}" for name in BREADTH for span in W]
    mix = [f"{name}_{span}" for name in MIX for span in W]
    arms = {
        "base": base, "seasonal": base + list(SEASONAL), "market_coverage": base + cov,
        "market_breadth": base + cov + breadth, "market_mix": base + cov + mix,
        "market_both": base + cov + breadth + mix,
        "seasonal_market": base + list(SEASONAL) + cov + breadth + mix,
    }
    assert np.isfinite(frame[base].to_numpy()).all()
    return frame, arms, market_x, coverage, manifest


def query(cut, source, frame):
    path = ARTIFACTS / "arima/long/both" / source
    locked = pd.read_csv(path, float_precision="round_trip", parse_dates=KEYS[1:]).sort_values(KEYS, ignore_index=True)
    query_frame = locked[KEYS + ["run_id"]].merge(frame, on=KEYS, validate="one_to_one", how="left")
    np.testing.assert_array_equal(query_frame.spike_label, locked.spike_label)
    np.testing.assert_allclose(query_frame.actual_price, locked.actual_price, rtol=0, atol=1.e-7)
    np.testing.assert_allclose(query_frame.origin_price, locked.origin_price, rtol=0, atol=1.e-7)
    assert query_frame[DATE].ge(cut).all() and (query_frame.resolved_at - query_frame[DATE]).dt.days.eq(7).all()
    return query_frame


def train_score(mode, pool, hold, fields, cutoff):
    train = pool.loc[pool.resolved_at.lt(cutoff)]
    assert train.resolved_at.max() < hold[DATE].min(), (cutoff, hold[DATE].min())
    x, z = train[fields], hold[fields]
    if mode == "hist_boost":
        model = HistGradientBoostingClassifier(max_iter=90, max_leaf_nodes=15, min_samples_leaf=45,
                                               learning_rate=.055, l2_regularization=2, early_stopping=False,
                                               random_state=3017)
    else:
        model = make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                              ExtraTreesClassifier(n_estimators=96, min_samples_leaf=15, max_features=.6,
                                                   random_state=3017, n_jobs=2))
    return model.fit(x, train.spike_label).predict_proba(z)[:, 1], len(train)


def score_incumbent(part, frame):
    name = "validation_raw.csv" if part == "validation" else "predictions.csv"
    path = ARTIFACTS / "neuralprophet/long/both" / name
    loaded = pd.read_csv(path, float_precision="round_trip", parse_dates=KEYS[1:])
    loaded = frame[KEYS + ["spike_label", "run_id"]].merge(loaded[KEYS + ["score", "spike_label", "run_id"]],
                                                       on=KEYS, validate="one_to_one")
    assert (loaded.run_id_x == loaded.run_id_y).all() and (loaded.spike_label_x == loaded.spike_label_y).all()
    return loaded.score.to_numpy()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    frame, arms, signals, audited, manifest = build()
    valid = query(FOLDS[0], "validation_raw.csv", frame)
    assert (len(valid), valid.spike_label.sum()) == (1191, 133)
    methods = list(product(FAMILIES, arms))
    names = ["|".join(m) for m in methods]
    estimates = {name: np.full(len(valid), np.nan) for name in names}
    fold_rows = []
    for start, end in zip(FOLDS[:-1], FOLDS[1:], strict=True):
        ix = np.flatnonzero(valid[DATE].ge(start) & valid[DATE].lt(end))
        fold = valid.iloc[ix].reset_index(drop=True)
        for (family, arm), name in zip(methods, names, strict=True):
            score, train_n = train_score(family, frame, fold, arms[arm], start)
            estimates[name][ix] = score
            ap, macro = label_scores(fold, score)
            fold_rows.append({"cutoff": str(start.date()), "candidate": name, "train_n": train_n,
                              "n": len(fold), "spikes": int(fold.spike_label.sum()), "ap": ap, "macro_ap": macro})
    incumbent = "neuralprophet|long|both"
    estimates[incumbent] = score_incumbent("validation", valid)
    thresholds = {name: validation_thresholds(valid, s) for name, s in estimates.items()}
    validation_performance = {name: label_scores(valid, s)[1] for name, s in estimates.items()}
    best = max(names, key=validation_performance.__getitem__)
    best_per_arm = {arm: max((name for name in names if name.endswith(f"|{arm}")),
                             key=validation_performance.__getitem__) for arm in arms}
    quotas = {item: len(rows) // 10 for item, rows in valid.groupby("item")}
    assert sum(quotas.values()) == 116
    audit = {
        "panel_sha256": manifest["sha256"], "market_sha256": hash_file(MARKETS),
        "script_sha256": hash_file(__import__("pathlib").Path(__file__)),
        "market_source": str(MARKETS.relative_to(ROOT)), "analysis_panel": str(PANEL.relative_to(ROOT)),
        "models": {"hist_boost": "90 iterations, 15 leaves, min leaf 45, L2=2, learning rate .055",
                   "extra_trees": "96 trees, min leaf 15, max features .6, training median/indicators"},
        "folds": [str(f.date()) for f in FOLDS], "resolved_before_training_boundary": True,
        "features": arms, "feature_coverage_floor": "10 matching positive markets and >=80% in both current and prior",
        "seasonal_window": "5 previous calendar years, ±14 calendar days around month/day; prior outcomes must be resolved",
        "seasonal_missing": "No prior-year history is left missing; extra-trees imputation uses each training fold only",
        "score_source_original": "factorial direct neuralprophet/long/both validation_raw, predictions",
        "sources_original": {s: hash_file(ARTIFACTS / "neuralprophet/long/both" / s)
                             for s in ("validation_raw.csv", "predictions.csv")},
        "selection": "highest crop-macro AP of pooled 2025 expanding-fold scores, deterministic first on tie",
        "selected": best, "selected_by_arm": best_per_arm, "validation_macro_ap": validation_performance,
        "cutoffs": thresholds, "fixed_2026_quota": quotas,
        "test_report_scope": "Previous experiments examined this 2026 test period. All new choices use 2025 only.",
        "versions": {"sklearn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__},
    }
    (OUT / "protocol_2025_lock.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    test = query(THROUGH, "test_raw.csv", frame)
    assert (len(test), test.spike_label.sum()) == (1099, 126)
    target_meta = [*KEYS, "spike_label", "run_id", "origin_price", "actual_price"]
    rows, stored = [], []
    test_scores = {name: train_score(family, frame, test, arms[arm], THROUGH)[0]
                   for (family, arm), name in zip(methods, names, strict=True)}
    test_scores[incumbent] = score_incumbent("test", test)
    for name, values in estimates.items():
        v_cut = threshold_alert(valid, values, thresholds[name])
        rows.extend(summarize(valid, values, v_cut, candidate=name, split="validation", policy="oof_cut"))
        stored.append(valid[target_meta].assign(candidate=name, split="validation", score=values, alarm_cut=v_cut))
        t_score = test_scores[name]
        t_cut = threshold_alert(test, t_score, thresholds[name])
        t_quota = fixed_count(test, t_score, quotas)
        rows.extend(summarize(test, t_score, t_cut, candidate=name, split="test", policy="oof_cut"))
        rows.extend(summarize(test, t_score, t_quota, candidate=name, split="test", policy="top116"))
        stored.append(test[target_meta].assign(candidate=name, split="test", score=t_score,
                                               alarm_cut=t_cut, alarm_top116=t_quota))
    # The incumbent's original 2026 alert policy uses one 2025 fit, as in the manuscript.
    original = pd.read_csv(ARTIFACTS / "neuralprophet/long/both/predictions.csv")
    np.testing.assert_array_equal(threshold_alert(test, test_scores[incumbent], thresholds[incumbent]), original.alert)
    weights, blocks = resample_weights(test, DRAWS)
    bootstrap = []
    opponent_pairs = [(best, incumbent), *[(name, f"{family}|base")
                       for (family, arm), name in zip(methods, names, strict=True) if arm != "base"]]
    scores = {name: weighted_metrics(test, test_scores[name], threshold_alert(test, test_scores[name], thresholds[name]),
                                     quotas, weights) for name in dict.fromkeys(sum(([a, b] for a, b in opponent_pairs), []))}
    for candidate, baseline in opponent_pairs:
        for metric in scores[candidate]:
            low, high = np.nanquantile(scores[candidate][metric] - scores[baseline][metric], [.025, .975])
            bootstrap.append({"candidate": candidate, "baseline": baseline, "metric": metric,
                              "lo95": low, "hi95": high, "blocks": blocks, "block_days": BLOCK_DAYS})
    period = audited[DATE].dt.year
    cover = audited.assign(year=period).groupby(["item", "year"], as_index=False).agg(n=("reconciled", "size"),
                                                                                   reconciled=("reconciled", "sum"))
    cover.to_csv(OUT / "source_reconciliation.csv", index=False, encoding="utf-8-sig")
    diagnostics = []
    for split, data in (("validation", valid), ("test", test)):
        for item, crop in data.groupby("item"):
            diagnostics.append(dict(split=split, item=item, rows=len(crop),
                                    historical=crop.season_deviation.notna().sum(),
                                    **{f"valid_{span}": crop[f"within_{span}"].notna().sum() for span in W}))
    pd.DataFrame(diagnostics).to_csv(OUT / "feature_coverage.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(bootstrap).to_csv(OUT / "bootstrap.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(fold_rows).to_csv(OUT / "cv_folds.csv", index=False, encoding="utf-8-sig")
    pd.concat(stored, ignore_index=True).to_csv(OUT / "predictions.csv", index=False, encoding="utf-8-sig")
    metrics = pd.DataFrame(rows)
    metrics.to_csv(OUT / "metrics.csv", index=False, encoding="utf-8-sig")
    print("selected", best, "selection AP", validation_performance[best], "reconciled", audited.reconciled.sum(), "/", len(audited))
    print(metrics.loc[metrics.item.eq("전체") & metrics.candidate.isin([best, incumbent]),
                      ["candidate", "split", "policy", "ap", "macro_ap", "f1", "alerts", "tp", "fp", "detected"]].to_string(index=False))


if __name__ == "__main__":
    main()
