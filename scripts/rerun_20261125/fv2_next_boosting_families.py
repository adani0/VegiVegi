"""Compare three actual boosting engines on one frozen weather/market design."""
from __future__ import annotations

import json
import os
from itertools import product
from pathlib import Path
from time import perf_counter

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "2")

import catboost
import lightgbm
import numpy as np
import pandas as pd
import xgboost

from evaluate_exact7_matched_alert_budget import BLOCK_DAYS, DRAWS, resample_weights
from fv2_next_crop_budget import difference
from fv2_next_regime_gated import (
    ARCHIVE, BENCHMARK, COLUMNS, DATE, FIXED_SPINE, NP_SCORE, attach, incumbent_scores, read_spine,
)
from fv2_next_regime_gated_high_target import probability_metrics
from fv2_next_score_ensemble import (
    ROOT, fixed_count, hash_file, label_scores, summarize, threshold_alert, validation_thresholds, weighted_metrics,
)
from fv2_next_seasonal_market import MARKETS, build

OUT = ROOT / "model_results/fv2_next_boosting_families"
WEATHER = ROOT / "model_results/fv2_next_weather_preprocess/weather_features.csv.gz"
WEATHER_PROTOCOL = WEATHER.with_name("protocol_before_test.json")
COLUMNS_ONLY = ["item", DATE]
PROFILES = {"small": 3, "medium": 5}
ENGINES = ("catboost", "xgboost", "lightgbm")
LOSSES = ("classify", "pairwise")
SEED = 3017
STEPS = 145
THREADS = 2


def dataset():
    frame, arms, _, reconciled, manifest = build()
    assert reconciled.reconciled.all(), "Reconstructed markets disagree with the frozen national panel"
    weather_protocol = json.loads(WEATHER_PROTOCOL.read_text(encoding="utf-8"))
    assert weather_protocol["frozen_panel_sha256"] == manifest["sha256"]
    wea = manifest["weather_columns"]
    reconstruction = pd.read_csv(WEATHER, usecols=COLUMNS_ONLY + wea, parse_dates=[DATE], float_precision="round_trip")
    assert len(reconstruction) == 13598 and not reconstruction.duplicated(COLUMNS_ONLY).any()
    reconstructed = reconstruction.rename(columns={name: f"station_{name}" for name in wea})
    merged = frame.merge(reconstructed, on=COLUMNS_ONLY, validate="one_to_one")
    assert len(merged) == len(frame)
    for name in wea:
        np.testing.assert_allclose(merged[name], merged[f"station_{name}"], rtol=0, atol=1.e-7)
    old_two = {"temp_mean_c_mean_7d_lag3", "rain_reported_sum_7d_lag3"}
    features = [name for name in arms["market_both"] if name not in old_two]
    features.extend(f"station_{name}" for name in wea)
    assert len(features) == len(set(features))
    assert (merged.resolved_at - merged[DATE]).dt.days.eq(7).all()
    return merged, features, manifest["sha256"], len(reconciled)


def model(engine, loss, depth):
    if engine == "catboost":
        options = dict(iterations=STEPS, depth=depth, learning_rate=.045, l2_leaf_reg=4,
                       random_seed=SEED, thread_count=THREADS, allow_writing_files=False, verbose=False)
        if loss == "classify":
            return catboost.CatBoostClassifier(loss_function="Logloss", **options)
        return catboost.CatBoostRanker(loss_function="PairLogit", **options)
    if engine == "xgboost":
        options = dict(n_estimators=STEPS, max_depth=depth, learning_rate=.045, min_child_weight=8,
                       subsample=1., colsample_bytree=.9, reg_lambda=3., random_state=SEED, n_jobs=THREADS,
                       tree_method="hist", verbosity=0)
        if loss == "classify":
            return xgboost.XGBClassifier(objective="binary:logistic", **options)
        return xgboost.XGBRanker(objective="rank:pairwise", lambdarank_pair_method="topk",
                                 lambdarank_num_pair_per_sample=8, **options)
    assert engine == "lightgbm"
    options = dict(n_estimators=STEPS, max_depth=depth, num_leaves=2 ** depth - 1, min_child_samples=40,
                   learning_rate=.045, reg_lambda=3., colsample_bytree=.9, random_state=SEED, n_jobs=THREADS,
                   verbosity=-1, deterministic=True, force_col_wise=True)
    if loss == "classify":
        return lightgbm.LGBMClassifier(objective="binary", **options)
    return lightgbm.LGBMRanker(objective="lambdarank", label_gain=[0, 1],
                              lambdarank_truncation_level=8, **options)


def predict(spec, train, held, fields):
    engine, loss, profile = spec
    started = perf_counter()
    estimator = model(engine, loss, PROFILES[profile])
    fit_kw = {}
    if loss == "pairwise":
        period = train[DATE].dt.strftime("%Y-%m")
        query_label = train.item + "|" + period
        order = np.argsort(query_label.to_numpy(), kind="stable")
        train = train.iloc[order]
        values, query_sizes = np.unique(query_label.iloc[order], return_counts=True)
        if engine == "catboost":
            query_id = np.repeat(np.arange(len(values)), query_sizes)
            fit_kw = {"group_id": query_id}
        else:
            fit_kw = {"group": query_sizes.tolist()}
    x, z = train[fields].to_numpy(), held[fields].to_numpy()
    # All engines receive the same native missing-value pattern.
    assert not np.isinf(x).any() and not np.isinf(z).any()
    y = train.spike_label.to_numpy()
    if engine == "catboost" and loss == "pairwise":
        estimator.fit(catboost.Pool(x, y, **fit_kw))
    else:
        estimator.fit(x, y, **fit_kw)
    values = estimator.predict_proba(z)[:, 1] if loss == "classify" else estimator.predict(z)
    assert np.isfinite(values).all() and np.unique(values).size > 10
    return values, perf_counter() - started


def history(frame, year):
    cutoff = pd.Timestamp(f"{year}-01-01")
    fit = frame.loc[frame.resolved_at.lt(cutoff)]
    if year in (2023, 2024):
        sample = read_spine(ARCHIVE)
        sample = sample.loc[sample[DATE].dt.year.eq(year)]
    else:
        sample = read_spine(FIXED_SPINE / ("validation_raw.csv" if year == 2025 else "test_raw.csv"))
    held = attach(frame, sample)
    assert fit.resolved_at.max() < cutoff <= held[DATE].min()
    return fit, held


def rows(rows_out, predictions_out, year, phase, train, held, score, tag, seconds):
    ap, macro = label_scores(held, score)
    rows_out.append({"candidate": tag, "year": year, "stage": phase, "train_n": len(train),
                     "eval_n": len(held), "spikes": int(held.spike_label.sum()), "ap": ap, "macro_ap": macro,
                     "fit_predict_seconds": seconds, "last_training_target": str(train.resolved_at.max().date())})
    predictions_out.append(held[COLUMNS].assign(candidate=tag, year=year, stage=phase, score=score))


def main():
    OUT.mkdir(exist_ok=True)
    panel, fields, source_sha, reconciled = dataset()
    print("canonical features", len(fields), "reconciled market item-days", reconciled, flush=True)
    first = [*product(ENGINES, LOSSES, PROFILES)]
    ledger, saved = [], []
    start = perf_counter()
    for year in (2023, 2024):
        train, held = history(panel, year)
        for spec in first:
            score, spent = predict(spec, train, held, fields)
            rows(ledger, saved, year, "profile_screen", train, held, score, "|".join(spec), spent)
        print("profile screen finished", year, len(train), len(held), flush=True)
    older = pd.DataFrame(ledger).groupby("candidate", sort=False).macro_ap.mean()
    survivors = []
    for engine, loss in product(ENGINES, LOSSES):
        choices = [(engine, loss, profile) for profile in PROFILES]
        survivors.append(max(choices, key=lambda spec: older["|".join(spec)]))
    train, held = history(panel, 2025)
    assert (len(held), held.spike_label.sum()) == (1191, 133)
    cal_scores = {}
    for spec in survivors:
        score, spent = predict(spec, train, held, fields)
        candidate = "|".join(spec)
        rows(ledger, saved, 2025, "family_selection", train, held, score, candidate, spent)
        cal_scores[candidate] = score
    inc_scores = incumbent_scores(held, "validation")
    rows(ledger, saved, 2025, "incumbent", train, held, inc_scores, BENCHMARK, 0.)
    screening = pd.DataFrame(ledger)
    later = screening.loc[screening.stage.eq("family_selection")].set_index("candidate")
    chosen = later.macro_ap.idxmax()
    best_in_objective = {loss: later.loc[later.index.str.contains(loss)].macro_ap.idxmax() for loss in LOSSES}
    cal_scores[BENCHMARK] = inc_scores
    cuts = {name: validation_thresholds(held, score) for name, score in cal_scores.items()}
    quota = {crop: len(frame) // 10 for crop, frame in held.groupby("item")}
    assert sum(quota.values()) == 116
    protocol = {
        "panel_sha256": source_sha, "market_source_sha256": hash_file(MARKETS),
        "reconstructed_station_features_sha256": hash_file(WEATHER),
        "weather_provenance_sha256": hash_file(WEATHER_PROTOCOL),
        "source_spine_2023_2024_sha256": hash_file(ARCHIVE),
        "source_spine_2025_sha256": hash_file(FIXED_SPINE / "validation_raw.csv"),
        "code_sha256": hash_file(Path(__file__)),
        "same_inputs": fields, "market_reconciled_days": reconciled,
        "same_cohort": "Exact 7 calendar days; 20% price rise. Each training fold requires target prices resolved before Jan 1.",
        "representations": "Recent 28 log-price observations, price differences, calendar, log volume anomaly, 18 reconstructed origin-weighted station summaries, reconstructed market coverage/breadth/midpoint decomposition including share changes.",
        "rank_groups": "Training only: same crop and calendar month. Real objectives CatBoost PairLogit, XGB rank:pairwise, LGBM LambdaRank. No future group outcomes in prediction; continuous raw rank scores are not calibrated probabilities.",
        "profile_screen": "Two tree depth profiles fit with fixed 145 iterations/learning rate and complexity controls of each implementation; choose by mean crop-macro AP of 2023 and 2024, per library and objective.",
        "library_selection": "After tree size selection, rank six candidates on 2025 crop-macro AP. Fit survivors before 2026 without tuning on 2026.",
        "scores_2026": "Operational cutoff from full 2025 negative scores allowing <=10%, and retrospective top29 per crop.",
        "chosen": chosen, "best_in_objective": best_in_objective, "survivors": survivors,
        "full_2025_operating_cutoffs": cuts, "quotas": quota, "thread_count": THREADS,
        "versions": {"catboost": catboost.__version__, "xgboost": xgboost.__version__,
                     "lightgbm": lightgbm.__version__, "numpy": np.__version__, "pandas": pd.__version__},
    }
    (OUT / "protocol_2025_lock.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8")
    screening.to_csv(OUT / "historical_selection.csv", index=False, encoding="utf-8-sig")
    pd.concat(saved, ignore_index=True).to_csv(OUT / "pre2026_predictions.csv", index=False, encoding="utf-8-sig")
    print("locked", chosen, best_in_objective, "seconds", round(perf_counter() - start, 2), flush=True)

    train, held = history(panel, 2026)
    assert (len(held), held.spike_label.sum()) == (1099, 126)
    assert held.loc[held.spike_label.eq(1), ["item", "run_id"]].drop_duplicates().shape[0] == 54
    forecasts, times = {}, []
    for spec in survivors:
        candidate = "|".join(spec)
        forecasts[candidate], spent = predict(spec, train, held, fields)
        times.append({"candidate": candidate, "stage": "test", "fit_predict_seconds": spent, "train_n": len(train)})
    forecasts[BENCHMARK] = incumbent_scores(held, "test")
    cut_alert = {name: threshold_alert(held, score, cuts[name]) for name, score in forecasts.items()}
    fixed = {name: fixed_count(held, score, quota) for name, score in forecasts.items()}
    reference = held.item.map(train.groupby("item").spike_label.mean()).to_numpy()
    test, operational, diagnostics, delta, pairs = [], [], [], [], []
    test_weights, blocks = resample_weights(held, DRAWS)
    bootstrap = {}
    for candidate, score in forecasts.items():
        test.append(held[COLUMNS].assign(candidate=candidate, score=score,
                                        alert=cut_alert[candidate], top116=fixed[candidate]))
        for label, alarm in (("cut", cut_alert[candidate]), ("top116", fixed[candidate])):
            operational.extend(summarize(held, score, alarm, candidate=candidate, policy=label))
            delta.append({"candidate": candidate, "policy": label, **difference(
                held, alarm, cut_alert[BENCHMARK] if label == "cut" else fixed[BENCHMARK])})
        if "|classify|" in candidate or candidate == BENCHMARK:
            diagnostics.extend(probability_metrics(held, score, reference, candidate=candidate))
        bootstrap[candidate] = weighted_metrics(held, score, cut_alert[candidate], quota, test_weights)
    pairs.append((chosen, BENCHMARK))
    for engine in ENGINES:
        family = {"classify": None, "pairwise": None}
        for e, loss, profile in survivors:
            if engine == e:
                family[loss] = "|".join((e, loss, profile))
        pairs.append((family["pairwise"], family["classify"]))
    interval_rows = []
    for name, base in pairs:
        for metric, values in bootstrap[name].items():
            low, high = np.nanquantile(values - bootstrap[base][metric], [.025, .975])
            interval_rows.append({"candidate": name, "reference": base, "metric": metric,
                                  "lo95": low, "hi95": high, "block_days": BLOCK_DAYS,
                                  "blocks": blocks, "draws": DRAWS})
    pd.concat(test, ignore_index=True).to_csv(OUT / "test_predictions.csv", index=False, encoding="utf-8-sig")
    summary = pd.DataFrame(operational)
    for name, data in (
        ("test_metrics", summary), ("test_calibration_classifier", pd.DataFrame(diagnostics)),
        ("episode_changes_vs_np", pd.DataFrame(delta)), ("test_bootstrap", pd.DataFrame(interval_rows)),
        ("test_runtime", pd.DataFrame(times)),
    ):
        data.to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8-sig")
    print(summary.loc[summary.item.eq("전체"),
                      ["candidate", "policy", "ap", "macro_ap", "f1", "alerts", "tp", "fp", "detected"]].to_string(index=False))
    print("elapsed seconds", round(perf_counter() - start, 2), flush=True)


if __name__ == "__main__":
    main()
