"""Forecast exact-seven-day returns with nonlinear boosted conditional quantiles."""
from __future__ import annotations

from itertools import product
import json
import os
from pathlib import Path
from time import perf_counter

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "2")

import catboost
import lightgbm
import numpy as np
import pandas as pd
import xgboost
from scipy.special import ndtr, ndtri

from evaluate_exact7_matched_alert_budget import BLOCK_DAYS, DRAWS, resample_weights
from fv2_next_boosting_families import (
    ENGINES, PROFILES, SEED, STEPS, THREADS, WEATHER, dataset, history, predict as binary_predict,
)
from fv2_next_crop_budget import difference
from fv2_next_regime_gated import BENCHMARK, COLUMNS, CUT, DATE, FIXED_SPINE, NP_SCORE, incumbent_scores
from fv2_next_regime_gated_high_target import probability_metrics, reliability
from fv2_next_score_ensemble import (
    ROOT, fixed_count, hash_file, label_scores, summarize, threshold_alert, validation_thresholds, weighted_metrics,
)

OUT = ROOT / "model_results/fv2_next_quantile_boosting"
ALPHAS = np.array([.05, .25, .50, .75, .90, .97])
LABELS = [f"return_q{int(q * 100):02d}" for q in ALPHAS]
Z = ndtri(ALPHAS)
MIN_SIGMA = .02
Q50 = int(np.where(ALPHAS == .5)[0][0])
METHODS = ("probit_cdf", "linear_cdf", "normal_local_iqr", "normal_crop_iqr", "median_rank", "binary")


def boosted_quantiles(engine, profile, train, held, fields, seed=SEED):
    start = perf_counter()
    depth = PROFILES[profile]
    x, z = train[fields].to_numpy(), held[fields].to_numpy()
    y = np.log(train.actual_price / train.origin_price).to_numpy()
    assert np.isfinite(y).all()
    if engine == "catboost":
        alpha = ",".join(f"{q:g}" for q in ALPHAS)
        model = catboost.CatBoostRegressor(loss_function=f"MultiQuantile:alpha={alpha}", iterations=STEPS,
                                          depth=depth, learning_rate=.045, l2_leaf_reg=4, random_seed=seed,
                                          thread_count=THREADS, allow_writing_files=False, verbose=False)
        raw = model.fit(x, y).predict(z)
    elif engine == "xgboost":
        model = xgboost.XGBRegressor(objective="reg:quantileerror", quantile_alpha=ALPHAS.tolist(),
                                     n_estimators=STEPS, max_depth=depth, learning_rate=.045, min_child_weight=8,
                                     subsample=1., colsample_bytree=.9, reg_lambda=3., random_state=seed,
                                     n_jobs=THREADS, tree_method="hist", verbosity=0)
        raw = model.fit(x, y).predict(z)
    else:
        assert engine == "lightgbm"
        columns = []
        for alpha in ALPHAS:
            model = lightgbm.LGBMRegressor(objective="quantile", alpha=alpha, n_estimators=STEPS,
                                           max_depth=depth, num_leaves=2 ** depth - 1, min_child_samples=40,
                                           learning_rate=.045, reg_lambda=3., colsample_bytree=.9,
                                           random_state=seed, n_jobs=THREADS, verbosity=-1,
                                           deterministic=True, force_col_wise=True)
            columns.append(model.fit(x, y).predict(z))
        raw = np.column_stack(columns)
    assert raw.shape == (len(held), len(ALPHAS)) and np.isfinite(raw).all(), (engine, raw.shape)
    return raw, perf_counter() - start


def extend_cdf(nodes, heights):
    # Predicted quantiles can cross or coincide. For duplicate levels use a single midpoint.
    unique, inverse = np.unique(nodes, return_inverse=True)
    if len(unique) == 1:
        return norm_floor_cdf(CUT, unique[0])
    ordinate = np.bincount(inverse, weights=heights) / np.bincount(inverse)
    lo = min(max(np.searchsorted(unique, CUT, side="right") - 1, 0), len(unique) - 2)
    slope = (ordinate[lo + 1] - ordinate[lo]) / max(unique[lo + 1] - unique[lo], 1.e-6)
    return ordinate[lo] + slope * (CUT - unique[lo])


def norm_floor_cdf(value, center):
    return (value - center) / MIN_SIGMA


def pooled_scale(train, held):
    y = np.log(train.actual_price / train.origin_price)
    value = y.groupby(train.item).quantile([.25, .75]).unstack()
    sigma = ((value[.75] - value[.25]) / (ndtri(.75) - ndtri(.25))).clip(lower=MIN_SIGMA)
    return held.item.map(sigma).to_numpy()


def probabilities(ordered, training_scale):
    q25, q50, q75 = ordered[:, 1], ordered[:, 2], ordered[:, 3]
    normal = np.maximum((q75 - q25) / (ndtri(.75) - ndtri(.25)), MIN_SIGMA)
    probit = np.array([ndtr(-extend_cdf(row, Z)) for row in ordered])
    linear = np.array([1 - extend_cdf(row, ALPHAS) if row[0] != row[-1]
                       else ndtr(-norm_floor_cdf(CUT, row[0])) for row in ordered])
    result = {
        "probit_cdf": probit,
        "linear_cdf": linear,
        "normal_local_iqr": ndtr((q50 - CUT) / normal),
        "normal_crop_iqr": ndtr((q50 - CUT) / training_scale),
        "median_rank": q50,
    }
    for name in result:
        if name != "median_rank":
            result[name] = result[name].clip(1.e-6, 1 - 1.e-6)
        assert np.isfinite(result[name]).all()
    return result


def diagnostics(raw, monotonic, held, engine, profile, year, stage, runtime):
    y = np.log(held.actual_price.to_numpy() / held.origin_price.to_numpy())
    error = y[:, None] - monotonic
    pinball = np.where(error >= 0, ALPHAS * error, (ALPHAS - 1) * error)
    return dict(engine=engine, profile=profile, year=year, stage=stage, fit_predict_seconds=runtime,
                rows=len(held), crossing_rows=int((np.diff(raw, axis=1) < 0).any(axis=1).sum()),
                past_price_mae=float(np.mean(np.abs(held.origin_price.to_numpy() * np.exp(monotonic[:, Q50])
                                                - held.actual_price.to_numpy()))),
                return_median_mae=float(np.mean(np.abs(error[:, Q50]))),
                pinball_mean=float(pinball.mean()),
                **{f"coverage_q{int(q*100):02d}": float(np.mean(error[:, i] <= 0)) for i, q in enumerate(ALPHAS)},
                **{f"pinball_q{int(q*100):02d}": float(pinball[:, i].mean()) for i, q in enumerate(ALPHAS)})


def forecast_profiles(train, held, fields, profiles, year, stage):
    scores, overview, output, durations = {}, [], [], []
    scale = pooled_scale(train, held)
    for (engine, profile), requested in profiles.items():
        if requested - {"binary"}:
            raw, elapsed = boosted_quantiles(engine, profile, train, held, fields)
            ordered = np.sort(raw, axis=1)
            overview.append(diagnostics(raw, ordered, held, engine, profile, year, stage, elapsed))
            output.append(held[COLUMNS].assign(engine=engine, profile=profile, year=year, stage=stage,
                                               **dict(zip(LABELS, ordered.T, strict=True))))
            for method, values in probabilities(ordered, scale).items():
                if method in requested:
                    scores[f"{engine}|{method}|{profile}"] = values
            durations.append({"engine": engine, "profile": profile, "type": "quantile_fit",
                              "year": year, "stage": stage, "fit_predict_seconds": elapsed})
        if "binary" in requested:
            values, elapsed = binary_predict((engine, "classify", profile), train, held, fields)
            scores[f"{engine}|binary|{profile}"] = values
            durations.append({"engine": engine, "profile": profile, "type": "binary_fit",
                              "year": year, "stage": stage, "fit_predict_seconds": elapsed})
    return scores, overview, output, durations


def fold_stats(rows, archive, forecasts, train, held, year, stage):
    reference = held.item.map(train.groupby("item").spike_label.mean()).to_numpy()
    for candidate, score in forecasts.items():
        ap, macro = label_scores(held, score)
        probability = None if "|median_rank|" in candidate else probability_metrics(held, score, reference)[0]
        rows.append(dict(candidate=candidate, year=year, stage=stage, n=len(held),
                         fit_n=len(train), last_train_target=str(train.resolved_at.max().date()),
                         events=int(held.spike_label.sum()), ap=ap, macro_ap=macro,
                         brier=probability["brier"] if probability else np.nan))
        archive.append(held[COLUMNS].assign(candidate=candidate, year=year, stage=stage, score=score))


def select_profiles(screen):
    mean_macro = screen.groupby("candidate", sort=False).macro_ap.mean()
    selected = {}
    for engine, method in product(ENGINES, METHODS):
        choices = [f"{engine}|{method}|{profile}" for profile in PROFILES]
        best = max(choices, key=lambda candidate: mean_macro[candidate])
        selected[(engine, method)] = best.rsplit("|", 1)[-1]
    return selected


def compute_profiles(specs, include_binary_match=True):
    result = {}
    for (engine, method), profile in specs.items():
        result.setdefault((engine, profile), set()).add(method)
        if include_binary_match:
            result[(engine, profile)].add("binary")
    return result


def main():
    OUT.mkdir(exist_ok=True)
    start = perf_counter()
    panel, fields, digest, n_market = dataset()
    stage_rows, historic, quantile_diag, runtime_rows, past_quantiles = [], [], [], [], []
    all_profiles = {(engine, profile): set(METHODS) for engine, profile in product(ENGINES, PROFILES)}
    for year in (2023, 2024):
        train, held = history(panel, year)
        predictions, diagnostics_rows, quantiles, times = forecast_profiles(train, held, fields, all_profiles, year, "profile_screen")
        fold_stats(stage_rows, historic, predictions, train, held, year, "profile_screen")
        quantile_diag.extend(diagnostics_rows)
        past_quantiles.extend(quantiles)
        runtime_rows.extend(times)
        print("quantile profile screen", year, len(held), "seconds", round(perf_counter() - start, 1), flush=True)
    selected = select_profiles(pd.DataFrame(stage_rows))
    profiles = compute_profiles(selected)
    train, held = history(panel, 2025)
    assert (len(held), held.spike_label.sum()) == (1191, 133)
    calibration, diag_rows, v_quantiles, times = forecast_profiles(train, held, fields, profiles, 2025, "selection")
    calibration[BENCHMARK] = incumbent_scores(held, "validation")
    fold_stats(stage_rows, historic, calibration, train, held, 2025, "selection")
    quantile_diag.extend(diag_rows)
    runtime_rows.extend(times)
    past_quantiles.extend(v_quantiles)
    stage_table = pd.DataFrame(stage_rows)
    recent = stage_table.loc[stage_table.year.eq(2025)].set_index("candidate")
    finalist_keys = [f"{engine}|{method}|{profile}" for (engine, method), profile in selected.items()]
    forward = recent.loc[finalist_keys]
    best_ap = forward.macro_ap.idxmax()
    best_brier = forward.brier.idxmin()
    quantile_keys = forward.index[~forward.index.str.contains(r"\|binary\||\|median_rank\|")]
    best_quantile = forward.loc[quantile_keys].macro_ap.idxmax()
    best_prob_brier = forward.loc[quantile_keys].brier.idxmin()
    thresholds = {name: validation_thresholds(held, score) for name, score in calibration.items()}
    quota = {crop: len(group) // 10 for crop, group in held.groupby("item")}
    assert sum(quota.values()) == 116
    locked = {
        "frozen_panel_sha256": digest, "market_item_days_reconciled": n_market,
        "weather_reconstruction_sha256": hash_file(WEATHER), "columns": fields, "script_sha256": hash_file(Path(__file__)),
        "target": "log(P_t+7/P_t), t+7 calendar days. Identical spike indicator P_t+7 >= 1.2*P_t.",
        "fit_modes": {"catboost": "MultiQuantile joint", "xgboost": "reg:quantileerror multi-alpha",
                      "lightgbm": "one quantile objective per alpha", "binary_controls": "original engines and depths"},
        "distribution": "Monotone quantiles by within-row rearrangement; probit or probability-space piecewise CDF and tail extrapolation; robust Gaussian q50 with either local q75-q25 or crop-specific prior returns IQR. Median ranks are probability-free.",
        "fit_resolution": "Every year's fit uses older rows whose target price is resolved strictly before Jan 1. Depth profiles selected 2023–24, method-family choices fixed by 2025 only.",
        "selection": "From each engine/method's winning depth in 2023–24, 2025 ranks candidate by crop-macro AP and probability Brier separately. Include exact same-depth binary controls.",
        "iqr_floor": MIN_SIGMA, "alphas": ALPHAS.tolist(), "rounds": STEPS, "seed": SEED, "threads": THREADS,
        "selected_profiles": {"|".join(k): v for k, v in selected.items()},
        "best_by_ap": best_ap, "best_by_brier": best_brier, "best_quantile_by_ap": best_quantile,
        "best_quantile_by_brier": best_prob_brier,
        "cutoffs": thresholds, "quota": quota,
        "versions": {"lightgbm": lightgbm.__version__, "xgboost": xgboost.__version__, "catboost": catboost.__version__},
    }
    (OUT / "protocol_2025_lock.json").write_text(json.dumps(locked, indent=2, ensure_ascii=False), encoding="utf-8")
    stage_table.to_csv(OUT / "screen_2023_2025.csv", index=False, encoding="utf-8-sig")
    pd.concat(historic, ignore_index=True).to_csv(OUT / "pre2026_predictions.csv", index=False, encoding="utf-8-sig")
    pd.concat(past_quantiles, ignore_index=True).to_csv(OUT / "pre2026_quantiles.csv", index=False, encoding="utf-8-sig")
    print("locked AP", best_ap, "Brier", best_brier, "quantile choices", best_quantile, best_prob_brier, flush=True)

    train, held = history(panel, 2026)
    assert (len(held), int(held.spike_label.sum())) == (1099, 126)
    assert len(held.loc[held.spike_label.eq(1), ["item", "run_id"]].drop_duplicates()) == 54
    result, final_diag, final_quantiles, times = forecast_profiles(train, held, fields, profiles, 2026, "test")
    result[BENCHMARK] = incumbent_scores(held, "test")
    quantile_diag.extend(final_diag)
    runtime_rows.extend(times)
    assert set(result) == set(calibration)
    reference = held.item.map(train.groupby("item").spike_label.mean()).to_numpy()
    flags = {name: threshold_alert(held, score, thresholds[name]) for name, score in result.items()}
    fixed = {name: fixed_count(held, score, quota) for name, score in result.items()}
    performance, caliber, reliab, ep_changes, saved = [], [], [], [], []
    for name, score in result.items():
        saved.append(held[COLUMNS].assign(candidate=name, score=score, alert=flags[name], top116=fixed[name]))
        for policy, decisions in (("operational_cut", flags[name]), ("top116", fixed[name])):
            performance.extend(summarize(held, score, decisions, candidate=name, policy=policy))
            ep_changes.append({"candidate": name, "policy": policy, **difference(
                held, decisions, flags[BENCHMARK] if policy == "operational_cut" else fixed[BENCHMARK])})
        if "|median_rank|" not in name:
            caliber.extend(probability_metrics(held, score, reference, candidate=name))
            reliab.extend(reliability(held, score, candidate=name))
    pairs = []
    for name in dict.fromkeys((best_ap, best_brier, best_quantile, best_prob_brier)):
        engine, method, profile = name.split("|")
        pairs.append((name, BENCHMARK))
        if method != "binary":
            pairs.append((name, f"{engine}|binary|{profile}"))
    weights, blocks = resample_weights(held, DRAWS)
    stats = {name: weighted_metrics(held, result[name], flags[name], quota, weights)
             for name in dict.fromkeys(c for pair in pairs for c in pair)}
    ints = []
    y = held.spike_label.to_numpy()
    for name, baseline in pairs:
        diff = {metric: stats[name][metric] - stats[baseline][metric] for metric in stats[name]}
        if "|median_rank|" not in name and "|median_rank|" not in baseline:
            errs = (result[name] - y) ** 2 - (result[baseline] - y) ** 2
            diff["brier"] = (weights @ errs) / weights.sum(axis=1)
        for metric, values in diff.items():
            lo, hi = np.nanquantile(values, [.025, .975])
            ints.append(dict(candidate=name, baseline=baseline, metric=metric, lo95=lo, hi95=hi, draws=DRAWS,
                             blocks=blocks, block_days=BLOCK_DAYS))
    output = pd.DataFrame(performance)
    output.to_csv(OUT / "test_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(caliber).to_csv(OUT / "test_calibration.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(reliab).to_csv(OUT / "test_reliability.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(ep_changes).to_csv(OUT / "episode_changes.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(ints).to_csv(OUT / "test_bootstrap.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(quantile_diag).to_csv(OUT / "quantile_diagnostics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(runtime_rows).to_csv(OUT / "runtime.csv", index=False, encoding="utf-8-sig")
    pd.concat(saved, ignore_index=True).to_csv(OUT / "test_predictions.csv", index=False, encoding="utf-8-sig")
    pd.concat(final_quantiles, ignore_index=True).to_csv(OUT / "test_quantiles.csv", index=False, encoding="utf-8-sig")
    keep = [best_ap, best_brier, best_quantile, best_prob_brier, BENCHMARK]
    print(output.loc[output.item.eq("전체") & output.candidate.isin(keep),
                     ["candidate", "policy", "ap", "macro_ap", "f1", "alerts", "tp", "fp", "detected"]].to_string(index=False))
    print(pd.DataFrame(caliber).loc[lambda frame: frame.item.eq("전체") & frame.candidate.isin(keep),
                                   ["candidate", "brier", "mean_pred", "fixed_bin_ECE"]].to_string(index=False))
    print("elapsed seconds", round(perf_counter() - start, 2), flush=True)


if __name__ == "__main__":
    main()
