"""Compare static GMM states and forward-only Markov states for exact-7 alerts."""
from __future__ import annotations

from itertools import product
import json
import os
from pathlib import Path
from time import perf_counter

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "2")

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.mixture import GaussianMixture
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from build_exact7_price_diff_panel import PRICE, load_diff_panel
from evaluate_exact7_matched_alert_budget import BLOCK_DAYS, DRAWS, resample_weights
from fv2_next_boosting_families import dataset, history
from fv2_next_crop_budget import difference
from fv2_next_regime_gated import BENCHMARK, COLUMNS, DATE, incumbent_scores
from fv2_next_regime_gated_high_target import probability_metrics
from fv2_next_score_ensemble import (
    ROOT, fixed_count, hash_file, label_scores, summarize, threshold_alert, validation_thresholds, weighted_metrics,
)

OUT = ROOT / "model_results/fv2_next_markov_states"
FEATURES_KEY = ["item", DATE]
VOLUME = "거래물량_kg"
VIEWS = {"price": ("state_return1", "state_return7", "state_log_volatility14"),
         "price_volume": ("state_return1", "state_return7", "state_log_volatility14", "state_volume_shock")}
N_STATES = (2, 3, 4)
MODELS = ("logistic", "hist_boost")
MODES = ("gmm", "forward_markov")
SEED = 61209


def history_inputs():
    panel, features, digest, count_market = dataset()
    raw, manifest = load_diff_panel()
    assert manifest["sha256"] == digest
    raw = raw.sort_values(FEATURES_KEY, ignore_index=True)
    raw["log_price"] = np.log(raw[PRICE])
    price = raw.groupby("item", sort=False).log_price
    raw["state_return1"] = price.diff()
    raw["state_return7"] = price.diff(7)
    volatility = raw.groupby("item", sort=False).state_return1.transform(
        lambda values: values.rolling(14, min_periods=10).std())
    raw["state_log_volatility14"] = np.log(volatility + 1.e-4)
    now_volume = np.log1p(raw[VOLUME])
    preceding = now_volume.groupby(raw.item, sort=False).transform(
        lambda val: val.shift(1).rolling(28, min_periods=14).median())
    raw["state_volume_shock"] = now_volume - preceding
    columns = [*VIEWS["price_volume"]]
    inputs = raw[FEATURES_KEY + columns].dropna().copy()
    assert np.isfinite(inputs[columns].to_numpy()).all()
    panel = panel.merge(inputs, on=FEATURES_KEY, validate="one_to_one")
    return panel, [*features, *columns], inputs, digest, count_market


def log_emissions(values, mus, covariance):
    diff = values[:, None, :] - mus[None, :, :]
    squared = (diff * diff / covariance[None, :, :]).sum(axis=2)
    normalize = np.log(2. * np.pi * covariance).sum(axis=1)
    return -.5 * (squared + normalize)


def forward(log_pdf, pi, transition):
    normalizer = logsumexp(log_pdf, axis=1, keepdims=True)
    emissions = np.exp(log_pdf - normalizer)
    alpha = np.empty_like(emissions)
    last = pi
    for idx, likelihood in enumerate(emissions):
        weighted = last * likelihood
        z = weighted.sum()
        assert z > 0 and np.isfinite(z)
        alpha[idx] = weighted / z
        last = alpha[idx] @ transition
    return alpha


def estimate_states(all_inputs, cutoff, end, view, count):
    parts, audit, scores = [], [], []
    features = list(VIEWS[view])
    for crop, entire in all_inputs.loc[all_inputs[DATE].le(end)].groupby("item", sort=True):
        fitting = entire[DATE].lt(cutoff).to_numpy()
        known = entire.loc[fitting, features].to_numpy()
        assert len(known) > 300 and entire.loc[fitting, DATE].max() < cutoff
        scaler = StandardScaler().fit(known)
        x = scaler.transform(entire[features].to_numpy())
        x = np.clip(x, -12, 12)
        mixture = GaussianMixture(n_components=count, covariance_type="diag", n_init=2, max_iter=180,
                                  reg_covar=.015, random_state=SEED)
        mixture.fit(x[fitting])
        assert mixture.converged_, (crop, view, count)
        order = np.argsort(mixture.means_[:, 1])
        mu, cov, pi = mixture.means_[order], mixture.covariances_[order], mixture.weights_[order]
        likelihood = log_emissions(x, mu, cov)
        full = likelihood + np.log(pi)
        gmm = np.exp(full - logsumexp(full, axis=1, keepdims=True))
        check = mixture.predict_proba(x[:30])[:, order]
        np.testing.assert_allclose(gmm[:30], check, rtol=0, atol=1.e-12)
        soft = gmm[fitting]
        transitions = soft[:-1].T @ soft[1:] + .5
        trans = transitions / transitions.sum(axis=1, keepdims=True)
        filtered = forward(likelihood, pi, trans)
        before_test_end = np.flatnonzero(fitting)[-1] + 10
        np.testing.assert_allclose(forward(likelihood[:before_test_end], pi, trans),
                                   filtered[:before_test_end], rtol=0, atol=1.e-13)
        for matrix in (gmm, filtered):
            np.testing.assert_allclose(matrix.sum(axis=1), 1, rtol=0, atol=1.e-12)
        scaled_means = scaler.inverse_transform(mu)
        for now in range(count):
            audit.append({
                "cutoff": str(cutoff.date()), "train_last": str(entire.loc[fitting, DATE].max().date()),
                "crop": crop, "view": view, "states": count, "component": now,
                "train_observations": len(known), "mixture_probability": float(pi[now]),
                "mean_return1_log": scaled_means[now, 0], "mean_return7_log": scaled_means[now, 1],
                "mean_log_volatility14": scaled_means[now, 2],
                "mean_volume_shock": scaled_means[now, 3] if len(features) == 4 else np.nan,
                "p_same_state": trans[now, now], "mean_state_duration_observations": 1 / (1 - trans[now, now]),
                **{f"p_next_{j}": value for j, value in enumerate(trans[now])},
            })
        h = lambda prob: -np.sum(np.where(prob > 0, prob * np.log(np.maximum(prob, 1.e-300)), 0), axis=1)
        scores.append({"cutoff": str(cutoff.date()), "crop": crop, "view": view, "states": count,
                       "held_x_n": int((~fitting).sum()),
                       "mean_l1_held": float(np.abs(gmm[~fitting] - filtered[~fitting]).sum(axis=1).mean()),
                       "mean_entropy_gmm_held": float(h(gmm[~fitting]).mean()),
                       "mean_entropy_markov_held": float(h(filtered[~fitting]).mean())})
        parts.append(entire[FEATURES_KEY].assign(
            **{f"gmm_{i}": gmm[:, i] for i in range(count)},
            **{f"forward_markov_{i}": filtered[:, i] for i in range(count)}))
    return pd.concat(parts, ignore_index=True), audit, scores


def prediction(model, x, z, y):
    started = perf_counter()
    if model == "hist_boost":
        estimator = HistGradientBoostingClassifier(max_iter=115, max_leaf_nodes=15, min_samples_leaf=45,
                                                  learning_rate=.045, l2_regularization=2.5,
                                                  early_stopping=False, random_state=SEED)
    else:
        estimator = make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                  StandardScaler(), LogisticRegression(C=.12, max_iter=500))
    score = estimator.fit(x, y).predict_proba(z)[:, 1]
    assert np.isfinite(score).all()
    return score, perf_counter() - started


def cv_turn(train, held, dates, fields, allow, year, stage):
    cutoff = pd.Timestamp(f"{year}-01-01")
    runtime, transitions, changes, predictions = [], [], [], {}
    state_views = sorted({(view, count) for model, mode, view, count in allow if mode != "none"})
    cached = {}
    for view, count in state_views:
        states, audit, delta = estimate_states(dates, cutoff, held[DATE].max(), view, count)
        transitions.extend(audit)
        changes.extend(delta)
        a, z = (frame[FEATURES_KEY].merge(states, on=FEATURES_KEY, how="left", validate="one_to_one")
                for frame in (train, held))
        assert not a.isna().any().any() and not z.isna().any().any()
        cached[(view, count)] = a, z
    x_base, z_base, y = train[fields].to_numpy(), held[fields].to_numpy(), train.spike_label.to_numpy()
    for model, mode, view, count in allow:
        if mode == "none":
            x, z = x_base, z_base
            tag = f"{model}|none"
        else:
            columns = [f"{mode}_{i}" for i in range(count)]
            fit_state, query_state = cached[(view, count)]
            x, z = (np.column_stack([base, subset[columns].to_numpy()])
                    for base, subset in ((x_base, fit_state), (z_base, query_state)))
            tag = f"{model}|{mode}|{view}|{count}"
        predictions[tag], seconds = prediction(model, x, z, y)
        runtime.append({"candidate": tag, "year": year, "stage": stage, "seconds": seconds,
                        "training_rows": len(train), "columns": x.shape[1],
                        "last_train_target": str(train.resolved_at.max().date())})
    return predictions, runtime, transitions, changes


def tag_for(spec):
    a, b, c, d = spec
    return f"{a}|{b}" if b == "none" else f"{a}|{b}|{c}|{d}"


def main():
    OUT.mkdir(exist_ok=True)
    start = perf_counter()
    panel, fields, raw, digest, n_market = history_inputs()
    all_specs = [(model, "none", "price", 0) for model in MODELS]
    all_specs += [*product(MODELS, MODES, VIEWS, N_STATES)]
    past_data, historical, runtime, transitions, state_delta = [], [], [], [], []
    locking = {}
    for year in (2023, 2024, 2025):
        train, held = history(panel, year)
        if year == 2025:
            result = pd.DataFrame(historical).groupby("candidate", sort=False).macro_ap.mean()
            selected = {}
            for model, mode in product(MODELS, MODES):
                candidates = [(model, mode, pack, count) for pack, count in product(VIEWS, N_STATES)]
                selected[(model, mode)] = max(candidates, key=lambda value: result[tag_for(value)])
            chosen = list(dict.fromkeys([*selected.values(),
                                        *((model, "none", "price", 0) for model in MODELS),
                                        *((spec[0], alternative, spec[2], spec[3]) for spec, alternative
                                          in product(selected.values(), MODES))]))
            lock_names = [tag_for(spec) for spec in [*selected.values(),
                                                   *((model, "none", "price", 0) for model in MODELS)]]
            stage = "selection"
        else:
            chosen, stage = all_specs, "profile_screen"
        performance, times, matrices, delta = cv_turn(train, held, raw, fields, chosen, year, stage)
        runtime.extend(times)
        transitions.extend(matrices)
        state_delta.extend(delta)
        if year == 2025:
            performance[BENCHMARK] = incumbent_scores(held, "validation")
        prevalence = held.item.map(train.groupby("item").spike_label.mean()).to_numpy()
        for name, score in performance.items():
            ap, macro = label_scores(held, score)
            brier = probability_metrics(held, score, prevalence)[0]["brier"]
            historical.append({"candidate": name, "year": year, "stage": stage, "fit_n": len(train),
                               "eval_n": len(held), "events": int(held.spike_label.sum()), "ap": ap,
                               "macro_ap": macro, "brier": brier})
            past_data.append(held[COLUMNS].assign(candidate=name, stage=stage, year=year, score=score))
        print("Markov historical filter", year, len(held), flush=True)
    frame = pd.DataFrame(historical)
    before = frame.loc[frame.stage.eq("selection")].set_index("candidate").loc[lock_names]
    best = before.macro_ap.idxmax()
    best_brier = before.brier.idxmin()
    cuts = {name: validation_thresholds(held, score) for name, score in performance.items()}
    quotas = {crop: len(rows) // 10 for crop, rows in held.groupby("item")}
    locking = {
        "target": "exact 7 calendar days and 20%, unchanged 2025/26 cohorts",
        "same_inputs": "All models see the same 89 base features and four same-time raw state inputs; state posteriors add a representation only.",
        "state_fit": "Per-crop diagonal GMM with 2-4 components, features available through prior year, no future outcome labels, order states by mean return7.",
        "transition": "Soft adjacent posteriors products summed across training trades, add 0.5 each entry, normalize rows. Not a Baum-Welch HMM fit.",
        "filter": "Initialize from crop GMM probabilities, recursively combine forward-propagated previous state with current Gaussian likelihood. Never smooth using future observations; prefix equivalence tested.",
        "state_input_options": VIEWS, "supervised": MODELS, "chosen_profiles": {"|".join(k): tag_for(v) for k, v in selected.items()},
        "selection": "2023-24 crop macro AP chooses state profile by family/mode. 2025 selects primary AP and separate Brier candidate. Include same profile opposite mode and same supervised no-state controls.",
        "chosen_by_ap": best, "chosen_by_brier": best_brier, "cutoffs": cuts, "quotas": quotas,
        "code_sha256": hash_file(Path(__file__)), "source_panel_sha256": digest, "reconciled_market_rows": n_market,
    }
    (OUT / "protocol_2025_lock.json").write_text(json.dumps(locking, ensure_ascii=False, indent=2), encoding="utf-8")
    frame.to_csv(OUT / "historical_selection.csv", index=False, encoding="utf-8-sig")
    pd.concat(past_data, ignore_index=True).to_csv(OUT / "pre2026_predictions.csv", index=False, encoding="utf-8-sig")
    print("Markov locked", best, best_brier, "seconds", round(perf_counter() - start, 2), flush=True)

    train, held = history(panel, 2026)
    assert (len(held), int(held.spike_label.sum())) == (1099, 126)
    assert len(held.loc[held.spike_label.eq(1), ["item", "run_id"]].drop_duplicates()) == 54
    outcomes, times, matrices, delta = cv_turn(train, held, raw, fields, chosen, 2026, "test")
    runtime.extend(times)
    transitions.extend(matrices)
    state_delta.extend(delta)
    outcomes[BENCHMARK] = incumbent_scores(held, "test")
    assert set(outcomes) == set(cuts)
    decision = {name: threshold_alert(held, values, cuts[name]) for name, values in outcomes.items()}
    fixed = {name: fixed_count(held, values, quotas) for name, values in outcomes.items()}
    prior = held.item.map(train.groupby("item").spike_label.mean()).to_numpy()
    results, brier, changes, saved = [], [], [], []
    for name, values in outcomes.items():
        saved.append(held[COLUMNS].assign(candidate=name, score=values, alert=decision[name], top116=fixed[name]))
        brier.extend(probability_metrics(held, values, prior, candidate=name))
        for label, alerts in (("cut", decision[name]), ("top116", fixed[name])):
            results.extend(summarize(held, values, alerts, candidate=name, policy=label))
            base = decision[BENCHMARK] if label == "cut" else fixed[BENCHMARK]
            changes.append({"candidate": name, "policy": label, **difference(held, alerts, base)})
    weights, blocks = resample_weights(held, DRAWS)
    comparisons = [(name, BENCHMARK) for name in dict.fromkeys((best, best_brier))]
    for spec in selected.values():
        name = tag_for(spec)
        match = tag_for((spec[0], "gmm" if spec[1] == "forward_markov" else "forward_markov", spec[2], spec[3]))
        comparisons.extend([(name, f"{spec[0]}|none"), (name, match)])
    boot = {name: weighted_metrics(held, values, decision[name], quotas, weights) for name, values in outcomes.items()}
    intervals = []
    y = held.spike_label.to_numpy()
    for name, base in dict.fromkeys(comparisons):
        signals = {metric: boot[name][metric] - boot[base][metric] for metric in boot[name]}
        actual = (outcomes[name] - y) ** 2 - (outcomes[base] - y) ** 2
        signals["brier"] = (weights @ actual) / weights.sum(axis=1)
        for metric, change in signals.items():
            lo, hi = np.nanquantile(change, [.025, .975])
            intervals.append({"candidate": name, "baseline": base, "metric": metric, "lo95": lo, "hi95": hi,
                              "draws": DRAWS, "blocks": blocks, "block_days": BLOCK_DAYS})
    result = pd.DataFrame(results)
    for name, rows in (("test_metrics", result), ("test_calibration", brier), ("episode_changes", changes),
                       ("test_bootstrap", intervals), ("runtime", runtime), ("latent_transitions", transitions),
                       ("latent_changes", state_delta)):
        pd.DataFrame(rows).to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8-sig")
    pd.concat(saved, ignore_index=True).to_csv(OUT / "test_predictions.csv", index=False, encoding="utf-8-sig")
    print(result.loc[result.item.eq("전체"), ["candidate", "policy", "ap", "macro_ap", "f1", "tp", "fp", "detected"]].to_string(index=False))
    print("elapsed seconds", round(perf_counter() - start, 2), flush=True)


if __name__ == "__main__":
    main()
