"""Fit actual Gaussian Markov-switching emissions and compare causal state features."""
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
from sklearn.mixture import GaussianMixture
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

from evaluate_exact7_matched_alert_budget import BLOCK_DAYS, DRAWS, resample_weights
from fv2_next_boosting_families import history
from fv2_next_crop_budget import difference
from fv2_next_markov_states import FEATURES_KEY, MODELS, SEED, history_inputs, prediction
from fv2_next_regime_gated import BENCHMARK, COLUMNS, DATE, ROOT, incumbent_scores
from fv2_next_regime_gated_high_target import probability_metrics
from fv2_next_score_ensemble import (
    fixed_count, hash_file, label_scores, summarize, threshold_alert, validation_thresholds, weighted_metrics,
)

OUT = ROOT / "model_results/fv2_next_markov_switching"
MODES = ("none", "gmm", "independent_hmm_emissions", "filtered_hmm")


def states(raw, cutoff, last):
    stacked, summaries = [], []
    early = raw.loc[raw[DATE].le(last)]
    for crop, group in early.groupby("item", sort=True):
        past = group[DATE].lt(cutoff).to_numpy()
        y = group.state_return1.to_numpy()
        mean, sd = y[past].mean(), y[past].std()
        x = np.clip((y - mean) / sd, -12., 12.)
        initial = MarkovRegression(x[past], k_regimes=2, trend="c", switching_variance=True)
        result = initial.fit(method="bfgs", maxiter=140, em_iter=12, disp=False)
        if not result.mle_retvals["converged"]:
            result = initial.fit(start_params=result.params, method="powell", maxiter=220, em_iter=0, disp=False)
        assert result.mle_retvals["converged"] and np.isfinite(result.params).all(), (crop, cutoff)
        params = dict(zip(initial.param_names, result.params, strict=True))
        centers = np.array([params[f"const[{i}]"] for i in range(2)])
        variance = np.array([params[f"sigma2[{i}]"] for i in range(2)])
        assert (variance > 0).all()
        order = np.argsort(variance)
        engine = MarkovRegression(x, k_regimes=2, trend="c", switching_variance=True)
        with_data = engine.filter(result.params)
        forward = with_data.filtered_marginal_probabilities
        prefix = int(past.sum()) + 17
        shorter = MarkovRegression(x[:prefix], k_regimes=2, trend="c", switching_variance=True)
        forward_short = shorter.filter(result.params).filtered_marginal_probabilities
        np.testing.assert_allclose(forward[:prefix], forward_short, rtol=0, atol=1.e-13)
        p = initial.regime_transition_matrix(result.params)[:, :, 0]
        pi = initial.initial_probabilities(result.params)
        np.testing.assert_allclose(p @ pi, pi, atol=1.e-9)
        likelihood = -.5 * (np.log(2 * np.pi * variance) + (x[:, None] - centers) ** 2 / variance)
        independent = likelihood + np.log(pi)
        independent = np.exp(independent - logsumexp(independent, axis=1, keepdims=True))

        mixture = GaussianMixture(n_components=2, covariance_type="diag", reg_covar=.002,
                                  random_state=SEED, n_init=3, max_iter=140)
        mixture.fit(x[past, None])
        assert mixture.converged_
        components = np.argsort(mixture.covariances_[:, 0])
        responsibility = mixture.predict_proba(x[:, None])
        stacked.append(group[FEATURES_KEY].assign(
            gmm=responsibility[:, components[-1]], independent_hmm_emissions=independent[:, order[-1]],
            filtered_hmm=forward[:, order[-1]],
        ))
        reordered = p[np.ix_(order, order)]
        implied = pi[order]
        for j, original_idx in enumerate(order):
            summaries.append({"year": cutoff.year, "crop": crop, "regime": j, "fit_covariate_n": int(past.sum()),
                              "maximum_fit_observed": str(group.loc[past, DATE].max().date()),
                              "mean_log_return": mean + sd * centers[original_idx],
                              "sd_log_return": sd * np.sqrt(variance[original_idx]),
                              "transition_same": reordered[j, j], "stationary_weight": implied[j],
                              "mean_filtered_probability_test": forward[~past, original_idx].mean(),
                              "mean_absolute_filtered_minus_independent_test":
                                  np.abs(forward[~past, original_idx] - independent[~past, original_idx]).mean()})
    return pd.concat(stacked, ignore_index=True), summaries


def evaluate(train, held, raw, fields, year):
    cutoff = pd.Timestamp(f"{year}-01-01")
    probabilities, audit = states(raw, cutoff, held[DATE].max())
    x, z = train[fields].to_numpy(), held[fields].to_numpy()
    y = train.spike_label.to_numpy()
    a, b = (f[FEATURES_KEY].merge(probabilities, on=FEATURES_KEY, how="left", validate="one_to_one")
            for f in (train, held))
    assert not a.isna().any().any() and not b.isna().any().any()
    scores, runtime = {}, []
    for estimator, mode in product(MODELS, MODES):
        if mode == "none":
            data, query = x, z
        else:
            data = np.column_stack([x, a[mode]])
            query = np.column_stack([z, b[mode]])
        name = f"{estimator}|{mode}"
        scores[name], seconds = prediction(estimator, data, query, y)
        runtime.append({"candidate": name, "year": year, "seconds": seconds})
    return scores, audit, runtime


def main():
    OUT.mkdir(exist_ok=True)
    start = perf_counter()
    panel, fields, raw, digest, _ = history_inputs()
    saved, historic, statements, runtime = [], [], [], []
    for year in (2023, 2024, 2025):
        train, held = history(panel, year)
        forecasts, estimates, times = evaluate(train, held, raw, fields, year)
        statements.extend(estimates)
        runtime.extend(times)
        if year == 2025:
            forecasts[BENCHMARK] = incumbent_scores(held, "validation")
        baseline = held.item.map(train.groupby("item").spike_label.mean()).to_numpy()
        for candidate, score in forecasts.items():
            ap, macro = label_scores(held, score)
            brier = probability_metrics(held, score, baseline)[0]["brier"]
            historic.append(dict(candidate=candidate, year=year, n=len(held), ap=ap, macro_ap=macro, brier=brier))
            saved.append(held[COLUMNS].assign(candidate=candidate, year=year, score=score))
        print("true Gaussian Markov switching", year, "complete", flush=True)
    tabular = pd.DataFrame(historic)
    index = tabular.loc[tabular.year.eq(2025) & tabular.candidate.ne(BENCHMARK)].set_index("candidate")
    best = index.macro_ap.idxmax()
    best_brier = index.brier.idxmin()
    cuts = {name: validation_thresholds(held, val) for name, val in forecasts.items()}
    quotas = {crop: len(group) // 10 for crop, group in held.groupby("item")}
    lock = {
        "purpose": "Likelihood-fit native statsmodels Gaussian MarkovRegression, two components by preperiod state test.",
        "fit_labels": "Use standardized observed one-trading-observation log price returns only from before each year's start; future spike labels excluded from latent fitting.",
        "fit_model": "Switching mean and variance; BFGS with EM startup, Powell retry on convergence failure. Replayed filtered, never smoothed, state probability on full forward sequence; tested exact prefix equivalence.",
        "controls": "Same-return independent GMM; independent posterior from *same fitted HMM emissions and stationary prior*, no temporal filtering; no-state same classifier. Downstream observed inputs identical.",
        "selection": "Two states prechosen. 2025 highest macro AP and minimum Brier selected independently; unchanged full 2025 negative cutoffs apply to 2026.",
        "chosen": best, "chosen_brier": best_brier, "cuts": cuts, "quotas": quotas,
        "script_sha256": hash_file(Path(__file__)), "frozen_panel_sha256": digest,
    }
    (OUT / "protocol_2025_lock.json").write_text(json.dumps(lock, indent=2, ensure_ascii=False), encoding="utf-8")
    tabular.to_csv(OUT / "historical_metrics.csv", index=False, encoding="utf-8-sig")
    pd.concat(saved, ignore_index=True).to_csv(OUT / "pre2026_predictions.csv", index=False, encoding="utf-8-sig")
    print("true Markov locked", best, best_brier, flush=True)

    train, held = history(panel, 2026)
    assert (len(held), held.spike_label.sum()) == (1099, 126)
    forecasts, estimates, times = evaluate(train, held, raw, fields, 2026)
    statements.extend(estimates)
    runtime.extend(times)
    forecasts[BENCHMARK] = incumbent_scores(held, "test")
    baseline = held.item.map(train.groupby("item").spike_label.mean()).to_numpy()
    rows, diagnostics, saved_test, changes = [], [], [], []
    weights, blocks = resample_weights(held, DRAWS)
    cache = {}
    for name, score in forecasts.items():
        alarms = threshold_alert(held, score, cuts[name])
        top = fixed_count(held, score, quotas)
        tests = [("cut", alarms), ("top116", top)]
        for policy, selection in tests:
            rows.extend(summarize(held, score, selection, candidate=name, policy=policy))
            before = threshold_alert(held, forecasts[BENCHMARK], cuts[BENCHMARK]) if policy == "cut" else fixed_count(
                held, forecasts[BENCHMARK], quotas)
            changes.append({"candidate": name, "policy": policy, **difference(held, selection, before)})
        diagnostics.extend(probability_metrics(held, score, baseline, candidate=name))
        cache[name] = weighted_metrics(held, score, alarms, quotas, weights)
        saved_test.append(held[COLUMNS].assign(candidate=name, score=score, alert=alarms, top116=top))
    contrasts = [(f"{prefix}|filtered_hmm", f"{prefix}|{control}") for prefix, control in product(
        MODELS, ("none", "gmm", "independent_hmm_emissions"))]
    contrasts.extend((candidate, BENCHMARK) for candidate in dict.fromkeys((best, best_brier)))
    intervals = []
    y = held.spike_label.to_numpy()
    for a, b in contrasts:
        differences = {metric: cache[a][metric] - cache[b][metric] for metric in cache[a]}
        brier_delta = (forecasts[a] - y) ** 2 - (forecasts[b] - y) ** 2
        differences["brier"] = (weights @ brier_delta) / weights.sum(axis=1)
        for metric, vals in differences.items():
            lo, hi = np.nanquantile(vals, [.025, .975])
            intervals.append({"candidate": a, "reference": b, "metric": metric, "lo95": lo, "hi95": hi,
                              "block_days": BLOCK_DAYS, "blocks": blocks, "draws": DRAWS})
    result = pd.DataFrame(rows)
    for name, data in (("test_metrics", result), ("test_calibration", diagnostics),
                       ("episode_changes", changes), ("test_bootstrap", intervals),
                       ("regime_audit", statements), ("runtime", runtime)):
        pd.DataFrame(data).to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8-sig")
    pd.concat(saved_test, ignore_index=True).to_csv(OUT / "test_predictions.csv", index=False, encoding="utf-8-sig")
    print(result.loc[result.item.eq("전체"), ["candidate", "policy", "ap", "macro_ap", "f1", "tp",
                                              "fp", "detected"]].to_string(index=False))
    print("elapsed", round(perf_counter() - start, 2), flush=True)


if __name__ == "__main__":
    main()
