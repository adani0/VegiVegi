"""A shape-constrained additive logistic classifier for exact-7 price spikes."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
import json
import os
from pathlib import Path
from time import perf_counter

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "2")

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

from build_exact7_price_diff_panel import PANEL, load_diff_panel
from evaluate_exact7_matched_alert_budget import BLOCK_DAYS, DRAWS, resample_weights
from fv2_next_boosting_families import history
from fv2_next_crop_budget import difference
from fv2_next_regime_gated import BENCHMARK, COLUMNS, DATE, GAP, ROOT, WEATHER, build, incumbent_scores
from fv2_next_regime_gated_high_target import probability_metrics, reliability
from fv2_next_score_ensemble import (
    fixed_count, hash_file, label_scores, summarize, threshold_alert, validation_thresholds, weighted_metrics,
)

OUT = ROOT / "model_results/fv2_next_additive_gam"
VOLUME = "거래물량_kg"
PRICE_FEATURES = (
    "log_price", "log_change_1", "log_change_3", "log_change_7", "log_change_14",
    "log_change_27", "distance_mean_28", "volatility_7", "volatility_28", GAP,
)
VOLUME_FEATURES = ("relative_log_volume28", "relative_log_volume7")
WEATHER_FEATURES = (WEATHER[0], "log_reported_rain")
PENALTIES = (.003, .018)
KNOTS = (.05, .20, .50, .80, .95)
YEARS = (2023, 2024, 2025)


@dataclass(frozen=True)
class Spec:
    calendar: bool = True
    price: bool = True
    volume: bool = False
    weather: bool = False
    interact: bool = False
    monotone: bool = False


SPECS = {
    "calendar": Spec(price=False),
    "price_no_calendar": Spec(calendar=False),
    "price": Spec(),
    "price_mono": Spec(monotone=True),
    "price_volume": Spec(volume=True),
    "price_weather": Spec(weather=True),
    "price_both": Spec(volume=True, weather=True),
    "price_both_mono": Spec(volume=True, weather=True, monotone=True),
    "price_both_interactions": Spec(volume=True, weather=True, interact=True),
    "price_both_mono_interactions": Spec(volume=True, weather=True, interact=True, monotone=True),
}


def data():
    panel, _, manifest = build()
    observed, _ = load_diff_panel()
    base = observed.sort_values(["item", DATE], ignore_index=True).copy()
    values = np.log1p(base[VOLUME])
    for span in (7, 28):
        preceding = values.groupby(base.item, sort=False).transform(
            lambda x: x.shift(1).rolling(span, min_periods=span).median())
        base[f"relative_log_volume{span}"] = values - preceding
    frame = panel.merge(base[["item", DATE, *VOLUME_FEATURES]], on=["item", DATE], validate="one_to_one")
    frame["log_reported_rain"] = np.log1p(frame[WEATHER[1]])
    assert np.isfinite(frame[[*PRICE_FEATURES, *VOLUME_FEATURES, *WEATHER_FEATURES]].to_numpy()).all()
    return frame, manifest


def ramps(values, knots):
    if len(knots) < 2:
        return np.zeros((len(values), 1))
    lo = knots[:-1]
    width = knots[1:] - lo
    return ((values[:, None] - lo) / width).clip(0, 1)


def calendar(frame):
    year = 2 * np.pi * (frame[DATE].dt.dayofyear.to_numpy() - 1) / 365.2425
    day = 2 * np.pi * frame[DATE].dt.dayofweek.to_numpy() / 7
    labels = ["annual_cos", "annual_sin", "semiannual_cos", "semiannual_sin", "weekly_cos", "weekly_sin"]
    return np.column_stack([np.cos(year), np.sin(year), np.cos(2 * year), np.sin(2 * year),
                            np.cos(day), np.sin(day)]), labels


def basis(frame, spec, numeric, knots, crops):
    names = ["intercept"]
    arrays = [np.ones((len(frame), 1))]
    interactions, g_terms = [], []

    def append(matrix, labels):
        arrays.append(matrix)
        names.extend(labels)

    crop_dummies = np.array([frame.item.eq(crop).to_numpy(float) for crop in crops[1:]]).T
    append(crop_dummies, [f"crop_{crop}" for crop in crops[1:]])
    if spec.calendar:
        mat, labels = calendar(frame)
        append(mat, labels)
    pieces = {}
    for feature in numeric:
        vals = ramps(frame[feature].to_numpy(), knots[feature])
        pieces[feature] = vals
        if feature == GAP:
            g_terms.extend(range(len(names), len(names) + vals.shape[1]))
        append(vals, [f"{feature}_ramp_{i}" for i in range(vals.shape[1])])
    if spec.interact:
        h = pieces[GAP]
        varying_gap = (h[:, :, None] * crop_dummies[:, None, :]).reshape(len(frame), -1)
        g_terms.extend(range(len(names), len(names) + varying_gap.shape[1]))
        interactions.extend(range(len(names), len(names) + varying_gap.shape[1]))
        append(varying_gap, [f"crop_{crop}_{GAP}_ramp_{i}"
                             for i, crop in product(range(h.shape[1]), crops[1:])])
        change = pieces["log_change_7"]
        vol = pieces["volatility_28"]
        tensor = (change[:, :, None] * vol[:, None, :]).reshape(len(frame), -1)
        interactions.extend(range(len(names), len(names) + tensor.shape[1]))
        append(tensor, [f"change_7_ramp_{i}_x_volatility_28_ramp_{j}"
                        for i, j in product(range(change.shape[1]), range(vol.shape[1]))])
    return np.column_stack(arrays), names, g_terms, interactions


def create_design(train, val, spec):
    numeric = list(PRICE_FEATURES) if spec.price else []
    numeric.extend(VOLUME_FEATURES if spec.volume else [])
    numeric.extend(WEATHER_FEATURES if spec.weather else [])
    knots = {feature: np.unique(np.quantile(train[feature].to_numpy(), KNOTS)) for feature in numeric}
    if GAP in knots:
        knots[GAP] = np.unique(np.r_[knots[GAP], 0])
    crops = sorted(train.item.unique())
    a, names, g, inter = basis(train, spec, numeric, knots, crops)
    b, valid_names, valid_g, valid_inter = basis(val, spec, numeric, knots, crops)
    assert valid_names == names and g == valid_g and inter == valid_inter
    center = a.mean(axis=0)
    scale = np.maximum(a.std(axis=0), 1.e-5)
    center[0], scale[0] = 0, 1  # Keep the intercept constant.
    x, z = (a - center) / scale, (b - center) / scale
    assert np.isfinite(x).all() and np.isfinite(z).all()
    return x, z, names, g, inter, (numeric, knots, crops, center, scale)


def fit(train, held, spec, stage, penalties, name):
    begin = perf_counter()
    x, z, names, gap_params, interaction, transforms = create_design(train, held, spec)
    y = train.spike_label.to_numpy(float)
    functions, coefficients, timing, curves = {}, [], [], []
    for lam in penalties:
        strength = np.full(x.shape[1], lam)
        strength[0] = 0.
        strength[interaction] *= 2
        bound = [(None, None)] * x.shape[1]
        if spec.monotone:
            for i in gap_params:
                bound[i] = (None, 0.)

        def objective(beta):
            eta = x @ beta
            loss = (np.logaddexp(0, eta) - y * eta).mean() + .5 * np.dot(strength * beta, beta)
            gradient = (x.T @ (expit(eta) - y)) / len(y) + strength * beta
            return loss, gradient

        at = perf_counter()
        result = minimize(objective, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B",
                          bounds=bound, options={"maxiter": 500, "ftol": 1.e-11, "gtol": 1.e-7})
        if not result.success:
            raise RuntimeError(f"{name} {stage} lambda={lam}: {result.message}")
        tag = f"{name}|{lam:g}"
        functions[tag] = expit(z @ result.x)
        timing.append({"stage": stage, "candidate": tag, "iterations": result.nit,
                       "optimization_seconds": perf_counter() - at, "matrix_seconds": at - begin,
                       "variables": len(names)})
        coefficients.extend({"stage": stage, "candidate": tag, "feature": term, "coefficient": value}
                            for term, value in zip(names, result.x, strict=True))
        if spec.price and stage == "2026":
            numeric, knots, crops, center, scale = transforms
            delta = np.arange(-.40, .401, .04)
            for crop, history_rows in train.groupby("item"):
                med = history_rows[numeric].median().to_dict()
                repr_row = pd.DataFrame({**{term: np.repeat(value, len(delta)) for term, value in med.items()},
                                         "item": crop, DATE: pd.Timestamp("2025-10-01")})
                repr_row[GAP] = delta
                design = basis(repr_row, spec, numeric, knots, crops)[0]
                fitted = expit(((design - center) / scale) @ result.x)
                if spec.monotone:
                    assert np.max(np.diff(fitted)) <= 1.e-12
                curves.extend({"candidate": tag, "item": crop, "gap": g, "score_others_fixed": score}
                              for g, score in zip(delta, fitted, strict=True))
    return functions, coefficients, timing, curves


def main():
    OUT.mkdir(exist_ok=True)
    panel, manifest = data()
    screen, historic, coefficients, runtime, curves = [], [], [], [], []
    chosen_depth = {}
    for year in YEARS:
        train, held = history(panel, year)
        reference = held.item.map(train.groupby("item").spike_label.mean()).to_numpy()
        if year == 2025:
            scores_table = pd.DataFrame(screen).groupby("candidate", sort=False).macro_ap.mean()
            chosen_depth = {name: max(PENALTIES, key=lambda penalty: scores_table[f"{name}|{penalty:g}"])
                            for name in SPECS}
        current = {}
        for name, spec in SPECS.items():
            penalties = [chosen_depth[name]] if year == 2025 else PENALTIES
            scores, logs, times, _ = fit(train, held, spec, str(year), penalties, name)
            current.update(scores)
            coefficients.extend(logs)
            runtime.extend(times)
        if year == 2025:
            current[BENCHMARK] = incumbent_scores(held, "validation")
        for name, score in current.items():
            ap, macro = label_scores(held, score)
            prob = probability_metrics(held, score, reference)[0]["brier"]
            screen.append(dict(candidate=name, year=year, fit_n=len(train), n=len(held),
                               spikes=int(held.spike_label.sum()), ap=ap, macro_ap=macro, brier=prob))
            historic.append(held[COLUMNS].assign(candidate=name, year=year, score=score))
        print("additive frozen fold", year, len(train), len(held), flush=True)
    later = pd.DataFrame(screen).loc[lambda f: f.year.eq(2025) & f.candidate.ne(BENCHMARK)].set_index("candidate")
    best = later.macro_ap.idxmax()
    best_brier = later.brier.idxmin()
    cuts = {name: validation_thresholds(held, score) for name, score in current.items()}
    quotas = {crop: len(rows) // 10 for crop, rows in held.groupby("item")}
    assert sum(quotas.values()) == 116
    lock = {
        "implementation": "Binary logistic additive model with fixed-degree piecewise linear smooths. All knots and standardized basis values fit within the training years.",
        "target": "Observed price >=1.20 price exactly seven calendar days forward, not a time-to-first-event outcome.",
        "constrained": "Nonpositive coefficients on all increasing ramps of high-gap g, including g × crop interactions. Numerical partial monotonicity audits vary g with other features fixed.",
        "interaction": "Crop-specific additions to the high-gap curve and a tensor between seven-observation log change and 28-observation volatility.",
        "calendar": "Annual and semiannual cyclic sine/cosine, plus weekday sine/cosine and crop identity.",
        "input": {"price": PRICE_FEATURES, "volume": VOLUME_FEATURES, "weather": WEATHER_FEATURES},
        "arms": {name: vars(spec) for name, spec in SPECS.items()},
        "selection": "Two L2 penalties per arm, chosen by 2023–24 mean crop-macro AP. 2025 selects highest crop-macro AP and separately lowest Brier; fixed negative-score 10% cutoff.",
        "knots": KNOTS, "fixed_alert_count": quotas, "penalties": chosen_depth, "best_ap": best, "best_brier": best_brier,
        "thresholds_2025": cuts, "data_sha256": manifest["sha256"], "script_sha256": hash_file(Path(__file__)),
        "original_panel": str(PANEL.relative_to(ROOT)),
    }
    (OUT / "protocol_2025_lock.json").write_text(json.dumps(lock, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame(screen).to_csv(OUT / "screen_2023_2025.csv", index=False, encoding="utf-8-sig")
    pd.concat(historic, ignore_index=True).to_csv(OUT / "pre2026_predictions.csv", index=False, encoding="utf-8-sig")
    print("additive 2025 lock", best, best_brier, flush=True)

    train, held = history(panel, 2026)
    assert (len(held), int(held.spike_label.sum())) == (1099, 126)
    assert held.loc[held.spike_label.eq(1), ["item", "run_id"]].drop_duplicates().shape[0] == 54
    forecasts = {}
    for name, spec in SPECS.items():
        scores, logs, times, checking = fit(train, held, spec, "2026", [chosen_depth[name]], name)
        forecasts.update(scores)
        coefficients.extend(logs)
        runtime.extend(times)
        curves.extend(checking)
    forecasts[BENCHMARK] = incumbent_scores(held, "test")
    reference = held.item.map(train.groupby("item").spike_label.mean()).to_numpy()
    flags = {name: threshold_alert(held, score, cuts[name]) for name, score in forecasts.items()}
    top = {name: fixed_count(held, score, quotas) for name, score in forecasts.items()}
    metrics, calibration, reliab, ep, predictions = [], [], [], [], []
    for name, score in forecasts.items():
        calibration.extend(probability_metrics(held, score, reference, candidate=name))
        reliab.extend(reliability(held, score, candidate=name))
        predictions.append(held[COLUMNS].assign(candidate=name, score=score, alert=flags[name], top116=top[name]))
        for label, decisions in (("cut", flags[name]), ("top116", top[name])):
            metrics.extend(summarize(held, score, decisions, candidate=name, policy=label))
            ep.append({"candidate": name, "policy": label, **difference(
                held, decisions, flags[BENCHMARK] if label == "cut" else top[BENCHMARK])})
    contrasts = [
        ("price", "calendar"), ("price", "price_no_calendar"), ("price_volume", "price"),
        ("price_weather", "price"), ("price_both", "price"), ("price_both_interactions", "price_both"),
        ("price_mono", "price"), ("price_both_mono", "price_both"),
        ("price_both_mono_interactions", "price_both_interactions"),
    ]
    actual = [(f"{a}|{chosen_depth[a]:g}", f"{b}|{chosen_depth[b]:g}") for a, b in contrasts]
    actual.extend((candidate, BENCHMARK) for candidate in dict.fromkeys((best, best_brier)))
    draws, blocks = resample_weights(held, DRAWS)
    evidence = {name: weighted_metrics(held, forecasts[name], flags[name], quotas, draws)
                for name in dict.fromkeys(c for pair in actual for c in pair)}
    comparison = []
    y = held.spike_label.to_numpy()
    for name, base in actual:
        delta = {metric: evidence[name][metric] - evidence[base][metric] for metric in evidence[name]}
        squared_difference = (forecasts[name] - y) ** 2 - (forecasts[base] - y) ** 2
        delta["brier"] = (draws @ squared_difference) / draws.sum(axis=1)
        for metric, values in delta.items():
            lo, hi = np.nanquantile(values, [.025, .975])
            comparison.append({"candidate": name, "reference": base, "metric": metric,
                               "lo95": lo, "hi95": hi, "draws": DRAWS, "blocks": blocks, "block_days": BLOCK_DAYS})
    outputs = pd.DataFrame(metrics)
    pd.concat(predictions, ignore_index=True).to_csv(OUT / "test_predictions.csv", index=False, encoding="utf-8-sig")
    for name, rows in (("test_metrics", outputs), ("test_calibration", calibration), ("test_reliability", reliab),
                       ("test_bootstrap", comparison), ("episodes", ep), ("runtime", runtime),
                       ("high_gap_shape_curves", curves), ("coefficients", coefficients)):
        pd.DataFrame(rows).to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8-sig")
    print(outputs.loc[outputs.item.eq("전체"), ["candidate", "policy", "ap", "macro_ap", "f1", "tp",
                                                "fp", "detected"]].to_string(index=False))
    print(pd.DataFrame(calibration).loc[lambda f: f.item.eq("전체"),
                       ["candidate", "brier", "fixed_bin_ECE"]].to_string(index=False))


if __name__ == "__main__":
    main()
