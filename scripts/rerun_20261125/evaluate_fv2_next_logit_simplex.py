"""Train convex weights on archived NeuralProphet penalty forecasts with year-safe cutoffs."""
from __future__ import annotations

import json
import os
from pathlib import Path
from time import perf_counter

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "2")

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit

from evaluate_exact7_matched_alert_budget import BLOCK_DAYS, DRAWS, resample_weights
from evaluate_fv2_next_distribution_rank import DATE, FOLDS, KEYS, ROOT, summarize as row_metrics
from evaluate_fv2_next_logit_path_mixture import SOURCE, shared
from fv2_next_crop_budget import difference
from fv2_next_score_ensemble import fixed_count, hash_file, threshold_alert, validation_thresholds, weighted_metrics

OUT = ROOT / "model_results/fv2_next_np_logit_simplex"
PAST = ROOT / "model_results/fv2_next_np_logit_policy/historical_predictions_2021_2024.csv.gz"
LABELS = [*KEYS, "spike_label", "run_id"]
DOSES = (0, 1, 3, 5, 10, 20, 40)
FLAVORS = ("seed_first", "seed_second", "mean_two")
PENALTIES = {"0005": .0005, "0030": .003}
EQUAL = np.full(len(DOSES), 1 / len(DOSES))
CROP_SHRINK = 3.
BASELINES = ("incumbent", "inverse_prob_mean7", "inverse_odds_mean7", "raw_high3")
RECIPES = (*BASELINES, *(f"{scope}_{penalty}" for scope in ("global", "crop") for penalty in PENALTIES))


def read(path):
    return pd.read_csv(path, parse_dates=KEYS[1:], float_precision="round_trip")


def annual():
    reference = shared.old_score(shared.BASE, "neuralprophet", "validation", "both")[LABELS]
    paths = SOURCE / "score_folds/2025-01-01"
    for dose in DOSES:
        predictions = pd.concat([read(file) for file in sorted(paths.glob(f"*_{dose:03d}.csv"))], ignore_index=True)
        assert len(predictions) == 1191
        reference = reference.merge(predictions, on=KEYS, how="left", validate="one_to_one")
    return reference.sort_values(KEYS, ignore_index=True)


def scales(frame, flavor):
    cols = [f"penalty_{dose:03d}_{flavor}" for dose in DOSES]
    raw = frame[cols].to_numpy()
    assert np.isfinite(raw).all() and ((0 <= raw) & (raw <= 1)).all()
    lam = np.asarray(DOSES) / 1000
    inverse = (raw + 2 * lam * logit(raw.clip(.0001, .9999))).clip(.0001, .9999)
    return raw, inverse


def fit_weights(matrix, outcomes, penalty, anchor):
    n = len(outcomes)
    cross = matrix.T @ matrix / n
    observed = matrix.T @ outcomes / n

    def objective(weights):
        err = matrix @ weights - outcomes
        delta = weights - anchor
        val = np.mean(err ** 2) + penalty * (delta @ delta)
        grad = 2. * (cross @ weights - observed + penalty * delta)
        return val, grad

    fit = minimize(objective, np.array(anchor), jac=True, method="SLSQP",
                   bounds=[(0., 1.)] * len(anchor),
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1.,
                                 "jac": lambda w: np.ones_like(w)}],
                   options={"maxiter": 260, "ftol": 1.e-12})
    assert fit.success and np.isfinite(fit.x).all(), fit.message
    np.testing.assert_allclose(fit.x.sum(), 1., atol=1.e-11)
    assert (fit.x >= 0.).all()
    return fit.x


def fitted(frame, flavor, recipe):
    if recipe in BASELINES:
        return {}
    scope, setting = recipe.split("_")
    rate = PENALTIES[setting]
    inverse = scales(frame, flavor)[1]
    y = frame.spike_label.to_numpy()
    common = fit_weights(inverse, y, rate, EQUAL)
    weights = {"global": common}
    if scope == "crop":
        for item, ind in frame.groupby("item").indices.items():
            weights[item] = fit_weights(inverse[ind], y[ind], rate * CROP_SHRINK, common)
    return weights


def scored(frame, flavor, recipe, weights):
    raw, inverse = scales(frame, flavor)
    if recipe == "incumbent":
        return raw[:, 0]
    if recipe == "inverse_prob_mean7":
        return inverse.mean(axis=1)
    if recipe == "inverse_odds_mean7":
        return expit(logit(inverse).mean(axis=1))
    if recipe == "raw_high3":
        return raw[:, -3:].mean(axis=1)
    prediction = inverse @ weights["global"]
    for item, ii in frame.groupby("item").indices.items():
        if item in weights:
            prediction[ii] = inverse[ii] @ weights[item]
    return prediction


def weight_records(weights, **metadata):
    return [{**metadata, "location": crop, "penalty_milli": dose, "weight": weight}
            for crop, ww in weights.items() for dose, weight in zip(DOSES, ww, strict=True)]


def identity(first, second):
    pd.testing.assert_frame_equal(first[LABELS].sort_values(KEYS, ignore_index=True),
                                  second[LABELS].sort_values(KEYS, ignore_index=True), check_dtype=False)


def summarize(frame, forecasts, alerts, **metadata):
    work = frame.assign(score=forecasts, issue_alert=alerts)
    rows = []
    for item, subset in [('전체', work), *work.groupby('item')]:
        y = subset.spike_label.to_numpy()
        metrics = row_metrics(subset, subset.issue_alert.to_numpy())
        rows.append({**metadata, 'item': item, **metrics,
                     'brier': float(np.mean((subset.score.to_numpy() - y) ** 2))})
    rows[0]['macro_ap'] = float(np.nanmean([row['ap'] for row in rows[1:]]))
    return rows

def validate(annual_scores, rolling_scores):
    scores, results, weights, details = [], [], [], []
    for start, stop in zip(FOLDS[1:-1], FOLDS[2:], strict=True):
        known = annual_scores.loc[annual_scores.resolved_at.lt(start)].reset_index(drop=True)
        held = rolling_scores.loc[rolling_scores[DATE].ge(start) & rolling_scores[DATE].lt(stop)].reset_index(drop=True)
        assert known.resolved_at.max() < held[DATE].min()
        identity(held, annual_scores.loc[annual_scores[DATE].ge(start) & annual_scores[DATE].lt(stop)])
        for flavor in FLAVORS:
            for recipe in RECIPES:
                meta = {"flavor": flavor, "recipe": recipe, "quarter": str(start.date())}
                fitted_weights = fitted(known, flavor, recipe)
                cut = validation_thresholds(known, scored(known, flavor, recipe, fitted_weights))
                forecast = scored(held, flavor, recipe, fitted_weights)
                alert = threshold_alert(held, forecast, cut)
                records = summarize(held, forecast, alert, **meta)
                metrics = records[0]
                y = held.spike_label.to_numpy()
                results.append({**metrics, "brier": float(np.mean((forecast - y) ** 2)),
                                "training_n": len(known), "known_positives": int(known.spike_label.sum())})
                details.extend({**meta, "item": item, "numeric_cut": value} for item, value in cut.items())
                scores.append(held[LABELS].assign(score=forecast, alert=alert, **meta))
                weights.extend(weight_records(fitted_weights, **meta))
    tally = pd.DataFrame(results).groupby(["flavor", "recipe"], as_index=False).agg(
        mean_ap=("ap", "mean"), mean_macro_ap=("macro_ap", "mean"), mean_f1=("f1", "mean"),
        mean_brier=("brier", "mean"), fp=("fp", "sum"), tp=("tp", "sum"))
    return tally, results, weights, details, pd.concat(scores, ignore_index=True)


def choose(table):
    selected = {}
    for flavor, block in table.groupby("flavor", sort=False):
        max_fp = int(block.loc[block.recipe.eq("incumbent"), "fp"].item())
        is_weighted = ~block.recipe.isin(BASELINES)
        feasible = block.fp.le(max_fp)
        ap_order = lambda frame: frame.sort_values(["mean_ap", "recipe"], ascending=[False, True])
        f1_order = lambda frame: frame.sort_values(["mean_f1", "fp", "recipe"], ascending=[False, True, True])
        weighted_feasible = block.loc[is_weighted & feasible]
        selected[flavor] = {
            "max_validation_fp": max_fp,
            "all_max_ap": ap_order(block).recipe.iloc[0],
            "all_max_f1": f1_order(block.loc[feasible]).recipe.iloc[0],
            "weighted_max_ap": ap_order(block.loc[is_weighted]).recipe.iloc[0],
            "weighted_max_f1": (f1_order(weighted_feasible).recipe.iloc[0] if not weighted_feasible.empty else None),
        }
    return selected


def fit_policy(known, held, flavor, recipe, quota):
    ww = fitted(known, flavor, recipe)
    prediction = scored(held, flavor, recipe, ww)
    cuts = validation_thresholds(known, scored(known, flavor, recipe, ww))
    decisions = threshold_alert(held, prediction, cuts), fixed_count(held, prediction, quota)
    return prediction, decisions, ww, cuts


def historical(selection):
    if not PAST.exists():
        return [], [], [], [], pd.DataFrame()
    archive = read(PAST)
    assert not archive.duplicated(KEYS).any()
    reports, episode, weight_table, threshold_table, predictions = [], [], [], [], []
    first = "seed_first"
    recipes = sorted(set(BASELINES).union(
        r for k, r in selection[first].items() if k != "max_validation_fp" and r is not None))
    for year in (2022, 2023, 2024):
        old = archive.loc[archive[DATE].dt.year.eq(year - 1) & archive.resolved_at.lt(pd.Timestamp(year, 1, 1))
                          ].sort_values(KEYS, ignore_index=True)
        held = archive.loc[archive[DATE].dt.year.eq(year)].sort_values(KEYS, ignore_index=True)
        assert old.resolved_at.max() < held[DATE].min()
        quota = {crop: len(block) // 10 for crop, block in old.groupby("item")}
        scores = {r: fit_policy(old, held, first, r, quota) for r in recipes}
        for name, (value, policies, learned, cuts) in scores.items():
            weight_table.extend(weight_records(learned, year=year, flavor=first, recipe=name))
            threshold_table.extend(dict(year=year, recipe=name, item=item, cutoff=cutoff)
                                   for item, cutoff in cuts.items())
            predictions.append(held[LABELS].assign(year=year, recipe=name, score=value,
                                                  alert=policies[0], equal_budget=policies[1]))
            for idx, policy in enumerate(("cut", "equal_budget")):
                reports.extend(summarize(held, value, policies[idx], year=year, recipe=name, policy=policy))
                episode.append({"year": year, "recipe": name, "policy": policy,
                                **difference(held, policies[idx], scores["incumbent"][1][idx])})
    return reports, episode, weight_table, threshold_table, pd.concat(predictions, ignore_index=True)


def save(path, rows):
    pd.DataFrame(rows).to_csv(OUT / path, index=False, encoding="utf-8-sig")


def main():
    OUT.mkdir(exist_ok=True)
    begin = perf_counter()
    annual_scores = annual()
    rolling_scores = read(SOURCE / "validation_rolling_scores.csv")
    assert (len(annual_scores), int(annual_scores.spike_label.sum()), len(rolling_scores)) == (1191, 133, 899)
    tally, by_quarter, validation_weights, cut_trace, validation_scores = validate(annual_scores, rolling_scores)
    selection = choose(tally)
    quota = {crop: len(block) // 10 for crop, block in annual_scores.groupby("item")}
    assert set(quota.values()) == {29}
    final_weights, locked = [], {}
    for flavor in FLAVORS:
        for recipe in RECIPES:
            learned = fitted(annual_scores, flavor, recipe)
            cuts = validation_thresholds(annual_scores, scored(annual_scores, flavor, recipe, learned))
            locked[(flavor, recipe)] = (learned, cuts)
            final_weights.extend(weight_records(learned, flavor=flavor, recipe=recipe))
    manifest = {
        "source": str(SOURCE), "archived_comparator": str(PAST),
        "code_sha256": hash_file(Path(__file__)),
        "scoring_inputs": "Seven logits under the same NeuralProphet features, rows and individual seed; mean_two is the stored raw two-seed mean path.",
        "fit": "Simplex Brier plus squared distance to uniform for global weights. For crop weights use Brier on that crop and a 3x penalty toward that earlier-fitted global vector. Inputs are inverse-score probabilities.",
        "penalties": PENALTIES, "crop_penalty_multiplier": CROP_SHRINK,
        "validation": "Q2-Q4. Fit weights and negative 10% cutoff on earlier resolved rows of the annual frozen 2025 forecasts. Apply to archived rolling model forecasts of the next quarter. Each validation sample is out of the calibration fitting time window.",
        "select": "Max mean quarterly pooled AP and max mean quarterly pooled F1 subject to no more summed validation FP than same flavor lambda 0. Same variant choice for all historical replays.",
        "test": "Refit weights and cutoffs from complete 2025 before reading 2026 score artifact, then freeze all policies. Equal-budget diagnostic is separately top 29 per crop.",
        "history": "2022-24 historical experiment retains 2025-locked recipe choices, fits only weights and cuts from the immediate preceding archive year. Retrospective check because recipe choice used 2025, and complete seven-dose streams only exist for original seed.",
        "choice": selection, "quotas": quota, "cutoffs": {"|".join(k): c for k, (_, c) in locked.items()},
        "source_hash_2025_rolling": hash_file(SOURCE / "validation_rolling_scores.csv"),
    }
    (OUT / "protocol_before_test.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    save("validation_2025_metrics.csv", tally)
    save("validation_2025_quarter_metrics.csv", by_quarter)
    save("validation_2025_weights.csv", validation_weights)
    save("validation_2025_cutoffs.csv", cut_trace)
    save("validation_2025_predictions.csv", validation_scores)
    save("frozen_2025_weights.csv", final_weights)
    print("2025 choices", json.dumps(selection), flush=True)
    test = read(SOURCE / "test_scores.csv").sort_values(KEYS, ignore_index=True)
    reference = shared.old_score(shared.BASE, "neuralprophet", "test", "both")
    identity(test, reference)
    assert (len(test), int(test.spike_label.sum())) == (1099, 126)
    test_metrics, test_scores, episode, samples, intervals = [], [], [], {}, []
    weights, number = resample_weights(test, DRAWS)
    for flavor in FLAVORS:
        result = {}
        for recipe in RECIPES:
            learned, cut = locked[(flavor, recipe)]
            score = scored(test, flavor, recipe, learned)
            alerts = threshold_alert(test, score, cut)
            equal = fixed_count(test, score, quota)
            result[recipe] = score, alerts, equal
            samples[(flavor, recipe)] = weighted_metrics(test, score, alerts, quota, weights)
        for recipe, (score, alerts, equal) in result.items():
            for j, (name, decision) in enumerate((("cut", alerts), ("top116", equal)), 1):
                test_metrics.extend(summarize(test, score, decision, flavor=flavor, recipe=recipe, policy=name))
                for comparator in BASELINES:
                    episode.append({"flavor": flavor, "recipe": recipe, "comparator": comparator, "policy": name,
                                    **difference(test, decision, result[comparator][j])})
            test_scores.append(test[LABELS].assign(flavor=flavor, recipe=recipe, score=score, alert=alerts, top116=equal))
        for winner in sorted(set(r for k, r in selection[flavor].items() if k != "max_validation_fp" and r is not None)):
            for other in BASELINES:
                if winner == other:
                    continue
                for metric, values in samples[(flavor, winner)].items():
                    lo, hi = np.nanquantile(values - samples[(flavor, other)][metric], [.025, .975])
                    intervals.append(dict(flavor=flavor, recipe=winner, comparator=other, metric=metric,
                                          lo95=lo, hi95=hi, draws=DRAWS, blocks=number, block_days=BLOCK_DAYS))
    history_rows, history_episodes, history_weights, history_cutoffs, history_raw = historical(selection)
    for filename, values in (("test_metrics.csv", test_metrics), ("test_predictions.csv", pd.concat(test_scores)),
                             ("test_episode_change.csv", episode), ("test_paired_intervals.csv", intervals),
                             ("historical_metrics.csv", history_rows), ("historical_episodes.csv", history_episodes),
                             ("historical_weights.csv", history_weights), ("historical_cutoffs.csv", history_cutoffs),
                             ("historical_predictions.csv", history_raw)):
        save(filename, values)
    print(pd.DataFrame(test_metrics).loc[lambda data: data.item.eq("전체"),
        ["flavor", "recipe", "policy", "ap", "f1", "tp", "fp", "detected"]].to_string(index=False))
    print(f"Elapsed {perf_counter() - begin:.2f}s", flush=True)


if __name__ == "__main__":
    main()



