"""Compare return-distribution coordinates for one identical exact-7 spike label."""
from __future__ import annotations

import json
import os
from itertools import product
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "2")

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.metrics import brier_score_loss, log_loss

from evaluate_exact7_matched_alert_budget import BLOCK_DAYS, DRAWS, resample_weights
from fv2_next_crop_budget import difference
from fv2_next_regime_gated import (
    ARCHIVE, BENCHMARK, COLUMNS, CUT, DATE, FIXED_SPINE, GAP, NP_SCORE, OUT, PANEL, REGIME,
    YEARS, attach, build, historical_held, incumbent_scores, read_spine,
)
from fv2_next_score_ensemble import (
    fixed_count, hash_file, label_scores, summarize, threshold_alert, validation_thresholds, weighted_metrics,
)

TARGETS = ("from_current", "from_recent_high")
MODES = ("pooled", "gated")
LEAVES = (20, 42)
CANDIDATES = tuple(product(TARGETS, MODES, LEAVES))
RELIABILITY_BINS = np.array([0., .025, .05, .10, .15, .25, .40, .60, 1.])
FOLDER = OUT / "high_target"


def label_arrays(frame, target):
    if target == "from_current":
        return frame.log_return.to_numpy(), np.full(len(frame), CUT)
    return frame.log_return.to_numpy() + frame[GAP].to_numpy() - CUT, frame[GAP].to_numpy()


def tail_count(values, cutoffs):
    ordered = np.sort(values)
    # Recover exact equality at the 20% cutoff (logarithmic subtraction rounds near zero).
    return len(ordered) - np.searchsorted(ordered, cutoffs - 1.e-12, side="left")


def distribution_scores(train, query, fields, coordinate, leaf):
    y, expected_cut = label_arrays(train, coordinate)
    label = train.spike_label.to_numpy()
    mismatch = (y >= expected_cut) != label
    assert np.all(np.abs(y[mismatch] - expected_cut[mismatch]) <= 1.e-12)
    checked = np.abs(y - expected_cut) > 1.e-12
    np.testing.assert_array_equal(y[checked] >= expected_cut[checked], label[checked])
    thresholds = np.full(len(query), CUT) if coordinate == "from_current" else query[GAP].to_numpy()
    x, test_x = train[fields].to_numpy(), query[fields].to_numpy()
    fit = ExtraTreesRegressor(n_estimators=56, min_samples_leaf=leaf, max_features=.75,
                              n_jobs=2, random_state=3017)
    fit.fit(x, y)
    prior = tail_count(y, thresholds) / len(y)
    probability = np.zeros(len(query))
    for tree in fit.estimators_:
        known_leaf, target_leaf = tree.apply(x), tree.apply(test_x)
        order = np.argsort(known_leaf, kind="stable")
        unique, start = np.unique(known_leaf[order], return_index=True)
        slices = dict(zip(unique, zip(start, np.r_[start[1:], len(order)], strict=True), strict=True))
        for destination in np.unique(target_leaf):
            rows = target_leaf == destination
            a, b = slices[destination]
            hits = tail_count(y[order[a:b]], thresholds[rows])
            probability[rows] += (hits + 8. * prior[rows]) / (b - a + 8.)
    return probability / len(fit.estimators_)


def score(cand, train, query, fields):
    coordinate, mode, leaf = cand
    if mode == "pooled":
        scores = distribution_scores(train, query, fields, coordinate, leaf)
    else:
        scores = np.empty(len(query))
        for regime in (0, 1):
            idx = query[REGIME].eq(regime).to_numpy()
            scores[idx] = distribution_scores(train.loc[train[REGIME].eq(regime)], query.loc[idx],
                                               fields, coordinate, leaf)
    assert np.isfinite(scores).all() and ((scores >= 0) & (scores <= 1)).all()
    return scores


def name(cand):
    return "|".join(map(str, cand))


def probability_metrics(frame, values, reference, **identity):
    y = frame.spike_label.to_numpy()
    cells = [("전체", np.arange(len(frame))), *frame.groupby("item").indices.items()]
    result = []
    for crop, rows in cells:
        sub_y, probs = y[rows], values[rows]
        ref = brier_score_loss(sub_y, reference[rows])
        observed_brier = brier_score_loss(sub_y, probs)
        groups = np.clip(np.searchsorted(RELIABILITY_BINS, probs, side="right") - 1,
                         0, len(RELIABILITY_BINS) - 2)
        ece = 0.
        for group in np.unique(groups):
            selected = groups == group
            ece += selected.mean() * abs(probs[selected].mean() - sub_y[selected].mean())
        result.append({**identity, "item": crop, "brier": observed_brier, "brier_reference": ref,
                       "brier_skill": 1. - observed_brier / ref, "mean_pred": probs.mean(),
                       "prevalence": sub_y.mean(), "fixed_bin_ECE": ece,
                       "log_loss": log_loss(sub_y, probs.clip(1.e-10, 1 - 1.e-10), labels=[0, 1])})
    return result


def reliability(frame, values, **identity):
    data = frame.assign(score=values)
    result = []
    for crop, rows in [("전체", data), *data.groupby("item")]:
        bins = np.clip(np.searchsorted(RELIABILITY_BINS, rows.score, side="right") - 1,
                       0, len(RELIABILITY_BINS) - 2)
        for bin_id, cell in rows.groupby(bins):
            result.append({**identity, "item": crop, "edge_low": RELIABILITY_BINS[bin_id],
                           "edge_high": RELIABILITY_BINS[bin_id + 1], "n": len(cell),
                           "mean_pred": cell.score.mean(), "observed": cell.spike_label.mean()})
    return result


def main():
    FOLDER.mkdir(parents=True, exist_ok=True)
    panel, fields, manifest = build()
    fields.extend([GAP, REGIME])
    historical = historical_held(panel)
    thresholds, fold_results, calibration, history = {}, [], [], []
    years = {}
    for year in YEARS:
        cutoff = pd.Timestamp(f"{year}-01-01")
        known = panel.loc[panel.resolved_at.lt(cutoff)]
        held = historical.loc[historical[DATE].dt.year.eq(year)].reset_index(drop=True)
        assert known.resolved_at.max() < held[DATE].min()
        prevalence = held.item.map(known.groupby("item").spike_label.mean()).to_numpy()
        years[year] = {name(candidate): score(candidate, known, held, fields) for candidate in CANDIDATES}
        if year == 2025:
            years[year][BENCHMARK] = incumbent_scores(held, "validation")
        for method, values in years[year].items():
            ap, macro = label_scores(held, values)
            fold_results.append(dict(candidate=method, year=year, n=len(held), train_n=len(known), ap=ap, macro_ap=macro))
            calibration.extend(probability_metrics(held, values, prevalence, candidate=method, year=year))
            history.append(held[COLUMNS + [GAP, REGIME]].assign(candidate=method, year=year, score=values))
            if year == 2025:
                thresholds[method] = validation_thresholds(held, values)
        print("relative target rolled", year, len(held), flush=True)
    ranking = pd.DataFrame(fold_results)
    source = ranking.loc[ranking.candidate.ne(BENCHMARK)].groupby("candidate", sort=False).macro_ap.mean()
    candidate = source.idxmax()
    calib = pd.DataFrame(calibration)
    validated_brier = calib.loc[calib.candidate.ne(BENCHMARK) & calib.item.eq("전체")].groupby(
        "candidate", sort=False).brier.mean()
    brier_selected = validated_brier.idxmin()
    selected_by_coordinate = {coord: source.loc[source.index.str.startswith(coord)].idxmax() for coord in TARGETS}
    quotas = {crop: len(rows) // 10 for crop, rows in historical.loc[historical[DATE].dt.year.eq(2025)].groupby("item")}
    assert sum(quotas.values()) == 116
    locked = {
        "label": "P_(t+7) >= 1.20 P_t, identical in both formulations. Prior high H excludes t.",
        "from_current": "leaf outcome log(P_(t+7)/P_t); cutoff log(1.20)",
        "from_recent_high": "leaf outcome log(P_(t+7)/H_t); observation-specific cutoff g_t=log(1.20)+log(P_t/H_t)",
        "threshold_types": "These outcome-space cutoffs define one identical event. The separate operational score cutoff is learned on 2025 negative scores per crop at 10% FPR.",
        "score": "Fraction of terminal-leaf training outcomes above the query outcome cutoff, with 8 pseudo-observations from training outcome distribution. 56 identical tree settings per treated/untreated comparison.",
        "date_logic": "Train from 2016 on outcomes resolved before each year's start. Use only 2022–25 yearly cohort scores to rank candidates.",
        "selection": "Highest average across years of crop-macro AP; separately report minimum average Brier among new candidates and matched formulations.",
        "calibration_reference": "Historical prevalence of each crop estimated from the fold's training outcomes; reliability bins fixed in advance.",
        "historical_folds": list(YEARS), "data_sha256": manifest["sha256"], "script_sha256": hash_file(Path(__file__)),
        "historical_spine_sha256": hash_file(ARCHIVE), "validation_spine_sha256": hash_file(FIXED_SPINE / "validation_raw.csv"),
        "ap_selected": candidate, "brier_selected": brier_selected, "best_by_coordinate": selected_by_coordinate,
        "year_mean_macro_ap": source.to_dict(), "year_mean_brier": validated_brier.to_dict(),
        "thresholds_2025": thresholds, "quotas": quotas, "reliability_bins": RELIABILITY_BINS.tolist(),
    }
    (FOLDER / "protocol_2025_lock.json").write_text(json.dumps(locked, indent=2, ensure_ascii=False), encoding="utf-8")
    ranking.to_csv(FOLDER / "annual_ap.csv", index=False, encoding="utf-8-sig")
    calib.to_csv(FOLDER / "annual_calibration.csv", index=False, encoding="utf-8-sig")
    pd.concat(history, ignore_index=True).to_csv(FOLDER / "pre2026_predictions.csv", index=False, encoding="utf-8-sig")
    print("relative target locked", candidate, "Brier", brier_selected, "coordinates", selected_by_coordinate, flush=True)

    test = attach(panel, read_spine(FIXED_SPINE / "test_raw.csv"))
    train = panel.loc[panel.resolved_at.lt("2026-01-01")]
    assert train.resolved_at.max() < test[DATE].min()
    assert (len(test), test.spike_label.sum()) == (1099, 126)
    reference = test.item.map(train.groupby("item").spike_label.mean()).to_numpy()
    estimates = {name(method): score(method, train, test, fields) for method in CANDIDATES}
    estimates[BENCHMARK] = incumbent_scores(test, "test")
    metrics, cal, curve, saved, changes = [], [], [], [], []
    alarms = {method: threshold_alert(test, prediction, thresholds[method]) for method, prediction in estimates.items()}
    quota_flags = {method: fixed_count(test, prediction, quotas) for method, prediction in estimates.items()}
    draws, block_n = resample_weights(test, DRAWS)
    boot = {method: weighted_metrics(test, values, alarms[method], quotas, draws) for method, values in estimates.items()}
    for method, prediction in estimates.items():
        saved.append(test[COLUMNS + [GAP, REGIME]].assign(candidate=method, score=prediction,
                                                       alert=alarms[method], top116=quota_flags[method]))
        for policy, alerts in (("operational_2025_cut", alarms[method]), ("top116", quota_flags[method])):
            metrics.extend(summarize(test, prediction, alerts, candidate=method, policy=policy))
            np_alert = alarms[BENCHMARK] if policy == "operational_2025_cut" else quota_flags[BENCHMARK]
            changes.append({"candidate": method, "policy": policy, **difference(test, alerts, np_alert)})
        cal.extend(probability_metrics(test, prediction, reference, candidate=method, year=2026))
        curve.extend(reliability(test, prediction, candidate=method, year=2026))
    y = test.spike_label.to_numpy()
    contrasts = [(name(("from_recent_high", mode, leaf)), name(("from_current", mode, leaf)))
                 for mode, leaf in product(MODES, LEAVES)]
    contrasts += [(candidate, BENCHMARK)]
    checks = []
    for first, second in contrasts:
        gaps = {metric: boot[first][metric] - boot[second][metric] for metric in boot[first]}
        errors = (estimates[first] - y) ** 2 - (estimates[second] - y) ** 2
        gaps["brier_delta"] = (draws @ errors) / draws.sum(axis=1)
        for metric, difference_draw in gaps.items():
            lower, upper = np.nanquantile(difference_draw, [.025, .975])
            checks.append({"candidate": first, "reference": second, "metric": metric, "lo95": lower, "hi95": upper,
                           "blocks": block_n, "block_days": BLOCK_DAYS, "draws": DRAWS})
    table = pd.DataFrame(metrics)
    table.to_csv(FOLDER / "test_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(cal).to_csv(FOLDER / "test_calibration.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(curve).to_csv(FOLDER / "test_reliability.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(checks).to_csv(FOLDER / "test_bootstrap.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(changes).to_csv(FOLDER / "episode_changes_vs_np.csv", index=False, encoding="utf-8-sig")
    pd.concat(saved, ignore_index=True).to_csv(FOLDER / "test_predictions.csv", index=False, encoding="utf-8-sig")
    print(table.loc[table.item.eq("전체"), ["candidate", "policy", "ap", "macro_ap", "f1", "alerts",
                                            "tp", "fp", "detected"]].to_string(index=False), flush=True)
    print(pd.DataFrame(cal).loc[lambda frame: frame.item.eq("전체"),
                               ["candidate", "brier", "brier_skill", "fixed_bin_ECE"]].to_string(index=False))


if __name__ == "__main__":
    main()

