"""Separate the continuous split target from the terminal leaf's tail statistic."""
from __future__ import annotations

from itertools import product
import json
import os
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "2")

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor

from evaluate_exact7_matched_alert_budget import BLOCK_DAYS, DRAWS, resample_weights
from fv2_next_regime_gated import (
    COLUMNS, CUT, DATE, FIXED_SPINE, GAP, KEYS, REGIME, YEARS, attach, build, historical_held, read_spine,
)
from fv2_next_regime_gated_high_target import (
    FOLDER as DIAGONAL, MODES, TARGETS, label_arrays, probability_metrics, tail_count,
)
from fv2_next_score_ensemble import (
    fixed_count, hash_file, label_scores, summarize, threshold_alert, validation_thresholds, weighted_metrics,
)

OUT = DIAGONAL.parent / "high_target_cross"
LEAF = 20


def estimate(train, query, fields, tree_coord):
    values = {target: label_arrays(train, target)[0] for target in TARGETS}
    cutoffs = {"from_current": np.full(len(query), CUT), "from_recent_high": query[GAP].to_numpy()}
    x, z = train[fields].to_numpy(), query[fields].to_numpy()
    forest = ExtraTreesRegressor(n_estimators=56, min_samples_leaf=LEAF, max_features=.75,
                                 random_state=3017, n_jobs=2).fit(x, values[tree_coord])
    score = {target: np.zeros(len(query)) for target in TARGETS}
    prior = {target: tail_count(values[target], cutoffs[target]) / len(train) for target in TARGETS}
    for tree in forest.estimators_:
        known, held = tree.apply(x), tree.apply(z)
        order = np.argsort(known, kind="stable")
        leaves, starts = np.unique(known[order], return_index=True)
        ranges = dict(zip(leaves, zip(starts, np.r_[starts[1:], len(order)], strict=True), strict=True))
        for leaf in np.unique(held):
            a, b = ranges[leaf]
            selected = held == leaf
            for target in TARGETS:
                hits = tail_count(values[target][order[a:b]], cutoffs[target][selected])
                score[target][selected] += (hits + 8. * prior[target][selected]) / (b - a + 8.)
    return {name: estimate / len(forest.estimators_) for name, estimate in score.items()}


def predict(train, query, inputs, splitter, mode):
    if mode == "pooled":
        return estimate(train, query, inputs, splitter)
    scores = {target: np.empty(len(query)) for target in TARGETS}
    for regime in (0, 1):
        use = query[REGIME].eq(regime).to_numpy()
        result = estimate(train.loc[train[REGIME].eq(regime)], query.loc[use], inputs, splitter)
        for target in TARGETS:
            scores[target][use] = result[target]
    return scores


def all_cross(train, query, inputs):
    return {f"{mode}|split_{split}|tail_{tail}": values
            for mode, split in product(MODES, TARGETS)
            for tail, values in predict(train, query, inputs, split, mode).items()}


def compare_diagonal(previous, query, methods):
    check = previous.loc[previous.candidate.str.endswith(f"|{LEAF}")]
    for mode, target in product(MODES, TARGETS):
        old = check.loc[check.candidate.eq(f"{target}|{mode}|{LEAF}")]
        observed = query[KEYS].merge(old[KEYS + ["score"]], on=KEYS, validate="one_to_one")
        assert len(observed) == len(query)
        np.testing.assert_allclose(observed.score, methods[f"{mode}|split_{target}|tail_{target}"],
                                   rtol=0, atol=1.e-12)


def read_scores(path):
    return pd.read_csv(path, float_precision="round_trip", parse_dates=KEYS[1:])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    panel, features, manifest = build()
    features.extend([GAP, REGIME])
    historical = historical_held(panel)
    diag_historical = read_scores(DIAGONAL / "pre2026_predictions.csv")
    audit, old_score, cuts = [], [], {}
    for year in YEARS:
        cutoff = pd.Timestamp(f"{year}-01-01")
        train = panel.loc[panel.resolved_at.lt(cutoff)]
        query = historical.loc[historical[DATE].dt.year.eq(year)].reset_index(drop=True)
        assert train.resolved_at.max() < query[DATE].min()
        values = all_cross(train, query, features)
        compare_diagonal(diag_historical.loc[diag_historical.year.eq(year)], query, values)
        base = query.item.map(train.groupby("item").spike_label.mean()).to_numpy()
        for inter, scores in values.items():
            ap, macro = label_scores(query, scores)
            accuracy = probability_metrics(query, scores, base, candidate=inter, year=year)[0]
            audit.append({**accuracy, "n": len(query), "ap": ap, "macro_ap": macro})
            old_score.append(query[COLUMNS + [GAP, REGIME]].assign(candidate=inter, year=year, score=scores))
            if year == 2025:
                cuts[inter] = validation_thresholds(query, scores)
        print("high-coordinate crossing OOT", year, len(query), flush=True)
    development = pd.DataFrame(audit)
    winner = development.groupby("candidate").macro_ap.mean().idxmax()
    quotas = {item: 29 for item in historical.item.unique()}
    protocol = {
        "design": "Two-by-two crossing of the outcome regressed by identical 56 ExtraTrees and tail statistic. Both event labels identical.",
        "nominal event": "7-calendar-day increase >=20%. U=R+g-log(1.20). Thus U_j>=g_t equals R_j>=log(1.20)+g_t-g_j within a leaf.",
        "factorial_pairs": ["same split, change leaf tail", "same leaf tail, change split target"],
        "leaf_n": LEAF, "selection": "Mean 2022–25 crop-macro AP only; fixed 2025 negative-score cutoff applied after declaration.",
        "locked": winner, "thresholds_2025": cuts, "crop_quotas": quotas,
        "panel_sha256": manifest["sha256"], "historical_diagonal_sha256": hash_file(DIAGONAL / "pre2026_predictions.csv"),
        "this_script_sha256": hash_file(Path(__file__)),
    }
    (OUT / "protocol_2025_lock.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8")
    development.to_csv(OUT / "historical_metrics.csv", index=False, encoding="utf-8-sig")
    pd.concat(old_score, ignore_index=True).to_csv(OUT / "pre2026_predictions.csv", index=False, encoding="utf-8-sig")

    query = attach(panel, read_spine(FIXED_SPINE / "test_raw.csv"))
    train = panel.loc[panel.resolved_at.lt("2026-01-01")]
    assert train.resolved_at.max() < query[DATE].min()
    assert (len(query), query.spike_label.sum()) == (1099, 126)
    forecasts = all_cross(train, query, features)
    compare_diagonal(read_scores(DIAGONAL / "test_predictions.csv"), query, forecasts)
    basis = query.item.map(train.groupby("item").spike_label.mean()).to_numpy()
    weights, blocks = resample_weights(query, DRAWS)
    operating, budgets, saved, metrics, calibration, boot = {}, {}, [], [], [], {}
    for inter, values in forecasts.items():
        operating[inter] = threshold_alert(query, values, cuts[inter])
        budgets[inter] = fixed_count(query, values, quotas)
        boot[inter] = weighted_metrics(query, values, operating[inter], quotas, weights)
        for name, alarms in (("cut", operating[inter]), ("top116", budgets[inter])):
            metrics.extend(summarize(query, values, alarms, candidate=inter, policy=name))
        calibration.extend(probability_metrics(query, values, basis, candidate=inter, year=2026))
        saved.append(query[COLUMNS + [GAP, REGIME]].assign(candidate=inter, score=values,
                     alert=operating[inter], top116=budgets[inter]))
    y = query.spike_label.to_numpy()
    draws = []
    for mode in MODES:
        controls = []
        for target in TARGETS:
            controls += [(f"{mode}|split_{target}|tail_from_recent_high",
                         f"{mode}|split_{target}|tail_from_current", "leaf_tail")]
            controls += [(f"{mode}|split_from_recent_high|tail_{target}",
                         f"{mode}|split_from_current|tail_{target}", "split_target")]
        for candidate, reference, axis in controls:
            diff = {name: boot[candidate][name] - boot[reference][name] for name in boot[candidate]}
            brier_delta = (forecasts[candidate] - y) ** 2 - (forecasts[reference] - y) ** 2
            diff["brier"] = (weights @ brier_delta) / weights.sum(axis=1)
            for name, vector in diff.items():
                low, high = np.nanquantile(vector, [.025, .975])
                draws.append(dict(candidate=candidate, reference=reference, contrast=axis, metric=name,
                                  lo95=low, hi95=high, draws=DRAWS, blocks=blocks, block_days=BLOCK_DAYS))
    output = pd.DataFrame(metrics)
    output.to_csv(OUT / "test_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(calibration).to_csv(OUT / "test_calibration.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(draws).to_csv(OUT / "test_bootstrap.csv", index=False, encoding="utf-8-sig")
    pd.concat(saved, ignore_index=True).to_csv(OUT / "test_predictions.csv", index=False, encoding="utf-8-sig")
    print("All diagonal score streams matched, 2025-only chosen", winner, flush=True)
    print(output.loc[output.item.eq("전체"), ["candidate", "policy", "ap", "f1", "tp", "fp", "detected"]].to_string(index=False))
    print(pd.DataFrame(calibration).loc[lambda out: out.item.eq("전체"),
                                        ["candidate", "brier", "brier_skill", "fixed_bin_ECE"]].to_string(index=False))


if __name__ == "__main__":
    main()
