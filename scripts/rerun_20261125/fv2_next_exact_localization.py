"""Separate the risk of a nearby spike from the risk of its exact day-seven timing."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from evaluate_exact7_matched_alert_budget import DRAWS, TARGETS, resample_weights
from fv2_next_horizon_shape import HORIZONS, prepare
from fv2_next_weather_preprocess import (
    DATE, FOLDS, KEYS, ROOT, bootstrap_budget, first_hits, held, json_write,
    load_panel, model_score, order_stat_cutoff, stats, top_budget,
)

OUT = ROOT / "model_results/fv2_next_exact_localization"
NEIGHBORS = [f"spike_{horizon}" for horizon in HORIZONS if horizon != 7]
DESIGN = ("window_elapsed", "all_adjacent_observed")
METHODS = ("direct_full", "direct_common", "three_class", "factorized", "factorized_mix25")
PRIMARY = [f"{DESIGN[0]}__{method}" for method in METHODS]
BASE = f"{DESIGN[0]}__direct_full"
ERROR_CLASSES = ("nearby_spike", "no_observed_nearby_spike", "followup_incomplete")


def create_labels(source, weather):
    rows, fields = prepare(source, weather)
    adjacent = rows[NEIGHBORS]
    rows["adjacent_observed"] = adjacent.notna().sum(axis=1)
    rows["window_end"] = rows[DATE] + pd.Timedelta(days=9)
    rows["window_matured_in_source"] = rows.window_end.le(rows.item.map(source.groupby("item")[DATE].max()))
    near_spike = adjacent.eq(1).any(axis=1)
    rows["localization_class"] = np.select([rows.spike_label.eq(1), near_spike], [2, 1], default=0)
    rows["diagnostic_error"] = np.select(
        [rows.spike_label.eq(1), near_spike, rows.window_matured_in_source],
        ["exact_spike", ERROR_CLASSES[0], ERROR_CLASSES[1]], default=ERROR_CLASSES[2],
    )
    assert rows.localization_class.eq(2).eq(rows.spike_label.eq(1)).all()
    return rows, fields


def learner_probabilities(train_x, label, query_x):
    estimator = HistGradientBoostingClassifier(
        learning_rate=.06, max_iter=120, max_leaf_nodes=15, min_samples_leaf=35,
        l2_regularization=2., early_stopping=False, random_state=3017,
    )
    estimator.fit(train_x, label)
    return pd.DataFrame(estimator.predict_proba(query_x), index=query_x.index, columns=estimator.classes_)


def fit_scores(rows, query, fields, cutoff, design, stage, audit):
    oldest = rows.loc[rows.resolved_at.lt(cutoff)]
    train = oldest.loc[oldest.window_end.lt(cutoff) & oldest.window_matured_in_source]
    if design == "all_adjacent_observed":
        train = train.loc[train.adjacent_observed.eq(len(NEIGHBORS))]
    assert train.window_end.max() < cutoff <= query[DATE].min()
    x, z = train[fields], query[fields]
    three = learner_probabilities(x, train.localization_class, z)
    nearby = train.localization_class.ne(0)
    broad = learner_probabilities(x, nearby, z)[True]
    exact_given_near = learner_probabilities(x.loc[nearby], train.loc[nearby].spike_label, z)[1]
    direct = learner_probabilities(x, train.spike_label, z)[1]
    factorized = broad * exact_given_near
    mixed = expit(.75 * logit(direct.clip(1e-6, 1 - 1e-6))
                  + .25 * logit(factorized.clip(1e-6, 1 - 1e-6)))
    result = query[KEYS + TARGETS + ["adjacent_observed", "diagnostic_error"]].assign(
        direct_common=direct, three_class=three[2], factorized=factorized, factorized_mix25=mixed,
        broad_window_score=broad, exact_given_window_score=exact_given_near,
        three_class_near_only=three[1],
    )
    if design == DESIGN[0]:
        legacy = model_score("histgb", oldest, query, fields, cutoff)
        pd.testing.assert_frame_equal(legacy[KEYS], result[KEYS])
        result["direct_full"] = legacy.score
    audit.append(dict(
        design=design, stage=stage, cutoff=cutoff, exact_only_training_n=len(oldest),
        common_training_n=len(train), common_adjacent_all_observed=int(train.adjacent_observed.eq(4).sum()),
        common_adjacent_none_observed=int(train.adjacent_observed.eq(0).sum()),
        common_known_exact=int(train.spike_label.sum()), common_known_nearby_only=int(train.localization_class.eq(1).sum()),
        common_known_no_observed_spike=int(train.localization_class.eq(0).sum()),
        last_exact_only_resolution=oldest.resolved_at.max(), last_common_window_end=train.window_end.max(),
        first_evaluation_day=query[DATE].min(), evaluation_n=len(query),
    ))
    return result


def score_all(rows, query, fields, cutoff, stage, audit, designs=DESIGN):
    frames = []
    for design in designs:
        result = fit_scores(rows, query, fields, cutoff, design, stage, audit)
        choices = METHODS if design == DESIGN[0] else METHODS[1:]
        for method in choices:
            frame = result[KEYS + TARGETS + ["adjacent_observed", "diagnostic_error", method]].rename(
                columns={method: "score"}
            )
            frame["candidate"] = f"{design}__{method}"
            frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def screen(rows, query, fields, audit, out):
    fold_metrics = []
    for start, stop in zip(FOLDS[:-1], FOLDS[1:], strict=True):
        sample = query.loc[query[DATE].ge(start) & query[DATE].lt(stop)]
        scores = score_all(rows, sample, fields, start, "selection", audit)
        for name, group in scores.groupby("candidate"):
            fold_metrics.append(dict(fold=start, candidate=name, **stats(group, top_budget(group))))
        print(f"Localization 2025 validation {start.date()} on {len(sample)} common rows.", flush=True)
    fold = pd.DataFrame(fold_metrics)
    summary = fold.groupby("candidate", as_index=False).agg(
        hits=("tp", "sum"), false_alerts=("fp", "sum"), alerts=("alerts", "sum"), mean_macro_ap=("macro_crop_ap", "mean"),
    )
    summary["eligible_primary"] = summary.candidate.isin(PRIMARY)
    summary = summary.sort_values(["eligible_primary", "hits", "mean_macro_ap", "candidate"],
                                  ascending=[False, False, False, True])
    selected = summary.candidate.iloc[0]
    summary["selected"] = summary.candidate.eq(selected)
    summary.to_csv(out / "validation_selection.csv", index=False)
    fold.to_csv(out / "validation_fold_metrics.csv", index=False)
    return selected


def diagnose(test, selected, calibration, quota, out):
    metrics, crops, forecasts, paired, episodes = [], [], [], [], []
    for name, group in test.groupby("candidate"):
        frame = group.sort_values(KEYS, ignore_index=True)
        cutoffs = {
            crop: order_stat_cutoff(sample.loc[sample.spike_label.eq(0), "score"].to_numpy(), 90)
            for crop, sample in calibration.loc[calibration.candidate.eq(name)].groupby("item")
        }
        frame["threshold"] = frame.item.map(cutoffs)
        frame["fixed_2025"] = frame.score.ge(frame.threshold)
        frame["equal_116"] = top_budget(frame, quota)
        forecasts.append(frame)
        for policy in ("fixed_2025", "equal_116"):
            counts = stats(frame, frame[policy].to_numpy())
            diagnosed = {error: int((frame[policy] & frame.diagnostic_error.eq(error)).sum())
                         for error in ERROR_CLASSES}
            assert sum(diagnosed.values()) == counts["fp"]
            metrics.append(dict(candidate=name, policy=policy, selected_in_2025=name == selected,
                                **counts, **diagnosed))
            for crop, sample in frame.groupby("item"):
                crops.append(dict(
                    candidate=name, policy=policy, item=crop, **stats(sample, sample[policy].to_numpy()),
                    **{error: int((sample[policy] & sample.diagnostic_error.eq(error)).sum())
                       for error in ERROR_CLASSES},
                ))
    indexed = {frame.candidate.iloc[0]: frame for frame in forecasts}
    reference = indexed[BASE]
    weights, blocks = resample_weights(reference, DRAWS)
    indices = reference.groupby("item", sort=True).indices
    for name, method in indexed.items():
        if name == BASE:
            continue
        pd.testing.assert_frame_equal(reference[KEYS + TARGETS], method[KEYS + TARGETS])
        base_name = f"{name.split('__')[0]}__direct_common"
        comparisons = [BASE] if base_name == name else [BASE, base_name]
        for comparator in comparisons:
            base = indexed[comparator]
            budget_draws = []
            for crop, ix in indices.items():
                budget = quota[crop]
                new_hits = bootstrap_budget(method, ix, [budget], weights)[budget][1]
                base_hits = bootstrap_budget(base, ix, [budget], weights)[budget][1]
                budget_draws.append(new_hits - base_hits)
            budget_hit_delta = np.sum(budget_draws, axis=0)
            for policy in ("fixed_2025", "equal_116"):
                old, new = first_hits(base, policy), first_hits(method, policy)
                shared = old.index.intersection(new.index)
                gained = new.index.difference(old.index)
                lost = old.index.difference(new.index)
                timing = new.loc[shared] - old.loc[shared]
                if policy == "equal_116":
                    hit_draws, false_draws = budget_hit_delta, -budget_hit_delta
                else:
                    decision_delta = method[policy].to_numpy(int) - base[policy].to_numpy(int)
                    label = base.spike_label.to_numpy(bool)
                    hit_draws = weights @ (decision_delta * label)
                    false_draws = weights @ (decision_delta * ~label)
                lo_hit, hi_hit = np.quantile(hit_draws, [.025, .975])
                lo_false, hi_false = np.quantile(false_draws, [.025, .975])
                paired.append(dict(comparator=comparator, candidate=name, policy=policy, retained=len(shared),
                                   gained=len(gained), lost=len(lost), earlier=int((timing < pd.Timedelta(0)).sum()),
                                   later=int((timing > pd.Timedelta(0)).sum()), resampling_blocks=blocks,
                                   hit_delta_95_low=lo_hit, hit_delta_95_high=hi_hit,
                                   false_delta_95_low=lo_false, false_delta_95_high=hi_false))
                for status, episode_set in (("retained", shared), ("gained", gained), ("lost", lost)):
                    for crop, episode in episode_set:
                        pair = (crop, episode)
                        episodes.append(dict(comparator=comparator, candidate=name, policy=policy, status=status,
                                             item=crop, run_id=episode, before=old.get(pair), after=new.get(pair)))
    full = pd.DataFrame(metrics)
    full.to_csv(out / "test_metrics.csv", index=False)
    pd.DataFrame(crops).to_csv(out / "test_crop_metrics.csv", index=False)
    pd.concat(forecasts, ignore_index=True).to_csv(out / "test_scores.csv", index=False)
    pd.DataFrame(paired).to_csv(out / "paired_episode_changes.csv", index=False)
    pd.DataFrame(episodes).to_csv(out / "paired_episode_detail.csv", index=False)
    print(full.loc[full.candidate.isin(PRIMARY),
                   ["candidate", "policy", "tp", "fp", "detected_episodes", *ERROR_CLASSES]].to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    source, weather, manifest = load_panel()
    rows, fields = create_labels(source, weather)
    validation = held(rows, "validation")
    quota = (validation.groupby("item").size() // 10).to_dict()
    assert sum(quota.values()) == 116
    design = dict(
        source_sha256=manifest["sha256"], label="7 exact calendar days, at least 20% price increase",
        lapse="Auxiliary 5–9 calendar window entirely before cutoff, ignoring unquoted days; "
              "sensitivity conditions on observations on all five days",
        selection="Primary arms only, 2025 Q1–Q4 expanded training; within each crop and quarter top 10%; "
                  "rank by total exact hits, mean macro AP, method id",
        inputs=fields, locked_test_already_explored=True, fixed_test_budget=quota, primary_candidates=PRIMARY,
        common_training_designs=DESIGN,
    )
    json_write(out / "design.json", design)
    audit = []
    with threadpool_limits(limits=2):
        selected = screen(rows, validation, fields, audit, out)
        json_write(out / "protocol_before_test.json", {**design, "selected": selected})
        calibration = score_all(rows, validation, fields, FOLDS[0], "cutoff_calibration", audit)
        test = held(rows, "test")
        assert test.loc[test.spike_label.eq(1), ["item", "run_id"]].drop_duplicates().shape[0] == 54
        scores = score_all(rows, test, fields, FOLDS[-1], "test", audit)
        diagnose(scores, selected, calibration, quota, out)
    pd.DataFrame(audit).to_csv(out / "training_label_availability.csv", index=False)
    test.groupby(["item", "diagnostic_error", "adjacent_observed"]).size().rename("count").reset_index().to_csv(
        out / "test_label_coverage.csv", index=False
    )


if __name__ == "__main__":
    main()
