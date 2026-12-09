"""Compare market-based warning vetoes on a frozen alert subset and fixed-size replacements."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from evaluate_exact7_matched_alert_budget import DRAWS, TARGETS, resample_weights
from fv2_next_causal_analogs import frozen_weather_reference
from fv2_next_fixed_basket_features import OUT as BASKET, fit
from fv2_next_market_leave_one_out import OUT as INFLUENCE
from fv2_next_weather_preprocess import (
    DATE, FOLDS, KEYS, ROOT, bootstrap_budget, first_hits, held, json_write, load_panel,
    order_stat_cutoff, sha, stats, top_budget,
)

OUT = ROOT / "model_results/fv2_next_market_set_ablation"
FEATURES = ("national_above_fixed", "fixed_match28_7", "fixed_match28_3", "coverage_level28",
            "national_7_outside_range", "national_7_largest_upward")
GATES = ("none", "weak_market_both_horizons", "national_above_fixed_and_weak",
         "thin_and_national_sensitive", "large_upward_influence_and_weak")


def input_panel(source, weather):
    rows, base = frozen_weather_reference(source, weather)
    definition = json.loads((BASKET / "design.json").read_text(encoding="utf-8"))
    fixed = definition["candidate_fields"]["fixed28"]
    basket_path = BASKET / "causal_basket_features.csv.gz"
    leaveout_path = INFLUENCE / "market_exclusion_features.csv.gz"
    basket_columns = [column for column in fixed if column not in base]
    basket = pd.read_csv(basket_path, usecols=["item", DATE, *basket_columns], parse_dates=[DATE],
                         float_precision="round_trip")
    omit = pd.read_csv(leaveout_path, usecols=["item", DATE, *FEATURES[-2:]], parse_dates=[DATE],
                       float_precision="round_trip")
    rows = rows.merge(basket, on=["item", DATE], validate="one_to_one")
    rows = rows.merge(omit, on=["item", DATE], validate="one_to_one")
    rows["national_above_fixed"] = -rows.fixed_gap28
    return rows, {"histgb": base, "logistic": fixed}, dict(basket_sha256=sha(basket_path), omission_sha256=sha(leaveout_path))


def create_flags(rows, out):
    prior = rows.loc[rows[DATE].lt(FOLDS[0])]
    assert prior[DATE].max() < FOLDS[0]
    quantiles = {
        "low7": ("fixed_match28_7", .2), "low3": ("fixed_match28_3", .2),
        "middle7": ("fixed_match28_7", .4), "gap": ("national_above_fixed", .8),
        "thin": ("coverage_level28", .1), "width": ("national_7_outside_range", .8),
        "upward": ("national_7_largest_upward", .8),
    }
    limits = pd.DataFrame({name: prior.groupby("item")[feature].quantile(q)
                           for name, (feature, q) in quantiles.items()})
    assert np.isfinite(limits).all().all()
    limits.to_csv(out / "physically_defined_cutoffs_through_2024.csv")
    bound = {name: rows.item.map(limits[name]) for name in limits}
    rows = rows.assign(
        none=False,
        weak_market_both_horizons=rows.fixed_match28_7.le(bound["low7"]) & rows.fixed_match28_3.le(bound["low3"]),
        national_above_fixed_and_weak=rows.national_above_fixed.ge(bound["gap"])
                                      & rows.fixed_match28_7.le(bound["middle7"]),
        thin_and_national_sensitive=rows.coverage_level28.le(bound["thin"])
                                     & rows.national_7_outside_range.ge(bound["width"]),
        large_upward_influence_and_weak=rows.national_7_largest_upward.ge(bound["upward"])
                                        & rows.fixed_match28_7.le(bound["middle7"]),
    )
    return rows


def indexed_scores(model, train, query, cutoff, design):
    score = fit(model, train, query, cutoff, design[model])
    assert score.index.equals(query.index)
    return score.assign(**{name: query[name] for name in GATES}).sort_values(KEYS, ignore_index=True)


def decision_changes(frame, before, after):
    labels = frame.spike_label.to_numpy(bool)
    gained = after & ~before
    lost = before & ~after
    original = first_hits(frame.assign(alert=before), "alert")
    changed = first_hits(frame.assign(alert=after), "alert")
    shared = original.index.intersection(changed.index)
    move = changed.loc[shared] - original.loc[shared]
    return dict(
        before_alerts=int(before.sum()), after_alerts=int(after.sum()),
        removed_true=int((lost & labels).sum()), removed_false=int((lost & ~labels).sum()),
        added_true=int((gained & labels).sum()), added_false=int((gained & ~labels).sum()),
        retained_true=int((before & after & labels).sum()),
        retained_episodes=len(shared), lost_episodes=len(original.index.difference(changed.index)),
        new_episodes=len(changed.index.difference(original.index)),
        earlier=int((move < pd.Timedelta(0)).sum()), later=int((move > pd.Timedelta(0)).sum()),
    )


def penalize(frame, gate):
    return frame.assign(score=frame.score - 2 * frame[gate].astype(int))


def screen(rows, validation, design, out):
    changes, audit = [], []
    for start, stop in zip(FOLDS[:-1], FOLDS[1:], strict=True):
        train = rows.loc[rows.resolved_at.lt(start)]
        query = validation.loc[validation[DATE].ge(start) & validation[DATE].lt(stop)]
        for model in design:
            score = indexed_scores(model, train, query, start, design)
            raw = top_budget(score)
            audit.append(dict(stage="selection", model=model, cutoff=start, first_date=score[DATE].min(),
                              last_label=train.resolved_at.max(), train_n=len(train), eval_n=len(score)))
            for gate in GATES:
                restriction = raw & ~score[gate].to_numpy(bool)
                replace = top_budget(penalize(score, gate))
                assert not (restriction & ~raw).any() and raw.sum() == replace.sum()
                for task, proposed in (("subset", restriction), ("replace", replace)):
                    changes.append(dict(fold=start, model=model, approach=task, gate=gate,
                                        **decision_changes(score, raw, proposed)))
    folds = pd.DataFrame(changes)
    summary = folds.groupby(["model", "approach", "gate"], as_index=False).agg(
        removed_true=("removed_true", "sum"), removed_false=("removed_false", "sum"),
        added_true=("added_true", "sum"), added_false=("added_false", "sum"),
        lost_episodes=("lost_episodes", "sum"), delayed_episodes=("later", "sum"),
        baseline_alert_count=("before_alerts", "sum"), candidate_alert_count=("after_alerts", "sum"),
    )
    summary["strictly_eligible"] = summary.removed_true.eq(0)
    summary["net_false_reduction"] = summary.removed_false - summary.added_false
    summary["changed_alerts"] = summary.removed_true + summary.removed_false + summary.added_true + summary.added_false
    summary = summary.sort_values(
        ["model", "approach", "strictly_eligible", "net_false_reduction", "changed_alerts", "gate"],
        ascending=[True, True, False, False, True, True],
    )
    choices = {f"{model}__{approach}": group.iloc[0].gate for (model, approach), group in summary.groupby(["model", "approach"])}
    summary["selected"] = [choices[f"{model}__{mode}"] == gate
                           for model, mode, gate in zip(summary.model, summary.approach, summary.gate, strict=True)]
    folds.to_csv(out / "validation_fold_changes.csv", index=False)
    summary.to_csv(out / "validation_selection.csv", index=False)
    return choices, audit


def evaluate(rows, validation, test, design, choices, audit, out):
    full, records = [], []
    for model in design:
        train = rows.loc[rows.resolved_at.lt(FOLDS[-1])]
        cv_train = rows.loc[rows.resolved_at.lt(FOLDS[0])]
        calibrate = indexed_scores(model, cv_train, validation, FOLDS[0], design)
        trial = indexed_scores(model, train, test, FOLDS[-1], design)
        quotas = (validation.groupby("item").size() // 10).to_dict()
        assert sum(quotas.values()) == 116
        thresholds = {crop: order_stat_cutoff(group.loc[group.spike_label.eq(0), "score"].to_numpy(), 90)
                      for crop, group in calibrate.groupby("item")}
        base_fixed = trial.score.ge(trial.item.map(thresholds)).to_numpy()
        base_rank = top_budget(trial, quotas)
        veto = choices[f"{model}__subset"]
        replacement = choices[f"{model}__replace"]
        fixed = base_fixed & ~trial[veto].to_numpy(bool)
        subset = base_rank & ~trial[veto].to_numpy(bool)
        replaced = top_budget(penalize(trial, replacement), quotas)
        assert not (fixed & ~base_fixed).any() and not (subset & ~base_rank).any()
        assert replaced.sum() == base_rank.sum()
        audit.extend([
            dict(stage="calibration", model=model, cutoff=FOLDS[0], first_date=calibrate[DATE].min(),
                 last_label=cv_train.resolved_at.max(), train_n=len(cv_train), eval_n=len(calibrate)),
            dict(stage="test", model=model, cutoff=FOLDS[-1], first_date=trial[DATE].min(),
                 last_label=train.resolved_at.max(), train_n=len(train), eval_n=len(trial)),
        ])
        weights, blocks = resample_weights(trial, DRAWS)
        for policy, gate, before, after in (
            ("fixed_2025_subset", veto, base_fixed, fixed),
            ("equal_baseline_subset", veto, base_rank, subset),
            ("equal_116_replacement", replacement, base_rank, replaced),
        ):
            base = stats(trial, before)
            proposed = stats(trial, after)
            if policy == "equal_116_replacement":
                groups = trial.groupby("item").indices
                target = penalize(trial, replacement)
                diffs = []
                for crop, index in groups.items():
                    count = quotas[crop]
                    old = bootstrap_budget(trial, index, [count], weights)[count][1]
                    new = bootstrap_budget(target, index, [count], weights)[count][1]
                    diffs.append(new - old)
                tp_delta = np.sum(diffs, axis=0)
                fp_delta = -tp_delta
            else:
                changed = after.astype(int) - before.astype(int)
                positive = trial.spike_label.to_numpy(bool)
                tp_delta = weights @ (changed * positive)
                fp_delta = weights @ (changed * ~positive)
            tp_low, tp_high = np.quantile(tp_delta, [.025, .975])
            fp_low, fp_high = np.quantile(fp_delta, [.025, .975])
            records.append(dict(
                model=model, policy=policy, gate=gate, blocks=blocks, tp_delta_low=tp_low, tp_delta_high=tp_high,
                fp_delta_low=fp_low, fp_delta_high=fp_high,
                **{f"baseline_{key}": value for key, value in base.items()},
                **{f"result_{key}": value for key, value in proposed.items()},
                **decision_changes(trial, before, after),
            ))
        full.append(trial.assign(model=model, base_fixed=base_fixed, base_equal=base_rank, subset_fixed=fixed,
                                 subset_equal=subset, replacement_equal=replaced))
    metrics = pd.DataFrame(records)
    metrics.to_csv(out / "test_metrics.csv", index=False)
    pd.concat(full, ignore_index=True).to_csv(out / "test_decisions.csv", index=False)
    pd.DataFrame(audit).to_csv(out / "training_date_audit.csv", index=False)
    print(metrics[["model", "policy", "gate", "baseline_tp", "baseline_fp", "result_tp", "result_fp",
                   "lost_episodes", "new_episodes"]].to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    source, weather, manifest = load_panel()
    rows, design, hashes = input_panel(source, weather)
    rows = create_flags(rows, out)
    validation = held(rows, "validation")
    protocol = dict(
        source_sha256=manifest["sha256"], **hashes, labels="fixed fv2: up at least 20% at exactly t+7 calendar days",
        variants=GATES, anchors={"histgb": "weather 18 input", "logistic": "add 28-observation fixed basket"},
        policy="first preserve every true alert issued by baseline on 2025 chronological crop-quarter quotas; "
               "then maximize net false-alert decrease; then prefer fewest changes and deterministic id",
        market_cutoffs="feature quantiles per crop using issue dates before 2025 only",
        subset="may remove a date from the baseline alert set, may not add a date",
        replacement="hold crop alert counts equal, down-rank market-flagged dates and use other dates",
    )
    json_write(out / "design.json", protocol)
    with threadpool_limits(limits=2):
        choice, audit = screen(rows, validation, design, out)
        json_write(out / "protocol_before_test.json", dict(**protocol, selected=choice))
        test = held(rows, "test")
        evaluate(rows, validation, test, design, choice, audit, out)


if __name__ == "__main__":
    main()
