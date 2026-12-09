"""Test whether neighboring calendar-day forecasts add information about the exact day-seven event."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from evaluate_exact7_matched_alert_budget import DRAWS, TARGETS, resample_weights
from fv2_next_causal_analogs import frozen_weather_reference
from fv2_next_weather_preprocess import (
    DATE, FOLDS, KEYS, ROOT, bootstrap_budget, first_hits, held, json_write, load_panel,
    model_score, order_stat_cutoff, stats, top_budget,
)

OUT = ROOT / "model_results/fv2_next_horizon_shape"
HORIZONS = (5, 6, 7, 8, 9)
HEADS = tuple(f"day{horizon}" for horizon in HORIZONS)
REFIT_YEARS = range(2019, 2025)
BASE = "day7"
OPTIONS = ("day7", "blend_6_8", "blend_5_9", "both_sides", "stack_day7", "stack_path")


def prepare(source, weather):
    rows, fields = frozen_weather_reference(source, weather)
    daily_price = source.set_index(["item", DATE]).origin_price
    for horizon in HORIZONS:
        future_date = rows[DATE] + pd.Timedelta(days=horizon)
        known = daily_price.reindex(pd.MultiIndex.from_arrays([rows.item, future_date])).to_numpy()
        if horizon == 7:
            comparable = np.isfinite(known)
            np.testing.assert_allclose(rows.actual_price.to_numpy()[comparable], known[comparable], rtol=1e-12)
            assert future_date.eq(rows.resolved_at).all()
            continue
        rows[f"resolved_{horizon}"] = future_date
        rows[f"spike_{horizon}"] = np.where(
            np.isfinite(known), (known >= 1.2 * rows.origin_price).astype(float), np.nan
        )
    return rows, fields


def heads(rows, query, fields, cutoff, stage, audits):
    base = query[KEYS + TARGETS].copy()
    for horizon in HORIZONS:
        train = rows.loc[rows.resolved_at.lt(cutoff)].copy()
        future_name = "resolved_at"
        if horizon != 7:
            future_name = f"resolved_{horizon}"
            label = f"spike_{horizon}"
            train = train.loc[train[future_name].lt(cutoff) & train[label].notna()].copy()
            train["spike_label"] = train[label].astype(int)
        assert train[future_name].max() < cutoff <= query[DATE].min()
        frame = model_score("histgb", train, query, fields, cutoff)
        pd.testing.assert_frame_equal(frame[KEYS], base[KEYS])
        base[f"day{horizon}"] = frame.score
        audits.append(dict(
            stage=stage, cutoff=cutoff, horizon=horizon, training_n=len(train),
            training_spikes=int(train.spike_label.sum()), last_auxiliary_resolved=train[future_name].max(),
            last_day7_resolved=train.resolved_at.max(), first_issued=query[DATE].min(), evaluation_n=len(query),
        ))
    return base


def historic_oof(rows, fields, audits):
    saved = []
    for year in REFIT_YEARS:
        start, stop = pd.Timestamp(year, 1, 1), pd.Timestamp(year + 1, 1, 1)
        sample = rows.loc[rows[DATE].ge(start) & rows[DATE].lt(stop)].copy()
        sample["run_id"] = -1
        saved.append(heads(rows, sample, fields, start, "stack_training_oof", audits).assign(fit_cutoff=start))
        print(f"Built genuinely future scores for stacking in {year}.", flush=True)
    return pd.concat(saved, ignore_index=True)


def add_logits(scores):
    probabilities = scores[list(HEADS)].clip(1e-6, 1 - 1e-6)
    result = logit(probabilities).add_prefix("logit_")
    early = result[["logit_day5", "logit_day6"]].mean(axis=1)
    late = result[["logit_day8", "logit_day9"]].mean(axis=1)
    result["early"] = early
    result["late"] = late
    return result


def blend(oof, score, cutoff, stack_audit):
    eligible = oof.loc[oof.resolved_at.lt(cutoff)]
    assert eligible.fit_cutoff.le(eligible[DATE]).all()
    assert eligible.resolved_at.max() < cutoff <= score[DATE].min()
    train = add_logits(eligible)
    logs = add_logits(score)
    scored = score.copy()
    scored["blend_6_8"] = expit(.75 * logs.logit_day7 + .125 * (logs.logit_day6 + logs.logit_day8))
    scored["blend_5_9"] = expit(.75 * logs.logit_day7 + .125 * (logs.logit_day5 + logs.logit_day9))
    scored["both_sides"] = expit(.75 * logs.logit_day7 + .25 * np.minimum(logs.early, logs.late))
    for arm, columns in (("stack_day7", ["logit_day7"]), ("stack_path", ["logit_day7", "early", "late"])):
        estimator = make_pipeline(StandardScaler(), LogisticRegression(C=.10, max_iter=500))
        estimator.fit(train[columns], eligible.spike_label)
        scored[arm] = estimator.predict_proba(logs[columns])[:, 1]
        for name, beta in zip(columns, estimator[-1].coef_.ravel(), strict=True):
            stack_audit.append(dict(
                cutoff=cutoff, arm=arm, predictor=name, standardized_coefficient=beta,
                training_rows=len(eligible), last_stack_outcome_resolved=eligible.resolved_at.max(),
            ))
    return scored


def screen(rows, validation, fields, oof, audit, stack_audit, out):
    metrics, previous = [], []
    for start, stop in zip(FOLDS[:-1], FOLDS[1:], strict=True):
        query = validation.loc[validation[DATE].ge(start) & validation[DATE].lt(stop)]
        raw = heads(rows, query, fields, start, "selection", audit)
        training = pd.concat([oof, *previous], ignore_index=True)
        forecasts = blend(training, raw, start, stack_audit)
        previous.append(raw.assign(fit_cutoff=start))
        for method in OPTIONS:
            view = forecasts[KEYS + TARGETS + [method]].rename(columns={method: "score"})
            metrics.append(dict(fold=start, method=method, **stats(view, top_budget(view))))
        print(f"Finished method comparison for {start.date()}.", flush=True)
    fold_scores = pd.DataFrame(metrics)
    selection = fold_scores.groupby("method", as_index=False).agg(
        validation_hits=("tp", "sum"), validation_fp=("fp", "sum"),
        mean_macro_ap=("macro_crop_ap", "mean"), alert_n=("alerts", "sum"),
    )
    selection = selection.sort_values(["validation_hits", "mean_macro_ap", "method"],
                                      ascending=[False, False, True])
    selected = selection.method.iloc[0]
    selection["selected"] = selection.method.eq(selected)
    selection.to_csv(out / "validation_selection.csv", index=False)
    fold_scores.to_csv(out / "validation_fold_metrics.csv", index=False)
    return selected, pd.concat([oof, *previous], ignore_index=True)


def cohort_analysis(rows, cut, destination):
    train = rows.loc[rows.resolved_at.lt(cut)]
    summaries = []
    for horizon in HORIZONS:
        if horizon == 7:
            continue
        eligible = train.loc[train[f"resolved_{horizon}"].lt(cut) & train[f"spike_{horizon}"].notna()]
        for crop, data in eligible.groupby("item"):
            target = data.spike_label.eq(1)
            neighbor = data[f"spike_{horizon}"].eq(1)
            summaries.append(dict(
                horizon=horizon, item=crop, both_outcomes_observed=len(data), day7_spikes=target.sum(),
                adjacent_spikes=neighbor.sum(), coincident_spikes=(target & neighbor).sum(),
                adjacent_given_day7=float(neighbor[target].mean()),
                adjacent_given_non_day7=float(neighbor[~target].mean()),
            ))
    pd.DataFrame(summaries).to_csv(destination, index=False)


def assess(calibration, scored, selected, quota, out):
    metrics, frames = [], {}
    for method in OPTIONS:
        view = scored[KEYS + TARGETS + [method]].rename(columns={method: "score"}).sort_values(KEYS, ignore_index=True)
        thresholds = {crop: order_stat_cutoff(group.loc[group.spike_label.eq(0), method].to_numpy(), 90)
                      for crop, group in calibration.groupby("item")}
        view["threshold"] = view.item.map(thresholds)
        view["fixed_2025"] = view.score.ge(view.threshold)
        view["equal_116"] = top_budget(view, quota)
        for policy in ("fixed_2025", "equal_116"):
            metrics.append(dict(method=method, policy=policy, selected_in_2025=method == selected,
                                **stats(view, view[policy].to_numpy())))
        frames[method] = view.assign(method=method)
    table = pd.DataFrame(metrics)
    table.to_csv(out / "test_metrics.csv", index=False)
    pd.concat(frames.values(), ignore_index=True).to_csv(out / "test_decisions.csv", index=False)
    scored.to_csv(out / "test_forecast_path.csv", index=False)
    differences, episode_rows = [], []
    ref = frames[BASE]
    weights, block_count = resample_weights(ref, DRAWS)
    groups = ref.groupby("item", sort=True).indices
    for method, view in frames.items():
        if method == BASE:
            continue
        pd.testing.assert_frame_equal(ref[KEYS + TARGETS], view[KEYS + TARGETS])
        by_crop = []
        for crop, index in groups.items():
            budget = quota[crop]
            ref_hits = bootstrap_budget(ref, index, [budget], weights)[budget][1]
            obs_hits = bootstrap_budget(view, index, [budget], weights)[budget][1]
            by_crop.append(obs_hits - ref_hits)
        matched_delta = np.sum(by_crop, axis=0)
        labels = ref.spike_label.to_numpy(dtype=bool)
        for policy in ("fixed_2025", "equal_116"):
            old, new = first_hits(ref, policy), first_hits(view, policy)
            shared = old.index.intersection(new.index)
            gained = new.index.difference(old.index)
            lost = old.index.difference(new.index)
            delta = new.loc[shared] - old.loc[shared]
            if policy == "equal_116":
                hit_delta, false_delta = matched_delta, -matched_delta
            else:
                alert_delta = view[policy].to_numpy(int) - ref[policy].to_numpy(int)
                hit_delta = weights @ (alert_delta * labels)
                false_delta = weights @ (alert_delta * ~labels)
            hit_low, hit_high = np.quantile(hit_delta, [.025, .975])
            false_low, false_high = np.quantile(false_delta, [.025, .975])
            differences.append(dict(
                method=method, policy=policy, retained=len(shared), gained=len(gained), lost=len(lost),
                earlier=int(delta.lt(pd.Timedelta(0)).sum()), later=int(delta.gt(pd.Timedelta(0)).sum()),
                bootstrap_blocks=block_count, delta_hits_low=hit_low, delta_hits_high=hit_high,
                delta_false_low=false_low, delta_false_high=false_high,
            ))
            for label, episodes in (("retained", shared), ("gained", gained), ("lost", lost)):
                for crop, episode in episodes:
                    episode_rows.append(dict(method=method, policy=policy, item=crop, episode=episode,
                                             change=label, day7_first=old.get((crop, episode)),
                                             method_first=new.get((crop, episode))))
    pd.DataFrame(differences).to_csv(out / "test_paired_changes.csv", index=False)
    pd.DataFrame(episode_rows).to_csv(out / "test_paired_episodes.csv", index=False)
    print(table.loc[table.policy.eq("equal_116"),
                    ["method", "selected_in_2025", "ap", "tp", "fp", "detected_episodes"]].to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    out = parser.parse_args().out
    out.mkdir(exist_ok=True, parents=True)
    source, weather, manifest = load_panel()
    rows, fields = prepare(source, weather)
    validation = held(rows, "validation")
    audit, stack_audit = [], []
    design = dict(
        data_sha256=manifest["sha256"], day7_target="actual t+7 calendar days at least 20% above t",
        alternate_training_horizons=HORIZONS, base_features=fields, candidates=OPTIONS,
        same_training_rows_as_day7_except_if="auxiliary quote unobserved or cannot resolve before cutoff",
        level2_fit="2019-2024 annual OOF, with eligible already-resolved 2025 quarterly OOF accumulated",
        test="previously inspected 2026 fixed fv2 cohort, not independent confirmation",
        qualification="2025 quarterly expanding refits, 10% per crop and quarter; most hit days, "
                      "then mean per-crop AP, then method identifier",
    )
    json_write(out / "design.json", design)
    with threadpool_limits(limits=2):
        oof = historic_oof(rows, fields, audit)
        selected, prior_predictions = screen(rows, validation, fields, oof, audit, stack_audit, out)
        quota = (validation.groupby("item").size() // 10).to_dict()
        assert sum(quota.values()) == 116
        json_write(out / "protocol_before_test.json", {**design, "selected": selected, "test_quota": quota})
        calibration_raw = heads(rows, validation, fields, FOLDS[0], "cutoff_calibration", audit)
        calibration = blend(oof, calibration_raw, FOLDS[0], stack_audit)
        test = held(rows, "test")
        future_raw = heads(rows, test, fields, FOLDS[-1], "test", audit)
        scored = blend(prior_predictions, future_raw, FOLDS[-1], stack_audit)
    assert test.loc[test.spike_label.eq(1), ["item", "run_id"]].drop_duplicates().shape[0] == 54
    pd.DataFrame(audit).to_csv(out / "head_training_window_audit.csv", index=False)
    pd.DataFrame(stack_audit).to_csv(out / "stack_training_window_audit.csv", index=False)
    cohort_analysis(rows, FOLDS[-1], out / "historical_label_alignment.csv")
    assess(calibration, scored, selected, quota, out)


if __name__ == "__main__":
    main()
