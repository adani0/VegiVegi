"""Repeat frozen adjacency rules out of time in earlier years and test cross-year support."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

from evaluate_exact7_matched_alert_budget import TARGETS, top_budget as bootstrap_budget
from fv2_next_horizon_shape import HORIZONS, add_logits, prepare
from fv2_next_weather_preprocess import (
    DATE, KEYS, ROOT, first_hits, held, json_write, load_panel, model_score,
    order_stat_cutoff, stats, top_budget,
)

OUT = ROOT / "model_results/fv2_next_adjacency_history"
YEARS = range(2022, 2026)
STUDIED = ("day7", "blend_5_9", "blend_6_8", "both_sides")
LEARNERS = {"hgb_weather18": "histgb", "logistic_weather18": "logistic", "hgb_price_diff": "histgb"}
ORIGINAL = "hgb_weather18"
LOCKED_2025 = "blend_5_9"


def historical_cohort(rows, source, year):
    dates = source[KEYS + ["actual_price", "origin_price"]].copy().sort_values(["item", DATE])
    spike = dates.actual_price.ge(1.2 * dates.origin_price) & dates.actual_price.notna()
    new_group = spike.ne(spike.groupby(dates.item).shift(fill_value=False))
    dates["run_id"] = new_group.groupby(dates.item).cumsum().where(spike, -1)
    start, end = pd.Timestamp(year, 1, 1), pd.Timestamp(year + 1, 1, 1)
    eligible = rows.loc[rows[DATE].ge(start) & rows[DATE].lt(end) & rows.resolved_at.lt(end)]
    return eligible.merge(dates[KEYS + ["run_id"]], on=KEYS, validate="one_to_one")


def predictions(rows, query, fields, cutoff, design, stage, audit):
    exact_ready = rows.loc[rows.resolved_at.lt(cutoff)]
    result = query[KEYS + TARGETS].copy()
    assert cutoff <= query[DATE].min()
    for horizon in HORIZONS:
        if horizon == 7:
            train = exact_ready
            resolved = train.resolved_at
        else:
            valid = exact_ready[f"resolved_{horizon}"].lt(cutoff) & exact_ready[f"spike_{horizon}"].notna()
            train = exact_ready.loc[valid].copy()
            train["spike_label"] = train[f"spike_{horizon}"].astype(int)
            resolved = train[f"resolved_{horizon}"]
        assert train.resolved_at.max() < cutoff and resolved.max() < cutoff
        scored = model_score(LEARNERS[design], train, query, fields, cutoff)
        pd.testing.assert_frame_equal(result[KEYS], scored[KEYS])
        result[f"day{horizon}"] = scored.score
        audit.append(dict(
            model=design, horizon=horizon, cutoff=cutoff, experiment=stage, first_issue=query[DATE].min(),
            train_n=len(train), latest_resolved=resolved.max(), exact_latest_resolved=train.resolved_at.max(),
        ))
    logs = add_logits(result)
    result["blend_5_9"] = expit(.75 * logs.logit_day7 + .125 * (logs.logit_day5 + logs.logit_day9))
    result["blend_6_8"] = expit(.75 * logs.logit_day7 + .125 * (logs.logit_day6 + logs.logit_day8))
    result["both_sides"] = expit(.75 * logs.logit_day7 + .25 * np.minimum(logs.early, logs.late))
    return result


def quarterly_metrics(frame, model, year, quarter):
    result = []
    for arm in STUDIED:
        view = frame[KEYS + TARGETS + [arm]].rename(columns={arm: "score"})
        alert = top_budget(view)
        result.append(dict(model=model, year=year, quarter=quarter, method=arm, **stats(view, alert)))
    return result


def append_annual(forecast, calibration, model, year, metrics, comparisons, scores):
    quota = (calibration.groupby("item").size() // 10).to_dict()
    candidate_view = {}
    for method in STUDIED:
        frame = forecast[KEYS + TARGETS + [method]].rename(columns={method: "score"}).copy()
        threshold = {crop: order_stat_cutoff(group.loc[group.spike_label.eq(0), method].to_numpy(), 90)
                     for crop, group in calibration.groupby("item")}
        frame["fixed_previous_year"] = frame.score.ge(frame.item.map(threshold))
        frame["equal_previous_year_count"] = top_budget(frame, quota)
        for policy in ("fixed_previous_year", "equal_previous_year_count"):
            metrics.append(dict(model=model, year=year, method=method, policy=policy,
                                **stats(frame, frame[policy].to_numpy())))
        candidate_view[method] = frame
        scores.append(frame.assign(model=model, year=year, method=method))
    ref = candidate_view["day7"]
    for method in STUDIED[1:]:
        view = candidate_view[method]
        for policy in ("fixed_previous_year", "equal_previous_year_count"):
            reference, changed = first_hits(ref, policy), first_hits(view, policy)
            shared = reference.index.intersection(changed.index)
            timing = changed.loc[shared] - reference.loc[shared]
            comparisons.append(dict(
                model=model, year=year, method=method, policy=policy, shared=len(shared),
                gained=len(changed.index.difference(reference.index)),
                lost=len(reference.index.difference(changed.index)),
                earlier=int((timing < pd.Timedelta(0)).sum()), later=int((timing > pd.Timedelta(0)).sum()),
            ))


def select(quarter_rows, out):
    fold = pd.DataFrame(quarter_rows)
    summary = fold.groupby(["model", "year", "method"], as_index=False).agg(
        hits=("tp", "sum"), false_alarms=("fp", "sum"), alerts=("alerts", "sum"),
        mean_macro_ap=("macro_crop_ap", "mean"),
    )
    baseline = summary.loc[summary.method.eq("day7"), ["model", "year", "hits", "mean_macro_ap"]]
    baseline = baseline.rename(columns={"hits": "baseline_hits", "mean_macro_ap": "baseline_macro_ap"})
    summary = summary.merge(baseline, on=["model", "year"], validate="many_to_one")
    summary["delta_hits"] = summary.hits - summary.baseline_hits
    summary["delta_macro_ap"] = summary.mean_macro_ap - summary.baseline_macro_ap
    rankings = summary.groupby(["model", "method"], as_index=False).agg(
        worst_annual_hit_delta=("delta_hits", "min"), sum_annual_hit_delta=("delta_hits", "sum"),
        mean_annual_ap_delta=("delta_macro_ap", "mean"), years_retained=("delta_hits", lambda v: int((v >= 0).sum())),
    )
    rankings["direct"] = rankings.method.eq("day7")
    rankings = rankings.sort_values(
        ["model", "worst_annual_hit_delta", "sum_annual_hit_delta", "mean_annual_ap_delta", "direct", "method"],
        ascending=[True, False, False, False, False, True],
    )
    picked = dict(rankings.groupby("model", sort=False).method.first())
    rankings["selected"] = rankings.method.eq(rankings.model.map(picked))
    fold.to_csv(out / "quarterly_metrics.csv", index=False)
    summary.to_csv(out / "yearly_quarterly_budget_summary.csv", index=False)
    rankings.to_csv(out / "pre2026_selection.csv", index=False)
    return picked


def historical_uncertainty(scores, out):
    """Resample paired 28-day blocks within year before combining past-year differences."""
    records = []
    sample = scores.loc[scores.model.eq(ORIGINAL) & scores.year.lt(2026)]
    for method in STUDIED[1:]:
        for policy in ("fixed_previous_year", "equal_previous_year_count"):
            point, hit_draws, false_draws = [], [], []
            for year, frame in sample.groupby("year"):
                base = frame.loc[frame.method.eq("day7")].sort_values(KEYS, ignore_index=True)
                alternative = frame.loc[frame.method.eq(method)].sort_values(KEYS, ignore_index=True)
                pd.testing.assert_frame_equal(base[KEYS + TARGETS], alternative[KEYS + TARGETS])
                label = base.spike_label.to_numpy(bool)
                selection = alternative[policy].to_numpy(int) - base[policy].to_numpy(int)
                point.append(((selection * label).sum(), (selection * ~label).sum()))
                block = (base[DATE] - base[DATE].min()).dt.days.to_numpy() // 28
                block_n = block.max() + 1
                rng = np.random.default_rng(20261209 + year)
                multiplicity = rng.multinomial(block_n, np.full(block_n, 1 / block_n), size=2000)[:, block]
                if policy == "fixed_previous_year":
                    hit_draws.append(multiplicity @ (selection * label))
                    false_draws.append(multiplicity @ (selection * ~label))
                else:
                    deltas = []
                    for _, index in base.groupby("item").indices.items():
                        quota = int(base.iloc[index][policy].sum())
                        before = bootstrap_budget(base, index, [quota], multiplicity)[quota][1]
                        after = bootstrap_budget(alternative, index, [quota], multiplicity)[quota][1]
                        deltas.append(after - before)
                    draw = np.sum(deltas, axis=0)
                    hit_draws.append(draw)
                    false_draws.append(-draw)
            hit, false = np.sum(point, axis=0)
            hit_low, hit_high = np.quantile(np.sum(hit_draws, axis=0), [.025, .975])
            false_low, false_high = np.quantile(np.sum(false_draws, axis=0), [.025, .975])
            records.append(dict(method=method, policy=policy, delta_hits=hit, delta_false=false,
                                delta_hits_low=hit_low, delta_hits_high=hit_high,
                                delta_false_low=false_low, delta_false_high=false_high))
    pd.DataFrame(records).to_csv(out / "historical_paired_intervals.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    out = parser.parse_args().out
    out.mkdir(exist_ok=True, parents=True)
    source, weather, manifest = load_panel()
    rows, columns = prepare(source, weather)
    fields = {name: columns if name != "hgb_price_diff" else [v for v in columns if v not in weather]
              for name in LEARNERS}
    year_panel = {year: historical_cohort(rows, source, year) for year in range(2021, 2025)}
    year_panel[2025] = held(rows, "validation")
    design = dict(
        immutable_source=manifest["sha256"], fixed_target="exact t+7 calendar-day observed price 20% or more above t",
        cohort_rule="historical issue and observed +7 target both in same calendar year; 2025/26 locked fv2 cohorts",
        frozen_2025_original=LOCKED_2025, calendar_years=list(YEARS), methods=STUDIED,
        model_fields=fields, refit_schedule="beginning of each quarter for ranking; annually for fixed threshold",
        historical_calibration="separate model trained through year before calibration year; 90th non-spike "
                               "percentile per crop in previous year",
        new_exploratory_selector="within each design, maximize worst single-year hit change versus same-model "
                                 "day7 at equal quarterly crop budget; then total change; mean change in crop AP; "
                                 "then prefer day7 on ties",
        scope="retrospective historical comparisons plus already inspected 2026; no 2026 selection",
    )
    json_write(out / "design.json", design)
    audit, quarter_rows, annual_rows, changes, scores = [], [], [], [], []
    prior_annual = {}
    with threadpool_limits(limits=2):
        for model in LEARNERS:
            prior_annual[model] = predictions(
                rows, year_panel[2021], fields[model], pd.Timestamp("2021-01-01"), model,
                "initial_calibration", audit,
            )
            for year in YEARS:
                start = pd.Timestamp(year, 1, 1)
                annual = predictions(rows, year_panel[year], fields[model], start, model, "annual", audit)
                append_annual(annual, prior_annual[model], model, year, annual_rows, changes, scores)
                prior_annual[model] = annual
                for quarter in range(1, 5):
                    cutoff = pd.Timestamp(year, (quarter - 1) * 3 + 1, 1)
                    stop = cutoff + pd.DateOffset(months=3)
                    if quarter == 1:
                        frame = annual.loc[annual[DATE].ge(cutoff) & annual[DATE].lt(stop)]
                    else:
                        sample = year_panel[year].loc[year_panel[year][DATE].ge(cutoff) & year_panel[year][DATE].lt(stop)]
                        frame = predictions(rows, sample, fields[model], cutoff, model, "quarterly", audit)
                    quarter_rows.extend(quarterly_metrics(frame, model, year, quarter))
                print(f"Historical {model} OOT for {year}.", flush=True)
        winners = select(quarter_rows, out)
        json_write(out / "protocol_before_test.json", dict(**design, frozen_per_design_2026=winners))
        test = held(rows, "test")
        for model in LEARNERS:
            annual = predictions(rows, test, fields[model], pd.Timestamp("2026-01-01"), model, "test", audit)
            append_annual(annual, prior_annual[model], model, 2026, annual_rows, changes, scores)
    summary = pd.DataFrame(annual_rows)
    summary["is_frozen_2025_primary"] = summary.model.eq(ORIGINAL) & summary.method.eq(LOCKED_2025)
    summary["is_exploratory_multiyear_choice"] = summary.method.eq(summary.model.map(winners))
    summary.to_csv(out / "annual_metrics.csv", index=False)
    pd.DataFrame(changes).to_csv(out / "annual_episode_changes.csv", index=False)
    predictions_table = pd.concat(scores, ignore_index=True)
    predictions_table.to_csv(out / "annual_scores.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    historical_uncertainty(predictions_table, out)
    pd.DataFrame(audit).to_csv(out / "learning_date_audit.csv", index=False)
    expected = pd.read_csv(OUT.parent / "fv2_next_horizon_shape/test_metrics.csv")
    for method in STUDIED:
        actual = summary.loc[summary.model.eq(ORIGINAL) & summary.year.eq(2026) & summary.method.eq(method)]
        saved = expected.loc[expected.method.eq(method)]
        for old_policy, new_policy in (("fixed_2025", "fixed_previous_year"), ("equal_116", "equal_previous_year_count")):
            pair = [actual.loc[actual.policy.eq(new_policy), ["ap", "tp", "fp", "detected_episodes"]].to_numpy(),
                    saved.loc[saved.policy.eq(old_policy), ["ap", "tp", "fp", "detected_episodes"]].to_numpy()]
            np.testing.assert_allclose(*pair, rtol=1e-12)
    print(pd.read_csv(out / "pre2026_selection.csv").to_string(index=False))
    print(summary.loc[summary.year.eq(2026), ["model", "method", "policy", "ap", "tp", "fp",
                                            "detected_episodes", "is_exploratory_multiyear_choice"]].to_string(index=False))


if __name__ == "__main__":
    main()
