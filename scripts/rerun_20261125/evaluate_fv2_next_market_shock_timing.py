"""Audit size-band market shock timing with static and permuted-window controls."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "2")

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from build_exact7_price_diff_panel import PRICE, load_diff_panel
from evaluate_exact7_matched_alert_budget import BLOCK_DAYS, DRAWS, resample_weights
from evaluate_fv2_next_distribution_rank import FOLDS
from evaluate_fv2_next_market_lead_lag import (
    VINTAGES, annual, design_stats, estimate, ratio, raw_changes, write,
)
from fv2_next_boosting_families import dataset
from fv2_next_crop_budget import difference
from fv2_next_fixed_basket_features import source_market
from fv2_next_regime_gated import BENCHMARK, COLUMNS, DATE, ROOT, incumbent_scores
from fv2_next_score_ensemble import fixed_count, hash_file, threshold_alert, validation_thresholds, weighted_metrics

OUT = ROOT / "model_results/fv2_next_market_shock_timing"
WINDOW = 7
PERMUTED = (3, 0, 4, 1, 5, 2, 6)
EVENT_QUANTILE = .85
MIN_MARKET_RETURNS = 60
MODELS = ("logistic", "histgb")
BANDS = ("all", "large", "smaller")
ARMS = ("base", "current", "order_free", "permuted", "chronological")


def window(values):
    position = np.arange(len(values))[:, None] + np.arange(-WINDOW + 1, 1)
    trailing = values[np.maximum(position, 0)].copy()
    trailing[position < 0] = np.nan
    return trailing


def support(valid):
    return (valid.sum(axis=1) >= 3) & valid[:, :3].any(axis=1) & valid[:, -3:].any(axis=1)


def group_summary(values, observed, events, eligible, band, label):
    has = eligible & band[None, :]
    n = has.sum(axis=1)
    can = n >= (5 if label == "all" else 3)
    latest = has & observed[:, -1, :]
    counts = observed.sum(axis=1)
    occurred = events.any(axis=1)
    current = {
        f"current_{label}_active_n": latest.sum(axis=1),
        f"current_{label}_shock_fraction": ratio((latest & events[:, -1]).sum(axis=1), latest.sum(axis=1), can),
        f"current_{label}_avg_return": ratio(np.nansum(np.where(latest, values[:, -1], np.nan), axis=1),
                                           latest.sum(axis=1), can),
    }
    order_free = {
        f"order_free_{label}_active_n": n,
        f"order_free_{label}_observed_days": ratio((counts * has).sum(axis=1), n, can),
        f"order_free_{label}_any_shock": ratio((occurred & has).sum(axis=1), n, can),
        f"order_free_{label}_shock_rate": ratio((events.sum(axis=1) * has).sum(axis=1), (counts * has).sum(axis=1), can),
        f"order_free_{label}_positive_return": ratio(np.nansum(np.where(has[:, None, :], np.maximum(values, 0.), np.nan),
                                                             axis=(1, 2)), (counts * has).sum(axis=1), can),
    }
    return current, order_free


def ordered_summary(events, eligible, bands, prefix):
    result, arrival = {}, {}
    early, late = events[:, :3].any(axis=1), events[:, -3:].any(axis=1)
    hit = events.any(axis=1)
    first = np.argmax(events, axis=1)
    for label, band in bands.items():
        included = eligible & band[None, :]
        count = included.sum(axis=1)
        enough = count >= (5 if label == "all" else 3)
        named = {
            "new_late": (late & ~early),
            "early_only": (early & ~late),
            "both_halves": (early & late),
        }
        for key, hits in named.items():
            result[f"{prefix}_{label}_{key}"] = ratio((hits & included).sum(axis=1), count, enough)
        arrival[label] = ratio((first * (hit & included)).sum(axis=1), (hit & included).sum(axis=1), enough)
        result[f"{prefix}_{label}_first_time"] = arrival[label]
    result[f"{prefix}_large_minus_smaller_first_time"] = arrival["large"] - arrival["smaller"]
    result[f"{prefix}_large_minus_smaller_new_late"] = (
        result[f"{prefix}_large_new_late"] - result[f"{prefix}_smaller_new_late"])
    return result


def features(crop, traded, source_dates):
    dates = pd.date_range(source_dates.min(), source_dates.max(), freq="D", name=DATE)
    p = traded.pivot(index=DATE, columns="market_code", values="price").reindex(dates)
    q = traded.pivot(index=DATE, columns="market_code", values="positive_kg").reindex_like(p)
    dev, common, gap = raw_changes(p)
    return_signal = dev + common[:, None]
    trailing = window(return_signal)
    # Check the exact 7 calendar day trailing alignment including days with no market returns.
    prefix_len = len(p) - 150
    r0, c0, _ = raw_changes(p.iloc[:prefix_len])
    np.testing.assert_allclose(window(r0 + c0[:, None]), trailing[:prefix_len], equal_nan=True)
    result = pd.DataFrame(index=dates)
    audits, audit_markets = [], []
    for begin, end in zip(VINTAGES[:-1], VINTAGES[1:], strict=True):
        fit = dates < begin
        hold = (dates >= begin) & (dates < end)
        if not hold.any():
            continue
        assert dates[fit].max() < dates[hold].min()
        active = np.isfinite(return_signal[fit]).sum(axis=0) >= MIN_MARKET_RETURNS
        assert active.sum() >= 9
        conf = np.full(p.shape[1], np.nan)
        conf[active] = np.maximum(.005, np.nanquantile(return_signal[fit][:, active], EVENT_QUANTILE, axis=0))
        recent = fit & (dates >= begin - pd.Timedelta(days=365))
        size = q.to_numpy()[recent]
        trade_rate = np.nansum(size, axis=0) / int(recent.sum())
        order = np.flatnonzero(active)
        order = order[np.argsort(-trade_rate[order], kind="stable")]
        is_large = np.zeros_like(active)
        is_large[order[:len(order) // 3]] = True
        bands = {"all": active, "large": is_large, "smaller": active & ~is_large}
        values = trailing[hold]
        observed = np.isfinite(values)
        event_labels = values >= conf[None, None, :]
        permuted_obs = observed[:, PERMUTED, :]
        eligible = active[None, :] & support(observed) & support(permuted_obs)
        assert not np.any(event_labels & ~observed)
        counts = (eligible & is_large).sum(axis=1)
        audit = {"item": crop, "vintage": begin, "latest_estimation_date": dates[fit].max(),
                 "obs_period_start": dates[hold].min(), "n_calendar_days": int(hold.sum()),
                 "markets_active": int(active.sum()), "markets_large": int(is_large.sum()),
                 "large_total_prior_volume_share": float(trade_rate[is_large].sum() / trade_rate[active].sum()),
                 "n_days_with_group_support": int(((counts >= 3) & (eligible.sum(axis=1) - counts >= 3)).sum()),
                 "max_observed_return_gap_days": float(np.nanmax(gap[hold]))}
        audits.append(audit)
        for i, market in enumerate(p.columns):
            if active[i]:
                audit_markets.append({"item": crop, "vintage": begin, "market": market, "large": bool(is_large[i]),
                                     "market_return_q85_floor": conf[i], "prior_daily_kg": trade_rate[i],
                                     "n_historical_returns": int(np.isfinite(return_signal[fit, i]).sum())})
        derived = {}
        for name, members in bands.items():
            current, unordered = group_summary(values, observed, event_labels, eligible, members, name)
            derived.update(current)
            derived.update(unordered)
        for prefix, events in (("chronological", event_labels), ("permuted", event_labels[:, PERMUTED, :])):
            derived.update(ordered_summary(events, eligible, bands, prefix))
        for name, result_value in derived.items():
            result.loc[dates[hold], name] = result_value
    return result.reindex(source_dates).reset_index().assign(item=crop), audits, audit_markets


def merge_features(frame, base_fields, out):
    source, manifest = load_diff_panel()
    source = source.rename(columns={PRICE: "origin_price"})
    _, _, cleaned, reconciled = source_market(source, manifest, out)
    assert reconciled.reconciled.all()
    rows, details, parameters = [], [], []
    for crop, block in source.groupby("item", sort=True):
        mine, audits, cutoffs = features(crop, cleaned.loc[cleaned.item.eq(crop)], pd.DatetimeIndex(block[DATE]))
        rows.append(mine)
        details.extend(audits)
        parameters.extend(cutoffs)
        print("built shock timing", crop, len(mine), flush=True)
    extra = pd.concat(rows, ignore_index=True).sort_values(["item", DATE], ignore_index=True)
    extra.to_csv(out / "shock_timing_features.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    write(out, "vintage_audit", details)
    write(out, "market_role_cutoffs", parameters)
    joined = frame.merge(extra, on=["item", DATE], validate="one_to_one")
    assert len(joined) == len(frame)
    field_groups = {name: [column for column in extra if column.startswith(name + "_")] for name in ARMS[1:]}
    static = base_fields + field_groups["current"]
    unordered = static + field_groups["order_free"]
    design = {"base": base_fields, "current": static, "order_free": unordered,
              "permuted": unordered + field_groups["permuted"], "chronological": unordered + field_groups["chronological"]}
    assert len(design["permuted"]) == len(design["chronological"])
    return joined, design


def predict(train, query, start, design):
    return {f"{mode}|{arm}": estimate(train, query, start, mode, inputs)
            for mode in MODELS for arm, inputs in design.items()}


def validation(panel, design):
    origin, held = annual(panel, 2025)
    assert (len(held), int(held.spike_label.sum())) == (1191, 133)
    annual_scores = predict(origin, held, FOLDS[0], design)
    annual_scores[BENCHMARK] = incumbent_scores(held, "validation")
    records, trace, pred = [], [], []
    for start, stop in zip(FOLDS[1:-1], FOLDS[2:], strict=True):
        before = held.resolved_at.lt(start)
        known = held.loc[before].reset_index(drop=True)
        query = held.loc[held[DATE].between(start, stop, inclusive="left")].reset_index(drop=True)
        assert known.resolved_at.max() < query[DATE].min()
        train = panel.loc[panel.resolved_at.lt(start)]
        for name, score in predict(train, query, start, design).items():
            cut = validation_thresholds(known, annual_scores[name][before.to_numpy()])
            alarm = threshold_alert(query, score, cut)
            meta = {"candidate": name, "quarter": str(start.date())}
            records.extend(design_stats(query, score, alarm, **meta))
            trace.extend({**meta, "item": item, "threshold": value} for item, value in cut.items())
            pred.append(query[COLUMNS].assign(score=score, alarm=alarm, **meta))
    table = pd.DataFrame(records)
    choice = table.loc[table.item.eq("전체")].groupby("candidate", as_index=False).agg(
        ap=("ap", "mean"), macro_ap=("macro_ap", "mean"), f1=("f1", "mean"), fp=("fp", "sum"), tp=("tp", "sum"))
    picked = {}
    for mode in MODELS:
        block = choice.loc[choice.candidate.str.startswith(mode + "|")]
        cap = int(block.loc[block.candidate.eq(mode + "|order_free"), "fp"].item())
        ap = block.sort_values(["ap", "candidate"], ascending=[False, True]).candidate.iloc[0]
        f1 = block.loc[block.fp.le(cap)].sort_values(["f1", "fp", "candidate"], ascending=[False, True, True]).candidate.iloc[0]
        picked[mode] = {"ap": ap, "f1": f1, "fp_cap": cap}
    cuts = {name: validation_thresholds(held, score) for name, score in annual_scores.items()}
    quota = {k: len(v) // 10 for k, v in held.groupby("item")}
    assert set(quota.values()) == {29}
    return picked, cuts, quota, table, choice, trace, pd.concat(pred, ignore_index=True)


def evaluate(held, scores, thresholds, quotas, with_intervals):
    rows, episodes, raw, intervals = [], [], [], []
    decisions = {name: (threshold_alert(held, value, thresholds[name]), fixed_count(held, value, quotas))
                 for name, value in scores.items()}
    for name, score in scores.items():
        alert, equal = decisions[name]
        for index, policy in enumerate(("cut", "equal")):
            alarm = decisions[name][index]
            rows.extend(design_stats(held, score, alarm, candidate=name, policy=policy))
            mode = name.split("|")[0]
            if name != BENCHMARK:
                for label in ("base", "order_free", "permuted"):
                    reference = f"{mode}|{label}"
                    episodes.append({"candidate": name, "reference": reference, "policy": policy,
                                     **difference(held, alarm, decisions[reference][index])})
        raw.append(held[COLUMNS].assign(candidate=name, score=score, alert=alert, equal=equal))
    if with_intervals:
        w, blocks = resample_weights(held, DRAWS)
        b = {name: weighted_metrics(held, value, decisions[name][0], quotas, w) for name, value in scores.items()}
        for mode in MODELS:
            name = mode + "|chronological"
            for reference in (BENCHMARK, *(mode + "|" + arm for arm in ARMS[:-1])):
                for metric, values in b[name].items():
                    a, z = np.nanquantile(values - b[reference][metric], [.025, .975])
                    intervals.append({"candidate": name, "reference": reference, "metric": metric, "lo95": a, "hi95": z,
                                      "blocks": blocks, "block_days": BLOCK_DAYS, "draws": DRAWS})
    return rows, episodes, pd.concat(raw, ignore_index=True), intervals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    begin = perf_counter()
    base, inputs, digest, reconciled = dataset()
    panel, design = merge_features(base, inputs, out)
    manifest = {
        "panel_sha256": digest, "code_sha256": hash_file(Path(__file__)), "reconciled_item_days": reconciled,
        "label": "Exact +7 calendar-day observed >=20% national price rise.",
        "features": design, "input_window_days": WINDOW, "placebo_past_snapshot_order": PERMUTED,
        "price_return": "Positive price per market; use daily log change since last price if <=3 calendar days gap with >=6 valid market changes on evaluation day.",
        "market_roles": "Top third of active markets by prior 365-calendar-day average positive kg; refit roles strictly before each annual vintage.",
        "shock": "Markets with >=60 historical returns; threshold max(0.005, market prior vintage 85th percentile). Every issue window is seven calendar days through issue date.",
        "support": "A market must have three valid returns in the trailing week and at least one in each three-day half both for chronological and placebo windows; all arms use the same cohort, and both order variants use precisely the same market eligibility.",
        "controls": "Same cohort and existing 89 frozen inputs, then current shock frequencies, order-free event counts, selected past order rearranged with issue day fixed, true chronological features.",
        "selection": "Forecasts and calibration fit only past resolved data; 2025 rolling mean quarterly AP or max F1 with validation FP no greater than same model/order-free. Full 2025 negative cut at 10%, test 2026 fixed and equal 29 per crop.",
        "history": "Same predeclared methods on 2023/24 in archived cohorts; thresholds use previous year resolved by new year.",
    }
    (out / "feature_protocol.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("shock timing build", len(panel), round(perf_counter() - begin, 2), "s", flush=True)
    if args.preflight:
        return
    picked, cuts, quota, folds, choice, trace, raw = validation(panel, design)
    manifest.update({"choice_2025": picked, "cutoffs_before_2026": cuts, "quotas": quota})
    (out / "protocol_before_2026.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    for k, v in (("validation_results", choice), ("validation_fold_metrics", folds),
                 ("validation_cutoffs", trace), ("validation_predictions", raw)):
        write(out, k, v)
    print("validation lock", picked, flush=True)
    combined = []
    for year in (2023, 2024, 2026):
        year_begin = pd.Timestamp(year, 1, 1)
        if year == 2026:
            local_cuts, local_quota = cuts, quota
        else:
            prev_train, prev_valid = annual(panel, year - 1)
            prev_valid = prev_valid.loc[prev_valid.resolved_at.lt(year_begin)].reset_index(drop=True)
            assert prev_valid.resolved_at.max() < year_begin
            history_scores = predict(prev_train, prev_valid, pd.Timestamp(year - 1, 1, 1), design)
            local_cuts = {k: validation_thresholds(prev_valid, v) for k, v in history_scores.items()}
            local_quota = {k: len(v) // 10 for k, v in prev_valid.groupby("item")}
        train, held = annual(panel, year)
        scores = predict(train, held, year_begin, design)
        if year == 2026:
            assert (len(held), int(held.spike_label.sum())) == (1099, 126)
            scores[BENCHMARK] = incumbent_scores(held, "test")
        metrics, episodes, raw_test, ci = evaluate(held, scores, local_cuts, local_quota, year == 2026)
        for k, v in (("metrics", metrics), ("episodes", episodes), ("predictions", raw_test)):
            write(out, f"year_{year}_{k}", v)
        if ci:
            write(out, "test_2026_paired_intervals", ci)
        combined.extend({"year": year, **r} for r in metrics)
        print("shock timing held", year, len(held), flush=True)
    write(out, "all_year_metrics", combined)
    table = pd.DataFrame(combined)
    print(table.loc[table.year.eq(2026) & table.item.eq("전체"),
                    ["candidate", "policy", "ap", "f1", "tp", "fp", "detected"]].to_string(index=False))
    print("elapsed", round(perf_counter() - begin, 2), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()

