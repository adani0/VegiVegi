"""Test coupled market spread and transaction-weight changes, with matched main-effect controls."""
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
from evaluate_fv2_next_market_lead_lag import VINTAGES, annual, design_stats, estimate, ratio, write
from fv2_next_boosting_families import dataset
from fv2_next_crop_budget import difference
from fv2_next_fixed_basket_features import source_market
from fv2_next_regime_gated import BENCHMARK, COLUMNS, DATE, ROOT, incumbent_scores
from fv2_next_score_ensemble import fixed_count, hash_file, threshold_alert, validation_thresholds, weighted_metrics

OUT = ROOT / "model_results/fv2_next_market_dispersion_mix"
LAGS = (1, 3, 7)
ARMS = ("base", "main", "separate", "lag14", "coupled")
MODELS = ("logistic", "histgb")
SUMMARY = ("market_n", "past_coverage", "today_coverage", "price_dispersion",
           "dispersion_change", "tv", "within_return", "mix_return", "aligned_mix", "national_residual")


def decompose(prices, qty, reference, lag):
    before = prices.shift(lag).to_numpy()
    now = prices.to_numpy()
    weight0 = qty.shift(lag).to_numpy()
    weight1 = qty.to_numpy()
    in_both = np.isfinite(before) & np.isfinite(now) & np.isfinite(weight0) & np.isfinite(weight1)
    mass0 = np.where(in_both, weight0, 0.)
    mass1 = np.where(in_both, weight1, 0.)
    old_sum, new_sum = mass0.sum(axis=1), mass1.sum(axis=1)
    old_cover = ratio(old_sum, np.nansum(weight0, axis=1))
    new_cover = ratio(new_sum, np.nansum(weight1, axis=1))
    count = in_both.sum(axis=1)
    supported = (count >= 10) & (old_cover >= .8) & (new_cover >= .8)
    old = np.where(in_both, before, 0.)
    new = np.where(in_both, now, 0.)
    w0 = mass0 / np.where(old_sum > 0, old_sum, 1.)[:, None]
    w1 = mass1 / np.where(new_sum > 0, new_sum, 1.)[:, None]
    change_w = w1 - w0
    tv = .5 * np.abs(change_w).sum(axis=1)
    avg = (new + old) / 2.
    spread = (np.where(in_both, avg, -np.inf).max(axis=1)
              - np.where(in_both, avg, np.inf).min(axis=1))
    native = (w0 * old).sum(axis=1)
    inside = ((w0 + w1) * .5 * (new - old)).sum(axis=1)
    mix = (change_w * avg).sum(axis=1)
    maximum = np.zeros(len(spread))
    maximum[supported] = tv[supported] * spread[supported]
    assert (np.abs(mix[supported]) <= maximum[supported] + 1.e-8).all()
    np.testing.assert_allclose((inside + mix)[supported], ((w1 * new).sum(axis=1) - native)[supported],
                               rtol=1.e-10, atol=1.e-8)
    active_old = old[supported]
    active_new = new[supported]
    ib = in_both[supported]
    q0 = np.nanquantile(np.log(np.where(ib, active_old, np.nan)), [.25, .75], axis=1)
    q1 = np.nanquantile(np.log(np.where(ib, active_new, np.nan)), [.25, .75], axis=1)
    iqr0, iqr1 = np.full(len(old), np.nan), np.full(len(old), np.nan)
    iqr0[supported], iqr1[supported] = q0[1] - q0[0], q1[1] - q1[0]
    market_move = ratio(inside, native, supported)
    wmove = ratio(mix, native, supported)
    aligned = np.zeros(len(old))
    is_nonzero = supported & (maximum > 1.e-10)
    aligned[is_nonzero] = (mix[is_nonzero] / maximum[is_nonzero]).clip(-1., 1.)
    total_market_return = (reference / reference.shift(lag) - 1.).to_numpy()
    measurements = (count, old_cover, new_cover, iqr1, iqr1 - iqr0, tv, market_move,
                    wmove, aligned, total_market_return - market_move)
    return {f"main_{name}_{lag}": (np.where(supported, v, np.nan) if j >= 3 else v)
            for j, (name, v) in enumerate(zip(SUMMARY, measurements, strict=True))}


def modulate_table(table, dates, crop):
    items, records = {}, []
    for lag in LAGS:
        d = table[f"main_dispersion_change_{lag}"].to_numpy()
        volume = table[f"main_tv_{lag}"].to_numpy()
        change = table[f"main_within_return_{lag}"].to_numpy()
        residual = table[f"main_national_residual_{lag}"].to_numpy()
        align = table[f"main_aligned_mix_{lag}"].to_numpy()
        observed = np.isfinite(d) & np.isfinite(volume)
        collected = {}
        for vintage, end in zip(VINTAGES[:-1], VINTAGES[1:], strict=True):
            prior = (dates < vintage) & observed
            applying = (dates >= vintage) & (dates < end)
            if not applying.any():
                continue
            both_support = prior.sum() >= 36
            if not both_support:
                continue
            assert dates[prior].max() < dates[applying].min()
            dcut = max(0., float(np.quantile(d[prior], .75)))
            vcut = float(np.quantile(volume[prior], .75))
            higher_d = d >= dcut
            higher_v = volume >= vcut
            jointly = higher_d & higher_v
            past_joint = pd.Series(jointly).shift(14, fill_value=False).to_numpy()
            stale_support = pd.Series(observed).shift(14, fill_value=False).to_numpy()
            paired = observed & stale_support
            mechanisms = {
                "separate_diffuse": (observed, higher_d),
                "separate_switch": (observed, higher_v),
                "separate_diffuse_path": (observed, higher_d * change),
                "separate_switch_path": (observed, higher_v * residual),
            }
            for regime, indicator in (("coupled", jointly), ("lag14", past_joint)):
                mechanisms[f"{regime}_flag"] = paired, indicator
                mechanisms[f"{regime}_within"] = paired, indicator * change
                mechanisms[f"{regime}_residual"] = paired, indicator * residual
                mechanisms[f"{regime}_alignment"] = paired, indicator * align
            for key, (support, values) in mechanisms.items():
                feature_name = f"{key}_{lag}"
                if feature_name not in collected:
                    collected[feature_name] = np.full(len(table), np.nan)
                collected[feature_name][applying] = np.where(support, values, np.nan)[applying]
            records.append({"item": crop, "vintage": vintage, "lag": lag, "fit_examples": int(prior.sum()),
                            "last_source_day": dates[prior].max(), "apply_first_day": dates[applying].min(),
                            "dispersion_q75": dcut, "weight_change_q75": vcut,
                            "project_past_14_and_current_support": int((applying & paired).sum()),
                            "project_joint": int((applying & paired & jointly).sum()),
                            "project_stale_joint": int((applying & paired & past_joint).sum())})
        items.update(collected)
    return table.assign(**items), records


def merge_panel(base, base_inputs, out):
    full, manifest = load_diff_panel()
    full = full.rename(columns={PRICE: "origin_price"})
    _, _, market, audit = source_market(full, manifest, out)
    assert audit.reconciled.all()
    features, times = [], []
    for crop, source in full.groupby("item", sort=True):
        dates = pd.date_range(source[DATE].min(), source[DATE].max(), freq="D", name=DATE)
        good = market.loc[market.item.eq(crop)]
        prices = good.pivot(index=DATE, columns="market_code", values="price").reindex(dates)
        qty = good.pivot(index=DATE, columns="market_code", values="positive_kg").reindex_like(prices)
        national = source.set_index(DATE).origin_price.reindex(dates)
        entries = {}
        for lag in LAGS:
            attributes = decompose(prices, qty, national, lag)
            prefix = len(prices) - 170
            again = decompose(prices.iloc[:prefix], qty.iloc[:prefix], national.iloc[:prefix], lag)
            for key, values in again.items():
                np.testing.assert_allclose(attributes[key][:prefix], values, equal_nan=True)
            entries.update(attributes)
        narrowed, details = modulate_table(pd.DataFrame(entries, index=dates), dates, crop)
        features.append(narrowed.reindex(source[DATE]).reset_index().assign(item=crop))
        times.extend(details)
        print("built dispersion/mix", crop, len(source), flush=True)
    combined = pd.concat(features, ignore_index=True)
    combined.to_csv(out / "known_market_components.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    write(out, "vintage_support", times)
    merged = base.merge(combined, on=["item", DATE], validate="one_to_one")
    assert len(merged) == len(base)
    main = base_inputs + [name for name in combined if name.startswith("main_")]
    separate = main + [name for name in combined if name.startswith("separate_")]
    design = {"base": base_inputs, "main": main, "separate": separate}
    design.update({arm: separate + [name for name in combined if name.startswith(arm + "_")] for arm in ARMS[3:]})
    assert len(design["lag14"]) == len(design["coupled"])
    return merged, design


def score(train, held, cutoff, design):
    return {model + "|" + arm: estimate(train, held, cutoff, model, columns)
            for model in MODELS for arm, columns in design.items()}


def validate(panel, design):
    prior, annual_ref = annual(panel, 2025)
    assert (len(annual_ref), annual_ref.spike_label.sum()) == (1191, 133)
    annual_values = score(prior, annual_ref, FOLDS[0], design)
    annual_values[BENCHMARK] = incumbent_scores(annual_ref, "validation")
    results, forecasts, cut_trace = [], [], []
    for a, b in zip(FOLDS[1:-1], FOLDS[2:], strict=True):
        early = annual_ref.resolved_at.lt(a)
        known = annual_ref.loc[early].reset_index(drop=True)
        held = annual_ref.loc[annual_ref[DATE].between(a, b, inclusive="left")].reset_index(drop=True)
        assert known.resolved_at.max() < held[DATE].min()
        train = panel.loc[panel.resolved_at.lt(a)]
        for name, value in score(train, held, a, design).items():
            boundary = validation_thresholds(known, annual_values[name][early.to_numpy()])
            alerts = threshold_alert(held, value, boundary)
            meta = dict(candidate=name, quarter=str(a.date()))
            results.extend(design_stats(held, value, alerts, **meta))
            forecasts.append(held[COLUMNS].assign(score=value, alert=alerts, **meta))
            cut_trace.extend({**meta, "item": crop, "boundary": cut} for crop, cut in boundary.items())
    metrics = pd.DataFrame(results)
    ranking = metrics.loc[metrics.item.eq("전체")].groupby("candidate", as_index=False).agg(
        ap=("ap", "mean"), f1=("f1", "mean"), fp=("fp", "sum"), tp=("tp", "sum"))
    choice = {}
    for model in MODELS:
        block = ranking.loc[ranking.candidate.str.startswith(model + "|")]
        cap = int(block.loc[block.candidate.eq(model + "|separate"), "fp"].item())
        choice[model] = {
            "ap": block.sort_values(["ap", "candidate"], ascending=[False, True]).candidate.iloc[0],
            "f1": block.loc[block.fp.le(cap)].sort_values(["f1", "fp", "candidate"],
                                                         ascending=[False, True, True]).candidate.iloc[0],
            "validation_fp_cap": cap,
        }
    quotas = {crop: len(group) // 10 for crop, group in annual_ref.groupby("item")}
    assert set(quotas.values()) == {29}
    bounds = {name: validation_thresholds(annual_ref, value) for name, value in annual_values.items()}
    return choice, bounds, quotas, metrics, ranking, cut_trace, pd.concat(forecasts, ignore_index=True)


def evaluate(held, scores, cuts, quotas, with_boot):
    table, episodes, forecasts, intervals = [], [], [], []
    alarms = {name: (threshold_alert(held, value, cuts[name]), fixed_count(held, value, quotas))
              for name, value in scores.items()}
    for name, value in scores.items():
        alerts, equal = alarms[name]
        family = name.split("|")[0]
        for index, (policy, alert) in enumerate((("cut", alerts), ("equal", equal))):
            table.extend(design_stats(held, value, alert, candidate=name, policy=policy))
            if name == BENCHMARK:
                continue
            for control in ("base", "main", "separate", "lag14"):
                reference = family + "|" + control
                episodes.append({"candidate": name, "reference": reference, "policy": policy,
                                 **difference(held, alert, alarms[reference][index])})
        forecasts.append(held[COLUMNS].assign(candidate=name, score=value, alert=alerts, equal=equal))
    if with_boot:
        w, count = resample_weights(held, DRAWS)
        samples = {name: weighted_metrics(held, value, alarms[name][0], quotas, w) for name, value in scores.items()}
        for family in MODELS:
            name = family + "|coupled"
            for ref in (BENCHMARK, *(family + "|" + arm for arm in ARMS[:-1])):
                for metric, value in samples[name].items():
                    lo, hi = np.nanquantile(value - samples[ref][metric], [.025, .975])
                    intervals.append({"candidate": name, "reference": ref, "metric": metric, "lo95": lo, "hi95": hi,
                                      "n_blocks": count, "block_days": BLOCK_DAYS, "draws": DRAWS})
    return table, episodes, pd.concat(forecasts, ignore_index=True), intervals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    started = perf_counter()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    base, columns, digest, days = dataset()
    panel, design = merge_panel(base, columns, out)
    manifest = {
        "sha256": digest, "code_sha256": hash_file(Path(__file__)), "n_reconciled_market_item_days": days,
        "exact_label": "Observed national price rise >=20 percent exactly 7 calendar days later.",
        "source_design": "For each row compare market prices and positive transaction weights at exact t-1/3/7 only if both market observations exist. Coverage >=80% positive volume each date and >=10 markets. Missing components stay missing.",
        "decomposition": "Restricted market basket shift equals sum average weight × price change plus sum weight change × average price; verified for every supported row. Signed mix is bounded by total variation of weights × price range. Aligned mix divides by this bound.",
        "regime": "At each annual vintage crop and lag, 75th percentile of known past price dispersion increase and weight movement determine separate flags; joint flags operate on the contemporaneous known price residual, within-market return and alignment. Lag14 control shifts only joint flag and shares the same available rows.",
        "design": design, "selection": "2025 Q2–Q4 mean AP and mean F1 with total 2025 FP capped by independent high flags. Quarter uses only earlier resolved 2025 score cutoffs. Final negatives 10% cut from full 2025 and freeze; retrospective top29 per crop.",
        "retrospective": "Historical 2023–24, fixed designs, immediately previous year cutoff restricted to labels resolved before application.",
    }
    (out / "feature_protocol.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("dispersion/mix features", len(panel), round(perf_counter() - started, 2), "s", flush=True)
    if args.preflight:
        return
    chosen, cuts, quotas, folds, ranks, boundaries, forecasts = validate(panel, design)
    manifest.update({"choice": chosen, "cuts": cuts, "quotas": quotas})
    (out / "protocol_before_2026.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    for name, records in (("validation_metrics", ranks), ("validation_folds", folds),
                          ("validation_cutoffs", boundaries), ("validation_forecasts", forecasts)):
        write(out, name, records)
    print("locked", chosen, flush=True)
    summary = []
    for year in (2023, 2024, 2026):
        y0 = pd.Timestamp(year, 1, 1)
        if year == 2026:
            applied_cuts, applied_quotas = cuts, quotas
        else:
            fit, previous = annual(panel, year - 1)
            previous = previous.loc[previous.resolved_at.lt(y0)].reset_index(drop=True)
            assert previous.resolved_at.max() < y0
            pv = score(fit, previous, pd.Timestamp(year - 1, 1, 1), design)
            applied_cuts = {name: validation_thresholds(previous, value) for name, value in pv.items()}
            applied_quotas = {crop: len(group) // 10 for crop, group in previous.groupby("item")}
        fit, target = annual(panel, year)
        values = score(fit, target, y0, design)
        if year == 2026:
            assert (len(target), int(target.spike_label.sum())) == (1099, 126)
            values[BENCHMARK] = incumbent_scores(target, "test")
        table, changes, outputs, ci = evaluate(target, values, applied_cuts, applied_quotas, with_boot=year == 2026)
        for name, records in (("metrics", table), ("episodes", changes), ("scores", outputs)):
            write(out, f"year_{year}_{name}", records)
        if ci:
            write(out, "test_paired_intervals", ci)
        summary.extend({"year": year, **r} for r in table)
        print("dispersion/mix evaluated", year, len(target), flush=True)
    write(out, "all_year_metrics", summary)
    total = pd.DataFrame(summary)
    print(total.loc[total.year.eq(2026) & total.item.eq("전체"),
                    ["candidate", "policy", "ap", "f1", "tp", "fp", "detected"]].to_string(index=False))
    print("elapsed", round(perf_counter() - started, 2), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()

