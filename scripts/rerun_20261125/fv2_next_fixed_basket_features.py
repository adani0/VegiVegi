"""Test lag-weighted and robust wholesale-market price inputs with frozen national labels."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from evaluate_exact7_matched_alert_budget import DRAWS, TARGETS, resample_weights
from fv2_next_adjacency_history import historical_cohort
from fv2_next_causal_analogs import frozen_weather_reference
from fv2_next_seasonal_market import BREADTH, COVERAGE, MIX, W, market_features
from fv2_next_weather_preprocess import (
    DATA, DATE, FOLDS, KEYS, ROOT, bootstrap_budget, first_hits, held, json_write,
    load_panel, model_score, order_stat_cutoff, sha, stats, top_budget,
)

OUT = ROOT / "model_results/fv2_next_fixed_basket_features"
MARKET = ROOT / "data/at_four_crop_origin_weather_v01/market_daily.csv.gz"
VOLUME, AMOUNT = "거래물량_kg", "거래금액_원"
LAGS = (1, 3, 7)
SPANS = (28, 90)
MIN_COVERAGE, MIN_MARKETS, TRIM = .80, 10, .10
MODELS = ("histgb", "logistic")
PRIMARY = ("base", "coverage28", "fixed28", "fixed90", "median28", "trim28", "replace28")
BENCHMARK = "prior_breadth_mix"


def source_market(source, manifest, out):
    frozen = pd.read_csv(DATA / manifest["panel"], usecols=["item", DATE, VOLUME, AMOUNT],
                         parse_dates=[DATE], float_precision="round_trip")
    frozen = source[["item", DATE, "origin_price"]].merge(frozen, on=["item", DATE], validate="one_to_one")
    market = pd.read_csv(MARKET, dtype={"day": str, "market_code": str}, float_precision="round_trip")
    market[DATE] = pd.to_datetime(market.pop("day"), format="%Y%m%d")
    assert (len(market), market.market_code.nunique()) == (405464, 32)
    assert not market.duplicated(["item", DATE, "market_code"]).any()
    totals = market.groupby(["item", DATE], as_index=False).agg(
        signed_kg=("kg", "sum"), signed_won=("won", "sum"), recorded_markets=("market_code", "nunique"),
    )
    reconciliation = frozen.merge(totals, on=["item", DATE], how="left", validate="one_to_one")
    reconciliation["kg_delta"] = reconciliation.signed_kg - reconciliation[VOLUME]
    reconciliation["won_delta"] = reconciliation.signed_won - reconciliation[AMOUNT]
    reconciliation["reconciled"] = reconciliation.kg_delta.abs().le(1e-5) & reconciliation.won_delta.abs().le(.001)
    reconciliation["price_delta"] = reconciliation.signed_won / reconciliation.signed_kg - reconciliation.origin_price
    succeeded = reconciliation.loc[reconciliation.reconciled]
    assert np.allclose(succeeded.origin_price, succeeded.signed_won / succeeded.signed_kg, rtol=1e-12)
    safe = market.merge(succeeded[["item", DATE]], on=["item", DATE], validate="many_to_one")
    signed = ~(safe.kg.gt(0) & safe.won.gt(0))
    safe["void_abs_won"] = safe.won.abs().where(signed, 0)
    safe["total_abs_won"] = safe.won.abs()
    safe["price"] = (safe.won / safe.kg.where(safe.kg.ne(0))).where(~signed)
    safe["positive_kg"] = safe.kg.where(~signed)
    reconciliation.to_csv(out / "market_reconciliation.csv", index=False)
    annual = reconciliation.assign(year=reconciliation[DATE].dt.year).groupby(["item", "year"]).agg(
        rows=("reconciled", "size"), reconciled=("reconciled", "sum"),
        max_kg_delta=("kg_delta", lambda x: x.abs().max()), max_won_delta=("won_delta", lambda x: x.abs().max()),
    )
    annual.to_csv(out / "reconciliation_by_crop_year.csv")
    return frozen, market, safe, reconciliation


def interpolate_midmass(values, weight):
    """Weighted median and fractional 10%-tail trim for each row of matched prices."""
    finite = np.isfinite(values) & (weight > 0)
    values = np.where(finite, values, 0.)
    weight = np.where(finite, weight, 0.)
    size = weight.sum(axis=1)
    weight = np.divide(weight, size[:, None], out=np.zeros_like(weight), where=size[:, None] > 0)
    ranks = np.argsort(values, kind="stable", axis=1)
    sorted_values = np.take_along_axis(values, ranks, axis=1)
    sorted_weight = np.take_along_axis(weight, ranks, axis=1)
    end = sorted_weight.cumsum(axis=1)
    begin = end - sorted_weight
    used = np.maximum(np.minimum(end, 1 - TRIM) - np.maximum(begin, TRIM), 0.)
    median = sorted_values[np.arange(len(size)), (end >= .5).argmax(axis=1)]
    trimmed = (used * sorted_values).sum(axis=1) / (1 - 2 * TRIM)
    median[size == 0] = np.nan
    trimmed[size == 0] = np.nan
    assert np.allclose(used.sum(axis=1)[size > 0], 1 - 2 * TRIM)
    return median, trimmed


def basket_prices(source, market, reconciliation, out):
    result, audit = [], []
    for crop, target in source.groupby("item"):
        dates = pd.DatetimeIndex(target[DATE])
        available = reconciliation.loc[reconciliation.item.eq(crop)].set_index(DATE).reconciled.reindex(dates)
        rows = market.loc[market.item.eq(crop)]
        price = rows.pivot(index=DATE, columns="market_code", values="price").reindex(dates)
        qty = rows.pivot(index=DATE, columns="market_code", values="positive_kg").reindex(index=dates, columns=price.columns)
        qty = qty.fillna(0).where(available, axis=0)
        quality = rows.groupby(DATE)[["void_abs_won", "total_abs_won"]].sum().reindex(dates)
        signed_share = quality.void_abs_won / quality.total_abs_won
        ready = pd.Series(dates.where(available), index=dates).ffill().shift(1)
        assert (ready.dropna() < ready.dropna().index).all()
        panel = pd.DataFrame(dict(item=crop, **{DATE: dates, "latest_prior_qty": ready.to_numpy(),
                                              "signed_share": signed_share.to_numpy()}))
        national = target.origin_price.to_numpy()
        for span in SPANS:
            # The rolling window counts national trading dates, with unreconciled days excluded.
            shifted = qty.shift(1)
            raw_weight = shifted.rolling(span, min_periods=int(np.ceil(.8 * span))).sum()
            weights = raw_weight.div(raw_weight.sum(axis=1, min_count=1), axis=0)
            active = price.notna() & weights.gt(0)
            active_weights = weights.where(active)
            active_share = active_weights.sum(axis=1, min_count=1)
            count = active.sum(axis=1).where(active.any(axis=1))
            price_ok = active_share.ge(MIN_COVERAGE) & count.ge(MIN_MARKETS)
            fixed_value = (active_weights * price).sum(axis=1, min_count=1).div(active_share).where(price_ok)
            median, trimmed = interpolate_midmass(np.log(price.to_numpy()), weights.fillna(0).to_numpy())
            panel[f"level{span}"] = fixed_value.to_numpy()
            panel[f"fixed_gap{span}"] = np.log(fixed_value.to_numpy() / national)
            panel[f"median_gap{span}"] = np.where(price_ok, median - np.log(national), np.nan)
            panel[f"trim_gap{span}"] = np.where(price_ok, trimmed - np.log(national), np.nan)
            panel[f"coverage_level{span}"] = active_share.to_numpy()
            panel[f"coverage_count{span}"] = count.to_numpy()
            panel[f"weight_hhi{span}"] = weights.pow(2).sum(axis=1, min_count=1).to_numpy()
            weighted_history = raw_weight.notna().any(axis=1)
            for ix in np.flatnonzero(weighted_history.to_numpy())[::134]:
                manual = qty.iloc[max(0, ix - span):ix].sum(axis=0)
                np.testing.assert_allclose(weights.iloc[ix], manual / manual.sum(), atol=1e-12, rtol=1e-12)
                audit.append(dict(item=crop, issue=dates[ix], span=span,
                                  first_possible_volume_date=dates[max(0, ix - span)],
                                  last_verified_volume_date=ready.iloc[ix], denominator_kg=manual.sum()))
            for lag in LAGS:
                previous = price.shift(lag)
                shared = active & previous.notna()
                used = weights.where(shared)
                mass = used.sum(axis=1, min_count=1)
                common_market_n = shared.sum(axis=1).where(shared.any(axis=1))
                valid = common_market_n.ge(MIN_MARKETS) & mass.ge(MIN_COVERAGE)
                fixed_now = (used * price).sum(axis=1, min_count=1)
                fixed_then = (used * previous).sum(axis=1, min_count=1)
                fixed = np.log(fixed_now / fixed_then).where(valid)
                median, trimmed = interpolate_midmass(np.log(price / previous).to_numpy(), used.fillna(0).to_numpy())
                panel[f"coverage_match{span}_{lag}"] = mass.to_numpy()
                panel[f"fixed_match{span}_{lag}"] = fixed.to_numpy()
                panel[f"median_match{span}_{lag}"] = np.where(valid, median, np.nan)
                panel[f"trim_match{span}_{lag}"] = np.where(valid, trimmed, np.nan)
        result.append(panel)
    pd.DataFrame(audit).to_csv(out / "lag_weight_reconstruction_audit.csv", index=False)
    return pd.concat(result, ignore_index=True)


def inputs(source, weather, manifest, out):
    raw, market, good, comparison = source_market(source, manifest, out)
    basket = basket_prices(source, good, comparison, out)
    previous_market, previous_check = market_features(raw, market)
    verified = comparison[["item", DATE, "reconciled"]].merge(previous_check[["item", DATE, "reconciled"]],
                                                               on=["item", DATE], validate="one_to_one")
    assert verified.reconciled_x.eq(verified.reconciled_y).all()
    rows, base = frozen_weather_reference(source, weather)
    basket["alt_log"] = np.log(basket.level28)
    alt_lags = {f"basket_lag{k}": basket.groupby("item").alt_log.shift(k) for k in range(28)}
    alt_diffs = {f"basket_diff{k}": basket.level28 - basket.groupby("item").level28.shift(k)
                 for k in (1, 3, 5, 7)}
    basket = pd.concat([basket, pd.DataFrame(alt_lags), pd.DataFrame(alt_diffs)], axis=1)
    cover = lambda span: [f"coverage_level{span}", f"coverage_count{span}", f"weight_hhi{span}", "signed_share",
                          *[f"coverage_match{span}_{lag}" for lag in LAGS]]
    design = {"base": base, "coverage28": base + cover(28)}
    for name, span, family in (("fixed28", 28, "fixed"), ("fixed90", 90, "fixed"),
                               ("median28", 28, "median"), ("trim28", 28, "trim")):
        design[name] = base + cover(span) + [f"{family}_gap{span}", *[f"{family}_match{span}_{lag}" for lag in LAGS]]
    alt_meta = [name for name in base if not name.startswith(("price_lag", "price_diff_obs"))]
    design["replace28"] = [*alt_lags, *alt_diffs, *alt_meta, *cover(28)]
    known_market = [f"{var}_{span}" for var in (*COVERAGE, *BREADTH, *MIX) for span in W]
    design[BENCHMARK] = base + ["market_hhi", "market_highest_share", "market_active", *known_market]
    rows = rows.merge(basket, on=["item", DATE], validate="one_to_one")
    rows = rows.merge(previous_market, on=["item", DATE], validate="one_to_one")
    assert len(rows) == len(rows.drop_duplicates(KEYS))
    assert np.isfinite(rows[base]).all().all() and not np.isinf(rows[list(dict.fromkeys(sum(design.values(), [])))]).any().any()
    basket.to_csv(out / "causal_basket_features.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    return rows, design, comparison, market


def fit(model, train, query, cutoff, fields):
    if model == "histgb" or not train[fields].isna().any().any() and not query[fields].isna().any().any():
        return model_score(model, train, query, fields, cutoff)
    assert train.resolved_at.max() < cutoff <= query[DATE].min()
    complete_once = [name for name in fields if train[name].notna().any()]
    estimator = make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                              StandardScaler(), LogisticRegression(C=.12, max_iter=500))
    estimator.fit(train[complete_once], train.spike_label)
    return query[KEYS + TARGETS].assign(score=estimator.predict_proba(query[complete_once])[:, 1])


def select(rows, validation, design, out, eligible=PRIMARY):
    measures = []
    for cutoff, stop in zip(FOLDS[:-1], FOLDS[1:], strict=True):
        train = rows.loc[rows.resolved_at.lt(cutoff)]
        target = validation.loc[validation[DATE].ge(cutoff) & validation[DATE].lt(stop)]
        for model in MODELS:
            for name, columns in design.items():
                scored = fit(model, train, target, cutoff, columns)
                measures.append(dict(fold=cutoff, model=model, inputs=name, train_n=len(train),
                                     last_label=train.resolved_at.max(), **stats(scored, top_budget(scored))))
        print(f"Basket inputs compared on {len(target)} validation rows for {cutoff.date()}.", flush=True)
    results = pd.DataFrame(measures)
    screen = results.groupby(["model", "inputs"], as_index=False).agg(
        hits=("tp", "sum"), mean_macro_ap=("macro_crop_ap", "mean"), alerts=("alerts", "sum"),
    )
    screen["eligible"] = screen.inputs.isin(eligible)
    screen = screen.sort_values(["model", "eligible", "hits", "mean_macro_ap", "inputs"],
                                ascending=[True, False, False, False, True])
    selected = screen.groupby("model", sort=False).inputs.first().to_dict()
    screen["selected"] = screen.inputs.eq(screen.model.map(selected))
    screen.to_csv(out / "validation_selection.csv", index=False)
    results.to_csv(out / "validation_fold_metrics.csv", index=False)
    return selected


def test_eval(rows, validation, test, design, selected, out):
    old = rows.loc[rows.resolved_at.lt(FOLDS[0])]
    new = rows.loc[rows.resolved_at.lt(FOLDS[-1])]
    quotas = (validation.groupby("item").size() // 10).to_dict()
    metrics, results, history = [], [], []
    for model in MODELS:
        for name, columns in design.items():
            calibration = fit(model, old, validation, FOLDS[0], columns)
            thresholds = {crop: order_stat_cutoff(group.loc[group.spike_label.eq(0), "score"].to_numpy(), 90)
                          for crop, group in calibration.groupby("item")}
            scored = fit(model, new, test, FOLDS[-1], columns)
            scored["fixed_2025"] = scored.score.ge(scored.item.map(thresholds))
            scored["equal_116"] = top_budget(scored, quotas)
            scored = scored.assign(model=model, inputs=name, threshold=scored.item.map(thresholds))
            for policy in ("fixed_2025", "equal_116"):
                metrics.append(dict(model=model, inputs=name, policy=policy, selected=selected[model] == name,
                                    **stats(scored, scored[policy].to_numpy())))
            results.append(scored)
            history.append(dict(model=model, inputs=name, train_n=len(new), last_training_label=new.resolved_at.max(),
                                calibration_train_n=len(old), calibration_last_label=old.resolved_at.max()))
    table = pd.DataFrame(metrics)
    table.to_csv(out / "test_metrics.csv", index=False)
    all_scores = pd.concat(results, ignore_index=True)
    all_scores.to_csv(out / "test_scores.csv", index=False)
    pd.DataFrame(history).to_csv(out / "test_training_cutoff.csv", index=False)
    paired, episode_audit = [], []
    for model, subset in all_scores.groupby("model"):
        parts = {name: frame.sort_values(KEYS, ignore_index=True) for name, frame in subset.groupby("inputs")}
        base = parts["base"]
        weights, blocks = resample_weights(base, DRAWS)
        indices = base.groupby("item").indices
        for name, changed in parts.items():
            if name == "base":
                continue
            pd.testing.assert_frame_equal(base[KEYS + TARGETS], changed[KEYS + TARGETS])
            bootstrap = []
            for crop, ix in indices.items():
                quota = quotas[crop]
                after = bootstrap_budget(changed, ix, [quota], weights)[quota][1]
                before = bootstrap_budget(base, ix, [quota], weights)[quota][1]
                bootstrap.append(after - before)
            matched = np.sum(bootstrap, axis=0)
            positives = base.spike_label.to_numpy(bool)
            for policy in ("fixed_2025", "equal_116"):
                a, b = first_hits(base, policy), first_hits(changed, policy)
                both = a.index.intersection(b.index)
                lost, gained = a.index.difference(b.index), b.index.difference(a.index)
                delta_time = b.loc[both] - a.loc[both]
                if policy == "equal_116":
                    tp, fp = matched, -matched
                else:
                    delta = changed[policy].to_numpy(int) - base[policy].to_numpy(int)
                    tp, fp = weights @ (delta * positives), weights @ (delta * ~positives)
                tp_lo, tp_hi = np.quantile(tp, [.025, .975])
                fp_lo, fp_hi = np.quantile(fp, [.025, .975])
                paired.append(dict(model=model, inputs=name, policy=policy, retained=len(both), gained=len(gained),
                                   lost=len(lost), earlier=int((delta_time < pd.Timedelta(0)).sum()),
                                   later=int((delta_time > pd.Timedelta(0)).sum()), blocks=blocks,
                                   delta_hit_low=tp_lo, delta_hit_high=tp_hi, delta_fp_low=fp_lo, delta_fp_high=fp_hi))
                for status, episodes in (("retained", both), ("gained", gained), ("lost", lost)):
                    for crop, episode in episodes:
                        identity = (crop, episode)
                        episode_audit.append(dict(model=model, inputs=name, policy=policy, item=crop, run_id=episode,
                                                  status=status, baseline_first=a.get(identity), arm_first=b.get(identity)))
    pd.DataFrame(paired).to_csv(out / "test_episode_pairing.csv", index=False)
    pd.DataFrame(episode_audit).to_csv(out / "test_episode_detail.csv", index=False)
    print(table.loc[table.policy.eq("equal_116"),
                    ["model", "inputs", "selected", "ap", "tp", "fp", "detected_episodes"]].to_string(index=False))


def history_eval(rows, source, design, selected, out):
    results, fixed_results = [], []
    past_years = {year: historical_cohort(rows, source, year) for year in range(2021, 2025)}
    past_years[2025] = held(rows, "validation")
    choices = {model: tuple(dict.fromkeys(("base", selected[model], "fixed28", "trim28", "median28")))
               for model in MODELS}
    last = {}
    for year, history in past_years.items():
        start_year = pd.Timestamp(year, 1, 1)
        train_year = rows.loc[rows.resolved_at.lt(start_year)]
        current = {}
        for model, candidates in choices.items():
            for variant in candidates:
                scored = fit(model, train_year, history, start_year, design[variant])
                key = (model, variant)
                current[key] = scored
                if year == 2021:
                    continue
                prior = last[key]
                assert prior.resolved_at.max() < start_year
                thresholds = {crop: order_stat_cutoff(group.loc[group.spike_label.eq(0), "score"].to_numpy(), 90)
                              for crop, group in prior.groupby("item")}
                alert = scored.score.ge(scored.item.map(thresholds)).to_numpy()
                fixed_results.append(dict(
                    model=model, inputs=variant, year=year, last_train_label=train_year.resolved_at.max(),
                    calibration_last_label=prior.resolved_at.max(), **stats(scored, alert),
                ))
        last = current
        if year in (2021, 2025):
            continue
        quarter_dates = pd.date_range(f"{year}-01-01", f"{year+1}-01-01", freq="QS")
        for start, end in zip(quarter_dates[:-1], quarter_dates[1:], strict=True):
            train = rows.loc[rows.resolved_at.lt(start)]
            quarter = history.loc[history[DATE].ge(start) & history[DATE].lt(end)]
            for model, candidates in choices.items():
                for variant in candidates:
                    if start == start_year:
                        panel = current[model, variant]
                        scored = panel.loc[panel[DATE].ge(start) & panel[DATE].lt(end)]
                    else:
                        scored = fit(model, train, quarter, start, design[variant])
                    results.append(dict(model=model, inputs=variant, year=year, fold=start,
                                        last_train_label=train.resolved_at.max(), **stats(scored, top_budget(scored))))
        print(f"Historical stability {year} checked.", flush=True)
    history = pd.DataFrame(results)
    yearly = history.groupby(["year", "model", "inputs"], as_index=False).agg(
        hits=("tp", "sum"), alerts=("alerts", "sum"), false_alerts=("fp", "sum"), mean_macro_ap=("macro_crop_ap", "mean"),
    )
    ref = yearly.loc[yearly.inputs.eq("base"), ["year", "model", "hits"]].rename(columns={"hits": "base_hits"})
    yearly = yearly.merge(ref, on=["year", "model"], validate="many_to_one")
    yearly["delta_hits"] = yearly.hits - yearly.base_hits
    yearly["selected_by_2025"] = yearly.inputs.eq(yearly.model.map(selected))
    history.to_csv(out / "historical_quarter_metrics.csv", index=False)
    yearly.to_csv(out / "historical_stability.csv", index=False)
    pd.DataFrame(fixed_results).to_csv(out / "historical_fixed_alerts.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    source, weather, manifest = load_panel()
    rows, design, market_audit, raw_market = inputs(source, weather, manifest, out)
    validation = held(rows, "validation")
    meta = dict(
        source_national_sha256=manifest["sha256"], source_signed_market_sha256=sha(MARKET),
        source_market_rows=len(raw_market), markets=int(raw_market.market_code.nunique()),
        negative_market_kg=int(raw_market.kg.lt(0).sum()), negative_market_won=int(raw_market.won.lt(0).sum()),
        market_price_unusable=int((~(raw_market.kg.gt(0) & raw_market.won.gt(0))).sum()),
        market_totals_reconciled=int(market_audit.reconciled.sum()), national_rows=len(market_audit),
        target="freeze fv2 observed exact t+7 calendar days and at least 20% rise",
        weights="positive-volume market rows on reconciled national trading days t−28/t−90 through t−1; "
                "at least 80% of the trailing observation slots reconciled",
        analysis_coverage="at least 10 matched markets and 80% of previous volume weight observed",
        candidate_fields=design, selection="2025 quarters, same 10% alerts within crop and quarter; "
                                           "most hits then mean macro AP then candidate name",
        previous_market_comparator=BENCHMARK,
    )
    json_write(out / "design.json", meta)
    with threadpool_limits(limits=2):
        selected = select(rows, validation, design, out)
        json_write(out / "protocol_before_test.json", {**meta, "selected": selected})
        test = held(rows, "test")
        test_eval(rows, validation, test, design, selected, out)
        history_eval(rows, source, design, selected, out)


if __name__ == "__main__":
    main()
