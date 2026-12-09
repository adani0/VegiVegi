"""Forecast the same official wholesale price via held-constant market and residual components."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from evaluate_exact7_matched_alert_budget import DRAWS, TARGETS, resample_weights
from fv2_next_adjacency_history import historical_cohort
from fv2_next_causal_analogs import frozen_weather_reference
from fv2_next_fixed_basket_features import MIN_COVERAGE, MIN_MARKETS, OUT as BASKET, source_market
from fv2_next_weather_preprocess import (
    DATE, FOLDS, KEYS, ROOT, bootstrap_budget, first_hits, held, json_write, load_panel,
    order_stat_cutoff, sha, stats, top_budget,
)

OUT = ROOT / "model_results/fv2_next_market_price_decomposition"
SPAN = 28
ARMS = ("direct_all", "direct_common", "sum_components", "half_residual", "basket_only")
DESIGNS = ("weather18", "weather18_fixed28")
FAMILIES = ("histgb", "extra_trees", "ridge")
HISTORICAL_ARMS = {"extra_trees__weather18_fixed28": "half_residual", "histgb__weather18": "sum_components"}
LOG_TARGET = np.log(1.2)


def separate_market_returns(source, good, reconciled):
    """Use future market prices only in the supervised response."""
    components = []
    for crop, national in source.groupby("item"):
        dates = pd.DatetimeIndex(national[DATE])
        future = dates + pd.Timedelta(days=7)
        valid = reconciled.loc[reconciled.item.eq(crop)].set_index(DATE).reconciled.reindex(dates)
        rows = good.loc[good.item.eq(crop)]
        price = rows.pivot(index=DATE, columns="market_code", values="price").reindex(dates)
        qty = rows.pivot(index=DATE, columns="market_code", values="positive_kg").reindex(
            index=dates, columns=price.columns
        )
        qty = qty.fillna(0).where(valid, axis=0)
        last_known = pd.Series(dates.where(valid), index=dates).ffill().shift()
        assert (last_known.dropna() < last_known.dropna().index).all()
        weight_mass = qty.shift().rolling(SPAN, min_periods=int(np.ceil(MIN_COVERAGE * SPAN))).sum()
        weights = weight_mass.div(weight_mass.sum(axis=1, min_count=1), axis=0)
        ahead = price.reindex(future).set_axis(dates)
        matched = price.notna() & ahead.notna() & weights.gt(0)
        used = weights.where(matched)
        shared_mass = used.sum(axis=1, min_count=1)
        n_markets = matched.sum(axis=1).where(matched.any(axis=1))
        accepted = shared_mass.ge(MIN_COVERAGE) & n_markets.ge(MIN_MARKETS)
        base_value = (price * used).sum(axis=1, min_count=1)
        target_value = (ahead * used).sum(axis=1, min_count=1)
        within = np.log(target_value / base_value).where(accepted).to_numpy()
        log_return = np.log(national.actual_price / national.origin_price).to_numpy()
        gap = log_return - within
        comps = national[KEYS].assign(
            market_log_return=within, residual_market_log_return=gap, log_return=log_return,
            market_match_coverage=shared_mass.to_numpy(), market_match_count=n_markets.to_numpy(),
            last_prior_volume=last_known.to_numpy(),
        )
        known = np.isfinite(comps.residual_market_log_return)
        np.testing.assert_allclose(comps.loc[known, "market_log_return"] + comps.loc[known, "residual_market_log_return"],
                                   comps.loc[known, "log_return"], atol=1e-12)
        assert comps.loc[known, "last_prior_volume"].lt(comps.loc[known, DATE]).all()
        components.append(comps)
    return pd.concat(components, ignore_index=True)


def load_training(source, weather, manifest, out):
    _, _, filtered, matched = source_market(source, manifest, out)
    outcomes = separate_market_returns(source, filtered, matched)
    rows, core = frozen_weather_reference(source, weather)
    basket_path = BASKET / "causal_basket_features.csv.gz"
    basket = pd.read_csv(basket_path, parse_dates=[DATE], float_precision="round_trip")
    fields = json.loads((BASKET / "design.json").read_text(encoding="utf-8"))["candidate_fields"]["fixed28"]
    extra = [column for column in fields if column not in core]
    rows = rows.merge(outcomes, on=KEYS, validate="one_to_one")
    rows = rows.merge(basket[["item", DATE, *extra]], on=["item", DATE], validate="one_to_one")
    assert np.isfinite(rows.log_return).all()
    allowed = set(rows.columns) - set(outcomes.columns)
    assert set(core + extra).issubset(allowed)
    outcomes.to_csv(out / "market_component_outcomes.csv.gz", index=False,
                    compression={"method": "gzip", "mtime": 0})
    return rows, {"weather18": core, "weather18_fixed28": core + extra}, sha(basket_path)


def regressor(family):
    if family == "histgb":
        return HistGradientBoostingRegressor(
            loss="squared_error", learning_rate=.06, max_iter=120, max_leaf_nodes=15,
            min_samples_leaf=35, l2_regularization=2., early_stopping=False, random_state=3017,
        )
    if family == "extra_trees":
        return make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                             ExtraTreesRegressor(n_estimators=80, max_depth=14, min_samples_leaf=22,
                                                 max_features=.7, random_state=3017, n_jobs=1))
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(), Ridge(alpha=10))


def scores(rows, query, fields, cutoff, design, stage, audit):
    family, inputs = design.split("__", 1)
    all_rows = rows.loc[rows.resolved_at.lt(cutoff)]
    common = all_rows.loc[all_rows.residual_market_log_return.notna()]
    assert common.resolved_at.max() <= all_rows.resolved_at.max() < cutoff <= query[DATE].min()
    assert common.last_prior_volume.lt(common[DATE]).all()
    x, z = common[fields], query[fields]
    full = regressor(family).fit(all_rows[fields], all_rows.log_return).predict(z)
    direct = regressor(family).fit(x, common.log_return).predict(z)
    signal = regressor(family).fit(x, common.market_log_return).predict(z)
    residual = regressor(family).fit(x, common.residual_market_log_return).predict(z)
    summed = signal + residual
    ridge_error = None
    if family == "ridge":
        # With identical weights, inputs and penalty Ridge is linear in its response.
        np.testing.assert_allclose(direct, summed, atol=1e-11, rtol=1e-10)
        ridge_error = float(np.abs(direct - summed).max())
        summed = direct.copy()  # Avoid only floating-point tie differences at the alert cutoff.
    audit.append(dict(
        design=design, model=family, inputs=inputs, stage=stage, cutoff=cutoff,
        all_training_n=len(all_rows), common_training_n=len(common),
        last_all_train=all_rows.resolved_at.max(), last_common_train=common.resolved_at.max(),
        first_issued=query[DATE].min(), ridge_identity_max_error=ridge_error,
    ))
    return query[KEYS + TARGETS + ["log_return", "market_log_return", "residual_market_log_return"]].assign(
        direct_all=full, direct_common=direct, sum_components=summed, half_residual=signal + .5 * residual,
        basket_only=signal, predicted_market=signal, predicted_residual=residual,
    )


def errors(view):
    price = view.origin_price * np.exp(view.score)
    native = (view.score >= LOG_TARGET).to_numpy()
    native_metrics = stats(view, native)
    return dict(
        price_mae_won=float(np.mean(np.abs(price - view.actual_price))),
        log_return_mae=float(np.abs(view.log_return - view.score).mean()),
        natural_price_alerts=native_metrics["alerts"], natural_price_tp=native_metrics["tp"],
        natural_price_fp=native_metrics["fp"], natural_price_episodes=native_metrics["detected_episodes"],
    )


def screen(rows, validation, fields, audit, out):
    metrics = []
    for cutoff, end in zip(FOLDS[:-1], FOLDS[1:], strict=True):
        query = validation.loc[validation[DATE].ge(cutoff) & validation[DATE].lt(end)]
        for name, x in fields.items():
            view = scores(rows, query, x, cutoff, name, "validation", audit)
            for arm in ARMS:
                score = view[KEYS + TARGETS + ["log_return", arm]].rename(columns={arm: "score"})
                metrics.append(dict(
                    design=name, method=arm, fold=cutoff, **stats(score, top_budget(score)), **errors(score),
                ))
        print(f"Market price decomposition validated {cutoff.date()} ({len(query)} common rows).", flush=True)
    details = pd.DataFrame(metrics)
    selection = details.groupby(["design", "method"], as_index=False).agg(
        hits=("tp", "sum"), alerts=("alerts", "sum"), mean_macro_ap=("macro_crop_ap", "mean"),
        mean_price_mae=("price_mae_won", "mean"),
    )
    selection = selection.sort_values(["design", "hits", "mean_macro_ap", "method"],
                                      ascending=[True, False, False, True])
    picks = selection.groupby("design", sort=False).method.first().to_dict()
    selection["selected"] = selection.method.eq(selection.design.map(picks))
    selection.to_csv(out / "validation_selection.csv", index=False)
    details.to_csv(out / "validation_fold_metrics.csv", index=False)
    return picks


def component_audit(data, out):
    stats_rows = []
    for sample, group in data.groupby("sample"):
        for crop, rows in (("all", group), *group.groupby("item")):
            common = rows.loc[rows.residual_market_log_return.notna()]
            official = common.spike_label.eq(1)
            breadth = common.market_log_return.ge(LOG_TARGET)
            mix = common.residual_market_log_return
            matrix = common[["market_log_return", "residual_market_log_return"]].cov()
            stats_rows.append(dict(
                sample=sample, item=crop, row_n=len(rows), sum_components_observed=len(common),
                all_official_spikes=int(rows.spike_label.sum()),
                matched_official_spikes=int(official.sum()), matched_basket_spikes=int(breadth.sum()),
                both_spikes=int((official & breadth).sum()), national_only_spikes=int((official & ~breadth).sum()),
                basket_only_spikes=int((~official & breadth).sum()), matched_median_abs_gap=float(mix.abs().median()),
                var_national=float(common.log_return.var()), var_basket=float(matrix.iloc[0, 0]),
                var_gap=float(matrix.iloc[1, 1]), twice_cov=float(2 * matrix.iloc[1, 0]),
            ))
    pd.DataFrame(stats_rows).to_csv(out / "observed_component_summary.csv", index=False)


def test_eval(rows, validation, test, fields, selected, audit, out):
    quota = (validation.groupby("item").size() // 10).to_dict()
    assert sum(quota.values()) == 116
    matrices, diagnostics, pairs, forecast_rows = [], [], [], []
    for name, x in fields.items():
        calibration = scores(rows, validation, x, FOLDS[0], name, "calibration", audit)
        test_scores = scores(rows, test, x, FOLDS[-1], name, "test", audit)
        diagnostics.append(test_scores.assign(design=name))
        views = {}
        for arm in ARMS:
            table = test_scores[KEYS + TARGETS + ["log_return", arm]].rename(columns={arm: "score"})
            table = table.sort_values(KEYS, ignore_index=True)
            cutoff = {crop: order_stat_cutoff(group.loc[group.spike_label.eq(0), arm].to_numpy(), 90)
                      for crop, group in calibration.groupby("item")}
            table["fixed_2025"] = table.score.ge(table.item.map(cutoff))
            table["equal_116"] = top_budget(table, quota)
            table["forecast_price"] = table.origin_price * np.exp(table.score)
            for policy in ("fixed_2025", "equal_116"):
                matrices.append(dict(
                    design=name, method=arm, policy=policy, selected_2025=selected[name] == arm,
                    **stats(table, table[policy].to_numpy()), **errors(table),
                ))
            views[arm] = table
            forecast_rows.append(table.assign(design=name, method=arm))
        for reference in ("direct_all", "direct_common"):
            old = views[reference]
            weights, blocks = resample_weights(old, DRAWS)
            inds = old.groupby("item").indices
            for arm in ARMS:
                if arm == reference:
                    continue
                new = views[arm]
                match = []
                for crop, ix in inds.items():
                    cutoff = quota[crop]
                    r0 = bootstrap_budget(old, ix, [cutoff], weights)[cutoff][1]
                    r1 = bootstrap_budget(new, ix, [cutoff], weights)[cutoff][1]
                    match.append(r1 - r0)
                paired_tp = np.sum(match, axis=0)
                for policy in ("fixed_2025", "equal_116"):
                    a, b = first_hits(old, policy), first_hits(new, policy)
                    same = a.index.intersection(b.index)
                    timing = b.loc[same] - a.loc[same]
                    gained, lost = b.index.difference(a.index), a.index.difference(b.index)
                    if policy == "equal_116":
                        tps, fps = paired_tp, -paired_tp
                    else:
                        decision = new[policy].to_numpy(int) - old[policy].to_numpy(int)
                        positive = old.spike_label.to_numpy(bool)
                        tps, fps = weights @ (decision * positive), weights @ (decision * ~positive)
                    lo_hit, hi_hit = np.quantile(tps, [.025, .975])
                    lo_false, hi_false = np.quantile(fps, [.025, .975])
                    pairs.append(dict(
                        design=name, method=arm, comparator=reference, policy=policy, retained=len(same),
                        gained=len(gained), lost=len(lost), earlier=int((timing < pd.Timedelta(0)).sum()),
                        later=int((timing > pd.Timedelta(0)).sum()), blocks=blocks, tp_delta_lo=lo_hit,
                        tp_delta_hi=hi_hit, fp_delta_lo=lo_false, fp_delta_hi=hi_false,
                    ))
    metrics = pd.DataFrame(matrices)
    metrics.to_csv(out / "test_metrics.csv", index=False)
    pd.DataFrame(pairs).to_csv(out / "test_paired_episodes.csv", index=False)
    pd.concat(diagnostics, ignore_index=True).to_csv(out / "test_component_predictions.csv", index=False)
    pd.concat(forecast_rows, ignore_index=True).to_csv(out / "test_forecasts.csv", index=False)
    print(metrics.loc[metrics.policy.eq("equal_116"),
                      ["design", "method", "selected_2025", "price_mae_won", "ap", "tp", "fp",
                       "detected_episodes"]].to_string(index=False))


def historical_eval(rows, source, fields, out):
    panels = {year: historical_cohort(rows, source, year) for year in range(2021, 2025)}
    panels[2025] = held(rows, "validation")
    audits, frozen, rankings, changes = [], [], [], []
    previous = {}
    for year, panel in panels.items():
        cutoff = pd.Timestamp(year, 1, 1)
        starts = pd.date_range(f"{year}-01-01", f"{year+1}-01-01", freq="QS")
        for design, replacement in HISTORICAL_ARMS.items():
            view = scores(rows, panel, fields[design], cutoff, design, "historical_annual", audits)
            arms = ("direct_all", "direct_common", replacement)
            if design in previous:
                before = previous[design]
                assert before.resolved_at.max() < cutoff
                hit_dates = {}
                for method in arms:
                    thresholds = {crop: order_stat_cutoff(grp.loc[grp.spike_label.eq(0), method].to_numpy(), 90)
                                  for crop, grp in before.groupby("item")}
                    current = view[KEYS + TARGETS + ["log_return", method]].rename(columns={method: "score"})
                    alert = current.score.ge(current.item.map(thresholds)).to_numpy()
                    frozen.append(dict(
                        year=year, design=design, method=method, **stats(current, alert), **errors(current),
                    ))
                    hit_dates[method] = first_hits(current.assign(emitted=alert), "emitted")
                before_hits, after_hits = hit_dates["direct_common"], hit_dates[replacement]
                both = before_hits.index.intersection(after_hits.index)
                shifted = after_hits.loc[both] - before_hits.loc[both]
                changes.append(dict(year=year, design=design, frozen_method=replacement, retained=len(both),
                                    lost=len(before_hits.index.difference(after_hits.index)),
                                    gained=len(after_hits.index.difference(before_hits.index)),
                                    earlier=int((shifted < pd.Timedelta(0)).sum()),
                                    later=int((shifted > pd.Timedelta(0)).sum())))
            previous[design] = view
            if year in (2021, 2025):
                continue
            for start, stop in zip(starts[:-1], starts[1:], strict=True):
                condition = panel[DATE].ge(start) & panel[DATE].lt(stop)
                if start == cutoff:
                    frame = view.loc[view[DATE].ge(start) & view[DATE].lt(stop)]
                else:
                    frame = scores(rows, panel.loc[condition], fields[design], start, design, "historical_quarter", audits)
                for method in arms:
                    ranked = frame[KEYS + TARGETS + ["log_return", method]].rename(columns={method: "score"})
                    rankings.append(dict(year=year, design=design, method=method, fold=start,
                                         **stats(ranked, top_budget(ranked)), **errors(ranked)))
        print(f"Historical component forecast replayed {year}.", flush=True)
    historical = pd.DataFrame(rankings)
    summary = historical.groupby(["year", "design", "method"], as_index=False).agg(
        tp=("tp", "sum"), fp=("fp", "sum"), alerts=("alerts", "sum"), mean_price_mae=("price_mae_won", "mean"),
    )
    pd.DataFrame(frozen).to_csv(out / "historical_fixed_alerts.csv", index=False)
    pd.DataFrame(changes).to_csv(out / "historical_fixed_episode_changes.csv", index=False)
    historical.to_csv(out / "historical_quarter_metrics.csv", index=False)
    summary.to_csv(out / "historical_budget_summary.csv", index=False)
    pd.DataFrame(audits).to_csv(out / "historical_model_cutoff_audit.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--historical-only", action="store_true")
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    national, weather, manifest = load_panel()
    rows, inputs, basket_sha = load_training(national, weather, manifest, out)
    fields = {f"{model}__{design}": inputs[design] for model in FAMILIES for design in DESIGNS}
    if args.historical_only:
        prior = json.loads((OUT / "protocol_before_test.json").read_text(encoding="utf-8"))["selected"]
        assert all(method == prior[design] for design, method in HISTORICAL_ARMS.items())
        with threadpool_limits(limits=2):
            historical_eval(rows, national, fields, out)
        return
    validation = held(rows, "validation")
    audit = []
    protocol = dict(
        national_source=manifest["sha256"], prior_basket_predictors=basket_sha, cohort="unchanged fv2 exact t+7",
        decomposition="R_N = R_same_market + (R_N - R_same_market); the same t−1 weights on both endpoints",
        common_labels="same markets actual positive quote at issue and target, at least ten and 80% prior volume weight",
        test_prediction="future common basket eligibility is not an input and does not affect predictions or decisions",
        methodology=ARMS, input_designs=fields,
        choice="2025 by equal 10% crop/quarter alert total exact hits, then mean per-crop AP and id",
    )
    json_write(out / "design.json", protocol)
    with threadpool_limits(limits=2):
        selected = screen(rows, validation, fields, audit, out)
        json_write(out / "protocol_before_test.json", dict(**protocol, selected=selected))
        test = held(rows, "test")
        test_eval(rows, validation, test, fields, selected, audit, out)
    component_audit(pd.concat([validation.assign(sample="validation"), test.assign(sample="test")]), out)
    pd.DataFrame(audit).to_csv(out / "model_cutoff_audit.csv", index=False)


if __name__ == "__main__":
    main()
