"""Measure how observed price signals change when each wholesale market is omitted in turn."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from fv2_next_adjacency_history import historical_cohort
from fv2_next_causal_analogs import frozen_weather_reference
from fv2_next_fixed_basket_features import (
    LAGS, MIN_COVERAGE, MIN_MARKETS, OUT as BASKET, fit, select, source_market, test_eval,
)
from fv2_next_weather_preprocess import (
    DATE, ROOT, held, json_write, load_panel, sha, stats, top_budget,
)

OUT = ROOT / "model_results/fv2_next_market_leave_one_out"
SPAN = 28
METHODS = ("base", "coverage28", "fixed28", "national_omissions", "common_omissions",
           "both_omission_types", "basket_plus_omissions")


def safe_log_ratio(a, b):
    valid = (a > 0) & (b > 0)
    ratio = np.divide(a, b, out=np.full(np.broadcast_shapes(a.shape, b.shape), np.nan), where=valid)
    return np.log(ratio)


def influence_summary(base_move, moves):
    exists = np.isfinite(moves)
    n = exists.sum(axis=1)
    lower = np.where(exists, moves, np.inf).min(axis=1)
    upper = np.where(exists, moves, -np.inf).max(axis=1)
    lower[n == 0], upper[n == 0] = np.nan, np.nan
    return {
        "candidate_count": np.where(n > 0, n, np.nan),
        "outside_range": upper - lower,
        "largest_upward": np.maximum(base_move - lower, 0),
        "largest_downward": np.maximum(upper - base_move, 0),
    }


def raw_national_prices(summary, raw, out):
    panels, check = [], []
    for crop, item in summary.groupby("item"):
        days = pd.DatetimeIndex(item[DATE])
        market = raw.loc[raw.item.eq(crop)]
        q = market.pivot(index=DATE, columns="market_code", values="kg").reindex(days).fillna(0)
        a = market.pivot(index=DATE, columns="market_code", values="won").reindex(index=days, columns=q.columns).fillna(0)
        visible = (q > 0) & (a > 0)
        total_q, total_a = q.sum(axis=1), a.sum(axis=1)
        official = total_a / total_q
        np.testing.assert_allclose(official.to_numpy(), item.origin_price.to_numpy(), rtol=1e-12)
        rest_q = (total_q.to_numpy()[:, None] - q.to_numpy())
        rest_a = (total_a.to_numpy()[:, None] - a.to_numpy())
        rest_share = rest_q / total_q.to_numpy()[:, None]
        policy = (rest_share >= .20) & visible.to_numpy()
        dropped = safe_log_ratio(rest_a, rest_q)
        dropped[~policy] = np.nan
        price_log = np.log(official.to_numpy())
        result = pd.DataFrame(dict(item=crop, **{DATE: days}))
        for name, values in influence_summary(price_log, dropped).items():
            result[f"national_level_{name}"] = values
        for lag in LAGS:
            new = dropped[lag:] - dropped[:-lag]
            base = price_log[lag:] - price_log[:-lag]
            for name, values in influence_summary(base, new).items():
                output = np.full(len(days), np.nan)
                output[lag:] = values
                result[f"national_{lag}_{name}"] = output
        # Audit omitted aggregates independently on a reproducible spread of dates.
        for i in range(91, len(days), 149):
            k = int(np.nanargmax(q.iloc[i]))
            explicit = market.loc[market[DATE].eq(days[i]) & market.market_code.ne(q.columns[k])]
            rebuilt = explicit.won.sum() / explicit.kg.sum() if explicit.kg.sum() > 0 else np.nan
            if policy[i, k]:
                assert np.isclose(rebuilt, np.exp(dropped[i, k]), rtol=1e-12)
            check.append(dict(item=crop, date=days[i], kind="national", market=q.columns[k],
                              reconstructed_price=rebuilt, verified=bool(policy[i, k])))
        panels.append(result)
    pd.DataFrame(check).to_csv(out / "national_market_exclusion_audit.csv", index=False)
    return pd.concat(panels, ignore_index=True)


def common_prices(summary, positive, out):
    result, audit = [], []
    for crop, frame in summary.groupby("item"):
        dates = pd.DatetimeIndex(frame[DATE])
        one = positive.loc[positive.item.eq(crop)]
        p = one.pivot(index=DATE, columns="market_code", values="price").reindex(dates)
        q = one.pivot(index=DATE, columns="market_code", values="positive_kg").reindex(index=dates, columns=p.columns)
        past_weight = q.fillna(0).shift().rolling(SPAN, min_periods=int(np.ceil(.8 * SPAN))).sum()
        normalized = past_weight.div(past_weight.sum(axis=1, min_count=1), axis=0)
        wide = pd.DataFrame(dict(item=crop, **{DATE: dates}))
        for lag in LAGS:
            p0 = p.shift(lag)
            shared = p.notna() & p0.notna() & normalized.gt(0)
            w = normalized.where(shared)
            matched_count = shared.sum(axis=1)
            coverage = w.sum(axis=1, min_count=1)
            use = matched_count.ge(MIN_MARKETS) & coverage.ge(MIN_COVERAGE)
            here, before = (p * w).fillna(0), (p0 * w).fillna(0)
            a, b = here.sum(axis=1).to_numpy(), before.sum(axis=1).to_numpy()
            full = safe_log_ratio(a, b)
            all_except = safe_log_ratio(a[:, None] - here.to_numpy(), b[:, None] - before.to_numpy())
            enough_weight = coverage.to_numpy()[:, None] - w.to_numpy() >= .20
            permissible = shared.to_numpy() & use.to_numpy()[:, None] & enough_weight
            all_except[~permissible] = np.nan
            for field, value in influence_summary(full, all_except).items():
                wide[f"common_{lag}_{field}"] = value
            for j in np.flatnonzero(use.to_numpy())[::139]:
                k = w.iloc[j].argmax()
                if permissible[j, k]:
                    omitted = w.columns != w.columns[k]
                    direct = np.log(here.iloc[j, omitted].sum() / before.iloc[j, omitted].sum())
                    assert np.isclose(direct, all_except[j, k], rtol=1e-12, atol=1e-12)
                    audit.append(dict(item=crop, date=dates[j], excluded_market=w.columns[k], lag=lag,
                                      previous_price_date=dates[j - lag], latest_weight_date=dates[j - 1],
                                      exact_log_change=direct, equivalent_log_change=all_except[j, k]))
        result.append(wide)
    pd.DataFrame(audit).to_csv(out / "common_market_exclusion_audit.csv", index=False)
    return pd.concat(result, ignore_index=True)


def input_panel(source, weather, manifest, out):
    totals, raw, valid, reconciled = source_market(source, manifest, out)
    assert reconciled.reconciled.all()
    national = raw_national_prices(totals, raw, out)
    common = common_prices(totals, valid, out)
    rows, base = frozen_weather_reference(source, weather)
    input_path = BASKET / "causal_basket_features.csv.gz"
    basket = pd.read_csv(input_path, parse_dates=[DATE], float_precision="round_trip")
    other = json.loads((BASKET / "design.json").read_text(encoding="utf-8"))["candidate_fields"]
    included = [name for name in other["fixed28"] if name not in base]
    rows = rows.merge(basket[["item", DATE, *included]], on=["item", DATE], validate="one_to_one")
    rows = rows.merge(national, on=["item", DATE], validate="one_to_one")
    rows = rows.merge(common, on=["item", DATE], validate="one_to_one")
    nc = [name for name in national if name.startswith("national_")]
    mc = [name for name in common if name.startswith("common_")]
    coverage = other["coverage28"]
    designs = {
        "base": base, "coverage28": coverage, "fixed28": other["fixed28"],
        "national_omissions": coverage + nc, "common_omissions": coverage + mc,
        "both_omission_types": coverage + nc + mc, "basket_plus_omissions": other["fixed28"] + mc,
    }
    assert tuple(designs) == METHODS
    all_fields = list(dict.fromkeys(sum(designs.values(), [])))
    assert not np.isinf(rows[all_fields]).any().any()
    rows[["item", DATE, *nc, *mc]].to_csv(out / "market_exclusion_features.csv.gz", index=False,
                                          compression={"method": "gzip", "mtime": 0})
    return rows, designs, sha(input_path)


def history(rows, source, designs, selected, out):
    records = []
    for year in (2022, 2023, 2024):
        cohort = historical_cohort(rows, source, year)
        calendar = pd.date_range(f"{year}-01-01", f"{year+1}-01-01", freq="QS")
        for start, stop in zip(calendar[:-1], calendar[1:], strict=True):
            past = rows.loc[rows.resolved_at.lt(start)]
            period = cohort.loc[cohort[DATE].ge(start) & cohort[DATE].lt(stop)]
            for model, chosen in selected.items():
                for method in dict.fromkeys(("base", "fixed28", chosen, "common_omissions")):
                    view = fit(model, past, period, start, designs[method])
                    records.append(dict(
                        year=year, fold=start, inputs=method, model=model, last_train_label=past.resolved_at.max(),
                        **stats(view, top_budget(view)),
                    ))
        print(f"Market influence checked on {year}.", flush=True)
    months = pd.DataFrame(records)
    years = months.groupby(["year", "model", "inputs"], as_index=False).agg(
        tp=("tp", "sum"), fp=("fp", "sum"), alerts=("alerts", "sum"), mean_macro_ap=("macro_crop_ap", "mean"),
    )
    months.to_csv(out / "historical_quarter_metrics.csv", index=False)
    years.to_csv(out / "historical_stability.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    source, weather, manifest = load_panel()
    rows, designs, basket_sha = input_panel(source, weather, manifest, out)
    validation = held(rows, "validation")
    protocol = dict(
        national_source_sha256=manifest["sha256"], lag_weight_input_sha256=basket_sha,
        labels="exact national observed t+7 price at least 20% higher than t, frozen fv2",
        national_omission="deduct same one market from signed national amount and volume on each observed date",
        common_omission="deduct each one market from causal past-volume-weighted matched-market ratio on t and prior dates",
        common_data_requirement="at least 10 matched markets with 80% past weight; after omission retain 20% past weight",
        features=designs, validation_rule="2025 crop/quarter fixed 10% budget, most true alerts then macro AP",
    )
    json_write(out / "design.json", protocol)
    with threadpool_limits(limits=2):
        selected = select(rows, validation, designs, out, eligible=METHODS)
        json_write(out / "protocol_before_test.json", {**protocol, "selected": selected})
        test = held(rows, "test")
        test_eval(rows, validation, test, designs, selected, out)
        history(rows, source, designs, selected, out)


if __name__ == "__main__":
    main()
