"""Compare past-fitted wholesale-market price factors against simpler market summaries."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

from fv2_next_adjacency_history import historical_cohort
from fv2_next_causal_analogs import frozen_weather_reference
from fv2_next_fixed_basket_features import OUT as BASKET, fit, select, source_market, test_eval
from fv2_next_seasonal_market import BREADTH, COVERAGE, MIX, W, market_features
from fv2_next_weather_preprocess import DATE, ROOT, held, json_write, load_panel, sha, stats, top_budget

OUT = ROOT / "model_results/fv2_next_market_price_factors"
LAGS = (1, 3, 7)
STAGES = ("expanding", "recent_two_years")
VINTAGES = [pd.Timestamp("2016-07-01"), *pd.date_range("2017-01-01", "2027-01-01", freq="YS")]
FEATURES = ("observed_n", "weighted_available", "equal_return", "cross_dispersion", "positive_share",
            "pc1_only", "pc1_with_later", "secondary_strength", "typical_disturbance")
MODEL_ARMS = ("base", "fixed28", "market_breadth_mix", "equal_market", "pc1_expanding",
              "pc123_expanding", "pc1_recent", "pc123_recent")


def standardize(history, current):
    median = np.nanmedian(history, axis=0)
    q1, q3 = np.nanquantile(history, [.25, .75], axis=0)
    denominator = np.maximum(q3 - q1, .025)
    return tuple(np.clip((x - median) / denominator, -8., 8.) for x in (history, current))


def projection(now, loadings, means, n_components):
    selected = loadings[:, :n_components]
    mask = np.isfinite(now)
    centered = np.where(mask, now - means, 0.)
    gram = np.einsum("tm,mj,mk->tjk", mask.astype(float), selected, selected)
    rhs = centered @ selected
    value = np.linalg.solve(gram + .10 * np.eye(n_components), rhs[..., None]).squeeze(-1)
    # Validated against the normal equations under each row's actual market mask.
    np.testing.assert_allclose((gram @ value[..., None]).squeeze(-1) + .10 * value, rhs, atol=1e-9)
    return value


def derive(prices, crop, span, out_audit, out_loadings):
    market = prices.to_numpy()
    earlier = prices.shift(span).to_numpy()
    observed_raw = np.log(market / earlier)
    dates = prices.index
    output = {}
    market_ids = prices.columns.to_numpy()
    for vintage_label in STAGES:
        computed = np.full((len(prices), len(FEATURES)), np.nan)
        for cutoff, stop in zip(VINTAGES[:-1], VINTAGES[1:], strict=True):
            is_history = dates < cutoff
            if vintage_label == "recent_two_years":
                is_history &= dates >= cutoff - pd.DateOffset(years=2)
            is_current = (dates >= cutoff) & (dates < stop)
            if not is_current.any():
                continue
            source_dates = dates[is_history]
            assert source_dates.max() < dates[is_current].min()
            past = observed_raw[is_history]
            now = observed_raw[is_current]
            active = np.isfinite(past).mean(axis=0) >= .55
            assert len(past) >= 100 and active.sum() >= 10
            raw_now = now[:, active]
            past, now = standardize(past[:, active], raw_now)
            pca = PCA(n_components=3, svd_solver="full")
            pca.fit(np.where(np.isfinite(past), past, 0.))
            loadings = pca.components_.T.copy()
            if loadings[:, 0].sum() < 0:
                loadings[:, 0] *= -1
            observed = np.isfinite(now)
            count = observed.sum(axis=1)
            measured = count >= 10
            only_one = projection(now, loadings, pca.mean_, 1)
            all_three = projection(now, loadings, pca.mean_, 3)
            recovered = all_three @ loadings.T + pca.mean_
            residual = np.where(observed, np.abs(now - recovered), np.nan)
            fixed_now = np.where(observed, now, 0.)
            equal = np.divide(fixed_now.sum(axis=1), count, out=np.full(len(now), np.nan), where=measured)
            q1, q3 = np.nanquantile(now[measured], [.25, .75], axis=1)
            dispersion = np.full(len(now), np.nan)
            dispersion[measured] = q3 - q1
            central_residual = np.full(len(now), np.nan)
            central_residual[measured] = np.nanmedian(residual[measured], axis=1)
            common_mass = observed @ (loadings[:, 0] ** 2)
            sign = np.divide((raw_now > 0).sum(axis=1), count, out=np.full(len(now), np.nan), where=measured)
            computed[is_current] = np.column_stack([
                count, common_mass, equal, dispersion, sign, np.where(measured, only_one[:, 0], np.nan),
                np.where(measured, all_three[:, 0], np.nan),
                np.where(measured, np.linalg.norm(all_three[:, 1:], axis=1), np.nan), central_residual,
            ])
            out_audit.append(dict(
                item=crop, lag=span, vintage=vintage_label, cutoff=cutoff, first_history=source_dates.min(),
                last_history=source_dates.max(), first_application=dates[is_current].min(), n_history=len(past),
                n_scored=int(measured.sum()), n_rows=len(now), n_market_loaded=int(active.sum()),
                first_pc_variance_fraction=pca.explained_variance_ratio_[0],
                three_pc_variance_fraction=pca.explained_variance_ratio_.sum(),
                first_pc_positive_loadings=int((loadings[:, 0] > 0).sum()),
            ))
            for market_id, pcs in zip(market_ids[active], loadings, strict=True):
                out_loadings.append(dict(
                    item=crop, lag=span, vintage=vintage_label, cutoff=cutoff, market_code=market_id,
                    pc1=pcs[0], pc2=pcs[1], pc3=pcs[2],
                ))
        output.update({f"{vintage_label}_{name}_{span}": computed[:, index] for index, name in enumerate(FEATURES)})
    return output


def factor_panel(source, market, out):
    rows, audits, loadings = [], [], []
    for crop, base in source.groupby("item"):
        subset = market.loc[market.item.eq(crop)]
        prices = subset.pivot(index=DATE, columns="market_code", values="price").reindex(base[DATE])
        prices.index = pd.DatetimeIndex(prices.index)
        values = {}
        for span in LAGS:
            values.update(derive(prices, crop, span, audits, loadings))
        rows.append(pd.DataFrame(dict(item=crop, **{DATE: base[DATE].to_numpy(), **values})))
    pd.DataFrame(audits).to_csv(out / "factor_vintage_audit.csv", index=False)
    pd.DataFrame(loadings).to_csv(out / "market_loadings.csv", index=False)
    frame = pd.concat(rows, ignore_index=True)
    frame.to_csv(out / "market_factors.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    return frame


def inputs(source, weather, manifest, out):
    signed_national, market, usable, recheck = source_market(source, manifest, out)
    assert recheck.reconciled.all()
    factor_rows = factor_panel(source, usable, out)
    old_market, _ = market_features(signed_national, market)
    rows, base = frozen_weather_reference(source, weather)
    rows = rows.merge(factor_rows, on=["item", DATE], validate="one_to_one")
    rows = rows.merge(old_market, on=["item", DATE], validate="one_to_one")
    basket_path = BASKET / "causal_basket_features.csv.gz"
    basket = pd.read_csv(basket_path, parse_dates=[DATE], float_precision="round_trip")
    old_design = json.loads((BASKET / "design.json").read_text(encoding="utf-8"))["candidate_fields"]["fixed28"]
    basket_fields = [name for name in old_design if name not in base]
    rows = rows.merge(basket[["item", DATE, *basket_fields]], on=["item", DATE], validate="one_to_one")
    old_market_input = [f"{key}_{span}" for key in (*COVERAGE, *BREADTH, *MIX) for span in W]
    old_market_input += ["market_hhi", "market_highest_share", "market_active"]
    avail = [f"expanding_observed_n_{lag}" for lag in LAGS]
    design = {"base": base, "fixed28": old_design, "market_breadth_mix": base + old_market_input,
              "equal_market": base + avail + [f"expanding_{name}_{lag}" for lag in LAGS
                                              for name in ("equal_return", "cross_dispersion", "positive_share")]}
    for label, stage in (("expanding", "expanding"), ("recent", "recent_two_years")):
        common = [f"{stage}_{name}_{lag}" for lag in LAGS for name in
                  ("weighted_available", "cross_dispersion", "positive_share")]
        design[f"pc1_{label}"] = base + avail + common + [f"{stage}_pc1_only_{lag}" for lag in LAGS]
        more = ("pc1_with_later", "secondary_strength", "typical_disturbance")
        design[f"pc123_{label}"] = base + avail + common + [f"{stage}_{name}_{lag}" for lag in LAGS for name in more]
    assert tuple(design) == MODEL_ARMS
    return rows, design, sha(basket_path)


def historical(rows, source, design, selected, out):
    results = []
    for year in (2022, 2023, 2024):
        cohort = historical_cohort(rows, source, year)
        starts = pd.date_range(f"{year}-01-01", f"{year+1}-01-01", freq="QS")
        for start, end in zip(starts[:-1], starts[1:], strict=True):
            train = rows.loc[rows.resolved_at.lt(start)]
            test = cohort.loc[cohort[DATE].between(start, end, inclusive="left")]
            for model, selection in selected.items():
                for arm in dict.fromkeys(("base", "fixed28", "equal_market", selection)):
                    scores = fit(model, train, test, start, design[arm])
                    results.append(dict(
                        year=year, fold=start, model=model, inputs=arm, latest_train_label=train.resolved_at.max(),
                        **stats(scores, top_budget(scores)),
                    ))
        print(f"Historical market factor comparison for {year}.", flush=True)
    pd.DataFrame(results).to_csv(out / "historical_quarter_metrics.csv", index=False)


def paired_attribution(rows, validation, test, design, selected, out):
    """Swap out only the recent-window PC1 signal while keeping its available-market summaries."""
    original = design["pc1_recent"]
    equal = [field.replace("_pc1_only_", "_equal_return_") for field in original]
    no_level_signal = [field for field in original if "_pc1_only_" not in field]
    common = {"base": original, "equal_replacement": equal, "without_average_signal": no_level_signal}
    destination = out / "matched_signal_attribution"
    destination.mkdir(exist_ok=True)
    json_write(destination / "definition.json", dict(
        statement="base in this table is the recent two-year first principal component model; "
                  "in the two controls, only the first-PC score is replaced or dropped",
        historical_primary_selection=selected, predictors=common,
    ))
    test_eval(rows, validation, test, common, {name: "base" for name in selected}, destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--attribution-only", action="store_true")
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    source, weather, manifest = load_panel()
    with threadpool_limits(limits=2):
        rows, design, basket_sha = inputs(source, weather, manifest, out)
        validation = held(rows, "validation")
        if args.attribution_only:
            selected = json.loads((OUT / "protocol_before_test.json").read_text(encoding="utf-8"))["selected"]
            paired_attribution(rows, validation, held(rows, "test"), design, selected, out)
            return
        methodology = dict(
            national_sha256=manifest["sha256"], fixed_basket_sha256=basket_sha,
            target="frozen national price at exact date t+7, at least 20% above issue",
            market_features="market-by-market log returns over prior 1, 3, 7 trading observations",
            refits="annual expanding and trailing two years; loadings and robust centering strictly prior to issue",
            past_availability="eligible market has observed returns on at least 55 percent of fit dates; "
                              "at least ten observed markets for projection on any day",
            projection="past PCA with median standardized missing set to zero in fit; constrained regularized OLS "
                       "on observed markets for projection; choose the PC1 sign with positive sum of loadings",
            settings=design, selection="2025 crop-quarter fixed 10% quota, most exact hits then mean macro AP",
        )
        json_write(out / "design.json", methodology)
        selected = select(rows, validation, design, out, eligible=MODEL_ARMS)
        json_write(out / "protocol_before_test.json", {**methodology, "selected": selected})
        test = held(rows, "test")
        test_eval(rows, validation, test, design, selected, out)
        historical(rows, source, design, selected, out)
        paired_attribution(rows, validation, test, design, selected, out)


if __name__ == "__main__":
    main()
