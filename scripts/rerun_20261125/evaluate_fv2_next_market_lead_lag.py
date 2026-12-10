"""Compare past-fitted directed market lag signals with matched non-network controls."""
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
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from build_exact7_price_diff_panel import PRICE, load_diff_panel
from evaluate_exact7_matched_alert_budget import BLOCK_DAYS, DRAWS, resample_weights
from evaluate_fv2_next_distribution_rank import FOLDS, summarize as base_metrics
from fv2_next_boosting_families import dataset, history
from fv2_next_crop_budget import difference
from fv2_next_fixed_basket_features import source_market
from fv2_next_regime_gated import ARCHIVE, BENCHMARK, COLUMNS, DATE, ROOT, attach, incumbent_scores, read_spine
from fv2_next_score_ensemble import fixed_count, hash_file, threshold_alert, validation_thresholds, weighted_metrics

OUT = ROOT / "model_results/fv2_next_market_lead_lag"
VINTAGES = [pd.Timestamp("2016-07-01"), *pd.date_range("2017-01-01", "2027-01-01", freq="YS")]
LAG_COUNT = 3
MIN_MARKETS = 6
MIN_PAIRS = 60
CONFIDENCE_N = 180
MAX_GAP = 3
MAX_PEERS = 4
SEED = 3017
ARMS = ("base", "own", "equal", "symmetric", "shuffled", "directed")
MODELS = ("logistic", "histgb")
FEATURE_NAMES = ("mean", "weighted", "positive_share", "weighted_positive_share", "dispersion", "n_valid")
REFERENCES = ("https://onlinelibrary.wiley.com/doi/10.2307/1241654",
              "https://projecteuclid.org/journals/annals-of-statistics/volume-45/issue-3/Network-vector-autoregression/10.1214/16-AOS1476.full")


def ratio(numerator, denominator, enough=None):
    good = denominator > 0 if enough is None else enough & (denominator > 0)
    return np.divide(numerator, denominator, out=np.full(np.broadcast_shapes(
        np.shape(numerator), np.shape(denominator)), np.nan), where=good)


def raw_changes(price):
    now = price.to_numpy()
    earlier = np.full_like(now, np.nan)
    gap = np.full_like(now, np.nan)
    for k in range(MAX_GAP, 0, -1):
        available = price.shift(k).to_numpy()
        known = np.isfinite(available) & np.isfinite(now)
        earlier[known] = available[known]
        gap[known] = k
    changes = np.log(now / earlier) / gap
    observed = np.isfinite(changes)
    n = observed.sum(axis=1)
    common = ratio(np.nansum(changes, axis=1), n, n >= MIN_MARKETS)
    excess = changes - common[:, None]
    return excess, common, gap


def shift_stack(values, start):
    idx = np.arange(len(values))
    expanded = values[np.maximum(idx[:, None] - (np.arange(LAG_COUNT) + start), 0)].copy()
    expanded[idx[:, None] < (np.arange(LAG_COUNT) + start)] = np.nan
    return expanded


def calibrate(excess, common, before):
    fit = excess[before]
    active = np.isfinite(fit).sum(axis=0) >= MIN_PAIRS
    center, qlo, qhi = np.nanquantile(fit[:, active], [.5, .25, .75], axis=0)
    scale = np.maximum(qhi - qlo, .015)
    normalized = np.full_like(excess, np.nan)
    normalized[:, active] = ((excess[:, active] - center) / scale).clip(-6., 6.)
    common_center = np.nanmedian(common[before])
    common_scale = max(.015, np.nanquantile(common[before], .75) - np.nanquantile(common[before], .25))
    standard_common = ((common - common_center) / common_scale).clip(-6., 6.)
    return normalized, standard_common, active


def own_model(lagged, lagged_common, values, train):
    size, _, markets = lagged.shape
    models = np.zeros((markets, 1 + 4 * LAG_COUNT))
    lag_known = np.isfinite(lagged)
    common_known = np.isfinite(lagged_common)

    def design(market):
        return np.column_stack([np.ones(size), np.nan_to_num(lagged[:, :, market]),
                                np.nan_to_num(lagged_common), lag_known[:, :, market], common_known])

    for market in range(markets):
        fit = train & np.isfinite(values[:, market]) & lag_known[:, :, market].any(axis=1)
        if fit.sum() < MIN_PAIRS:
            continue
        x, y = design(market)[fit], values[fit, market]
        shrink = np.eye(x.shape[1]) * 18.
        shrink[0, 0] = 0.
        models[market] = np.linalg.solve(x.T @ x + shrink, x.T @ y)

    def predict(lag_sources, common_sources):
        results = np.full((len(lag_sources), markets), np.nan)
        shared = (np.nan_to_num(common_sources), np.isfinite(common_sources))
        for market, coefficient in enumerate(models):
            if not np.any(coefficient):
                continue
            source = lag_sources[:, :, market]
            available = np.isfinite(source)
            x = np.column_stack([np.ones(len(source)), np.nan_to_num(source), shared[0], available, shared[1]])
            results[:, market] = np.where(available.any(axis=1), x @ coefficient, np.nan)
        return results

    return predict


def pair_scores(sources, response):
    # Lagged sources and contemporaneous recipient regression residuals use pairwise observed support.
    has_y = np.isfinite(response).astype(float)
    yy = np.nan_to_num(response)
    scores, pairs = [], []
    for lag in range(LAG_COUNT):
        x = sources[:, lag]
        has_x = np.isfinite(x).astype(float)
        xx = np.nan_to_num(x)
        n = has_x.T @ has_y
        sx, sy = xx.T @ has_y, has_x.T @ yy
        vx = (xx ** 2).T @ has_y - np.divide(sx ** 2, np.maximum(n, 1.))
        vy = has_x.T @ (yy ** 2) - np.divide(sy ** 2, np.maximum(n, 1.))
        cov = xx.T @ yy - sx * sy / np.maximum(n, 1.)
        sd = np.sqrt(np.maximum(vx * vy, 0.))
        value = np.divide(cov, sd, out=np.zeros_like(cov), where=(n >= MIN_PAIRS) & (sd > 1.e-10))
        shrink = np.maximum(value, 0.) * n / (n + CONFIDENCE_N)
        np.fill_diagonal(shrink, 0.)
        scores.append(shrink)
        pairs.append(n)
    return np.asarray(scores), np.asarray(pairs)


def build_graph(strength, equal=False):
    best_lag = strength.argmax(axis=0)
    priority = strength.max(axis=0)
    graph = np.zeros_like(strength)
    for receiver, levels in enumerate(priority.T):
        count = len(levels) if equal else MAX_PEERS
        sources = np.argsort(-levels, kind="stable")[:count]
        graph[best_lag[sources, receiver], sources, receiver] = levels[sources]
    return graph


def projections(sources, graph):
    marked = np.isfinite(sources).astype(float)
    filled = np.nan_to_num(sources)
    evidence = np.einsum("tli,lij->tj", filled, graph, optimize=True)
    available = np.einsum("tli,lij->tj", marked, graph, optimize=True)
    weight = graph.sum(axis=(0, 1))
    return ratio(evidence, available, available >= .25 * weight[None, :])


def summarize_markets(signal, shares, prefix):
    observed = np.isfinite(signal)
    n = observed.sum(axis=1)
    weights = observed * shares
    valid = n >= MIN_MARKETS
    wsum = weights.sum(axis=1)
    vals = np.nan_to_num(signal)
    mean = ratio(vals.sum(axis=1), n, valid)
    dispersion = np.sqrt(np.maximum(ratio(np.square(vals).sum(axis=1), n, valid) - mean**2, 0.))
    numbers = (mean, ratio((vals * weights).sum(axis=1), wsum, valid),
               ratio((vals > 0).sum(axis=1), n, valid),
               ratio(((vals > 0) * weights).sum(axis=1), wsum, valid), dispersion, n)
    return {f"graph_{prefix}_{name}": feature for name, feature in zip(FEATURE_NAMES, numbers, strict=True)}


def feature_set(markets, source_dates, crop, source_index):
    first, last = source_dates.min(), source_dates.max()
    dates = pd.date_range(first, last, freq="D", name=DATE)
    p = markets.pivot(index=DATE, columns="market_code", values="price").reindex(dates)
    q = markets.pivot(index=DATE, columns="market_code", values="positive_kg").reindex_like(p)
    share = q.fillna(0.).rolling(28, min_periods=1).sum().shift(1, fill_value=0.).to_numpy()
    excess, common, gap = raw_changes(p)
    # A future market-price tail must leave historical returns unchanged.
    upto = int(len(p) * .8)
    prefix_excess, prefix_common, _ = raw_changes(p.iloc[:upto])
    np.testing.assert_allclose(prefix_excess, excess[:upto], equal_nan=True)
    np.testing.assert_allclose(prefix_common, common[:upto], equal_nan=True)
    assert p.shape[1] == 32
    output = pd.DataFrame(index=dates)
    audit, edges = [], []
    for vintage, end in zip(VINTAGES[:-1], VINTAGES[1:], strict=True):
        train = dates < vintage
        use = (dates >= vintage) & (dates < end)
        if not use.any():
            continue
        assert dates[train].max() < dates[use].min()
        z, centering, active = calibrate(excess, common, train)
        x_fit, common_fit = shift_stack(z, 1), shift_stack(centering, 1)
        x_use, common_use = shift_stack(z, 0)[use], shift_stack(centering, 0)[use]
        own = own_model(x_fit, common_fit, z, train)
        future_own = own(x_use, common_use)
        residuals = z[train] - own(x_fit[train], common_fit[train])
        strengths, count = pair_scores(x_fit[train], residuals)
        raw_directed = build_graph(strengths)
        active_ids = np.flatnonzero(active)
        permute = np.arange(len(active))
        permute[active_ids] = np.random.default_rng(SEED + source_index).permutation(active_ids)
        symmetric = build_graph((strengths + strengths.transpose(0, 2, 1)) / 2.)
        equal_strength = np.zeros_like(strengths)
        equal_strength[0] = np.outer(active, active)
        np.fill_diagonal(equal_strength[0], 0.)
        graph_types = {
            "directed": raw_directed, "symmetric": symmetric, "equal": build_graph(equal_strength, equal=True),
            "shuffled": raw_directed[:, permute][:, :, permute],
        }
        # A joint row/column permutation preserves both degree distributions and lag counts.
        for axis in (1, 2):
            np.testing.assert_array_equal(np.sort((raw_directed > 0).sum(axis=(0, axis))),
                                          np.sort((graph_types["shuffled"] > 0).sum(axis=(0, axis))))
        ar_features = summarize_markets(future_own, share[use], "own")
        for name, feature in ar_features.items():
            output.loc[dates[use], name] = feature
        audit.append({"item": crop, "vintage": vintage, "type": "own", "last_graph_observation": dates[train].max(),
                      "n_days_past": int(train.sum()), "n_current": int(use.sum()),
                      "usable_market_days": int(np.isfinite(future_own).sum()),
                      "max_observed_date_gap": float(np.nanmax(gap[use])),
                      "n_active_markets": int(active.sum()), "graph_edges": 0})
        for label, graph in graph_types.items():
            projected = projections(x_use, graph)
            graph_features = summarize_markets(projected, share[use], label)
            for name, feature in graph_features.items():
                output.loc[dates[use], name] = feature
            indices = np.where(graph > 0)
            audit.append({"item": crop, "vintage": vintage, "type": label, "last_graph_observation": dates[train].max(),
                          "n_days_past": int(train.sum()), "n_current": int(use.sum()),
                          "usable_market_days": int(np.isfinite(projected).sum()),
                          "max_observed_date_gap": float(np.nanmax(gap[use])),
                          "n_active_markets": int(active.sum()), "graph_edges": int(len(indices[0]))})
            if label in ("directed", "symmetric"):
                for lag, sender, receiver in zip(*indices, strict=True):
                    edges.append({"item": crop, "vintage": vintage, "type": label, "lag_days": lag + 1,
                                  "sender": p.columns[sender], "receiver": p.columns[receiver],
                                  "strength": graph[lag, sender, receiver], "pairs_forward": int(count[lag, sender, receiver]),
                                  "pairs_reverse": int(count[lag, receiver, sender])})
    return output.reindex(source_dates).reset_index().assign(item=crop), audit, edges


def build_features(out, base, fields):
    source, manifest = load_diff_panel()
    source = source.rename(columns={PRICE: "origin_price"})
    _, _, markets, matching = source_market(source, manifest, out)
    assert matching.reconciled.all()
    data, audits, graph_edges = [], [], []
    for k, (crop, daily) in enumerate(source.groupby("item", sort=True)):
        chosen, trial, edges = feature_set(markets.loc[markets.item.eq(crop)], pd.DatetimeIndex(daily[DATE]), crop, k)
        data.append(chosen)
        audits.extend(trial)
        graph_edges.extend(edges)
        print(f"{crop}: fitted {len(trial)} vintage/control combinations", flush=True)
    features = pd.concat(data, ignore_index=True).sort_values(["item", DATE], ignore_index=True)
    assert len(features) == len(source) and not features.duplicated(["item", DATE]).any()
    features.to_csv(out / "market_graph_features.csv.gz", index=False, compression={"method": "gzip", "mtime": 0})
    pd.DataFrame(audits).to_csv(out / "graph_vintage_audit.csv", index=False)
    pd.DataFrame(graph_edges).to_csv(out / "graph_edges.csv", index=False)
    joined = base.merge(features, on=["item", DATE], validate="one_to_one")
    assert len(joined) == len(base)
    own = fields + [f"graph_own_{name}" for name in FEATURE_NAMES]
    design = {"base": fields, "own": own}
    design.update({arm: own + [f"graph_{arm}_{name}" for name in FEATURE_NAMES] for arm in ARMS[2:]})
    return joined, design


def estimate(train, test, cutoff, family, fields):
    assert train.resolved_at.max() < cutoff <= test[DATE].min()
    if family == "logistic":
        estimator = make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                  StandardScaler(), LogisticRegression(C=.12, max_iter=500))
    else:
        estimator = HistGradientBoostingClassifier(max_iter=140, learning_rate=.055, max_leaf_nodes=15,
                                                   min_samples_leaf=39, l2_regularization=2.,
                                                   early_stopping=False, random_state=SEED)
    scores = estimator.fit(train[fields], train.spike_label).predict_proba(test[fields])[:, 1]
    assert np.isfinite(scores).all()
    return scores


def scores_panel(train, test, cutoff, design):
    result = {f"{family}|{arm}": estimate(train, test, cutoff, family, fields)
              for family in MODELS for arm, fields in design.items()}
    return result


def design_stats(held, values, alarms, **key):
    work = held.assign(score=values, flag=alarms)
    rows = []
    for item, data in [("전체", work), *work.groupby("item")]:
        fields = base_metrics(data, data.flag.to_numpy())
        brier = float(np.mean((data.score - data.spike_label) ** 2))
        rows.append({**key, "item": item, **fields, "brier": brier})
    rows[0]["macro_ap"] = float(np.nanmean([row["ap"] for row in rows[1:]]))
    return rows


def annual(panel, year):
    if year >= 2023:
        return history(panel, year)
    cutoff = pd.Timestamp(year, 1, 1)
    archive = read_spine(ARCHIVE)
    held = attach(panel, archive.loc[archive[DATE].dt.year.eq(year)])
    return panel.loc[panel.resolved_at.lt(cutoff)], held


def lock_validation(panel, design):
    train, reference = annual(panel, 2025)
    assert (len(reference), int(reference.spike_label.sum())) == (1191, 133)
    fixed = scores_panel(train, reference, FOLDS[0], design)
    fixed[BENCHMARK] = incumbent_scores(reference, "validation")
    reports, predictions, threshold_trace = [], [], []
    for start, stop in zip(FOLDS[1:-1], FOLDS[2:], strict=True):
        selected = reference[DATE].ge(start) & reference[DATE].lt(stop)
        query = reference.loc[selected].reset_index(drop=True)
        known = reference.resolved_at.lt(start)
        assert reference.loc[known, "resolved_at"].max() < query[DATE].min()
        year_fit = panel.loc[panel.resolved_at.lt(start)]
        for name, score in scores_panel(year_fit, query, start, design).items():
            cut = validation_thresholds(reference.loc[known].reset_index(drop=True), fixed[name][known.to_numpy()])
            alarm = threshold_alert(query, score, cut)
            facts = {"candidate": name, "quarter": str(start.date())}
            reports.extend(design_stats(query, score, alarm, **facts))
            predictions.append(query[COLUMNS].assign(score=score, alert=alarm, **facts))
            threshold_trace.extend({**facts, "item": k, "threshold": v} for k, v in cut.items())
    table = pd.DataFrame(reports)
    score_card = table.loc[table.item.eq("전체")].groupby("candidate", as_index=False).agg(
        mean_ap=("ap", "mean"), mean_macro_ap=("macro_ap", "mean"),
        mean_f1=("f1", "mean"), fp=("fp", "sum"), tp=("tp", "sum"))
    chosen = {}
    for family in MODELS:
        profiles = score_card.loc[score_card.candidate.str.startswith(family + "|")]
        own_fp = int(profiles.loc[profiles.candidate.eq(family + "|own"), "fp"].item())
        feasible = profiles.loc[profiles.fp.le(own_fp)]
        chosen[family] = {
            "ap": profiles.sort_values(["mean_ap", "candidate"], ascending=[False, True]).candidate.iloc[0],
            "f1": feasible.sort_values(["mean_f1", "fp", "candidate"], ascending=[False, True, True]).candidate.iloc[0],
            "f1_max_fp": own_fp,
        }
    cutoff = {name: validation_thresholds(reference, value) for name, value in fixed.items()}
    quotas = {crop: len(subset) // 10 for crop, subset in reference.groupby("item")}
    assert set(quotas.values()) == {29}
    return chosen, cutoff, quotas, table, score_card, threshold_trace, pd.concat(predictions, ignore_index=True)


def held_report(held, scores, cutoffs, quotas, include_ci):
    rates, episodes, saved, intervals = [], [], [], []
    for candidate, value in scores.items():
        alert = threshold_alert(held, value, cutoffs[candidate])
        top = fixed_count(held, value, quotas)
        for name, decisions in (("cut", alert), ("equal", top)):
            rates.extend(design_stats(held, value, decisions, candidate=candidate, policy=name))
            if candidate == BENCHMARK:
                continue
            family = candidate.split("|")[0]
            for reference in (family + "|base", family + "|own", family + "|symmetric"):
                compare = (threshold_alert(held, scores[reference], cutoffs[reference]) if name == "cut"
                           else fixed_count(held, scores[reference], quotas))
                episodes.append({"candidate": candidate, "reference": reference, "policy": name,
                                 **difference(held, decisions, compare)})
        saved.append(held[COLUMNS].assign(candidate=candidate, score=value, alert=alert, equal=top))
    if include_ci:
        boots = {}
        w, nblocks = resample_weights(held, DRAWS)
        for name, value in scores.items():
            boots[name] = weighted_metrics(held, value, threshold_alert(held, value, cutoffs[name]), quotas, w)
        for family in MODELS:
            name = family + "|directed"
            for reference in [BENCHMARK, *(family + "|" + arm for arm in ARMS[:-1])]:
                for metric, diffs in boots[name].items():
                    a, b = np.nanquantile(diffs - boots[reference][metric], [.025, .975])
                    intervals.append({"candidate": name, "reference": reference, "metric": metric, "lo95": a,
                                      "hi95": b, "block_days": BLOCK_DAYS, "blocks": nblocks, "draws": DRAWS})
    return rates, episodes, saved, intervals


def write(out, name, rows):
    pd.DataFrame(rows).to_csv(out / f"{name}.csv", index=False, encoding="utf-8-sig")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=OUT, type=Path)
    parser.add_argument("--preflight", action="store_true", help="Build auditable causal features and stop before forecasts.")
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    baseline, fields, source_hash, n = dataset()
    started = perf_counter()
    joined, design = build_features(out, baseline, fields)
    plan = {
        "panel_sha256": source_hash, "code_sha256": hash_file(Path(__file__)),
        "reconciled_item_days": n, "graph_reference": REFERENCES, "design": design,
        "target": "Exactly seven calendar days and a >=20% national price rise on original observed endpoints",
        "market_data": "32 positive-price market series from reconciled signed transactions; no interpolation",
        "returns": "Log price change per calendar day since most recent valid quote with gap <=3. Remove current-date equal-market mean if >=6 quotes with valid prior support. Missing returns otherwise.",
        "lag_design": "Fixed one, two, and three exact calendar day lags before a fitted recipient return. Graph features at issue date reuse its observed returns and dates -1 and -2 only; no actual future price.",
        "graph": "Fit recipient own/crop-common lag controls via ridge; choose each receiver's strongest four nonnegative supports from lagged other-market return versus the recipient residual on prior market observations, n>=60 and n/(n+180) reliability shrinkage; one best lag per pair. Re-estimate from response market dates strictly before year vintage.",
        "controls": "Same classifier and 89 frozen inputs, separate own-only local market controls, then equal dense lag1, symmetric pair scores, and graph-isomorphic deterministic shuffled market identities, adding an identical six summary features.",
        "weights": "Prior 28-calendar-day positive trading mass, exclude issue date. Application uses only observed markets and >=25% incoming edge mass; report missing support explicitly.",
        "protocol": "2025 rolling Q2–Q4 candidate choice, max pooled AP or F1 with no extra FP relative to matched own model. Earlier resolved annual 2025 scores define each fold cutoff and full annual 2025 locks 2026, same top29/crop retrospective.",
        "history": "2023 and 2024 replay all structurally predeclared arms with immediately prior year's eligible forecast score cutoffs and quotas, with no all-year reselection.",
    }
    (out / "graph_protocol.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    print("graph feature build", len(joined), round(perf_counter() - started, 2), "s", flush=True)
    if args.preflight:
        return
    selected, cutoff, quotas, folds, card, trace, raw = lock_validation(joined, design)
    plan.update({"selected": selected, "final_cutoffs": cutoff, "quotas": quotas})
    (out / "protocol_before_2026.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    print("locked graph choice", selected, flush=True)
    for name, rows in (("validation_fold_metrics", folds), ("validation_choice", card),
                       ("validation_cutoffs", trace), ("validation_predictions", raw)):
        write(out, name, rows)
    past_results = []
    for year in (2023, 2024, 2026):
        if year == 2026:
            splits = (cutoff, quotas)
        else:
            previous_train, previous_held = annual(joined, year - 1)
            previous_cutoff = pd.Timestamp(year - 1, 1, 1)
            early = previous_held.resolved_at.lt(pd.Timestamp(year, 1, 1))
            previous_held = previous_held.loc[early].reset_index(drop=True)
            assert previous_held.resolved_at.max() < pd.Timestamp(year, 1, 1)
            calibration = scores_panel(previous_train, previous_held, previous_cutoff, design)
            splits = ({name: validation_thresholds(previous_held, value) for name, value in calibration.items()},
                      {item: len(block) // 10 for item, block in previous_held.groupby("item")})
        train, held = annual(joined, year)
        values = scores_panel(train, held, pd.Timestamp(year, 1, 1), design)
        if year == 2026:
            assert (len(held), int(held.spike_label.sum())) == (1099, 126)
            values[BENCHMARK] = incumbent_scores(held, "test")
        summary, episodes, archive, intervals = held_report(held, values, *splits, include_ci=year == 2026)
        for name, data in (("metrics", summary), ("episodes", episodes),
                           ("predictions", pd.concat(archive, ignore_index=True))):
            write(out, f"year_{year}_{name}", data)
        if intervals:
            write(out, "test_2026_paired_intervals", intervals)
        past_results.extend({"year": year, **r} for r in summary)
        print(f"market graph year {year}, {len(held)} scored", flush=True)
    write(out, "all_year_metrics", past_results)
    frame = pd.DataFrame(past_results)
    print(frame.loc[frame.year.eq(2026) & frame.item.eq("전체"),
                    ["candidate", "policy", "ap", "f1", "tp", "fp", "detected"]].to_string(index=False))
    print("elapsed", round(perf_counter() - started, 2), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()



