"""Compare causal historical analog probabilities on the frozen exact-seven-day panel."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.spatial.distance import cdist
from sklearn.covariance import LedoitWolf
from threadpoolctl import threadpool_limits

from evaluate_exact7_matched_alert_budget import DRAWS, TARGETS, resample_weights
from fv2_next_weather_preprocess import (
    DATA, DATE, DIFFS, FOLDS, KEYS, ROOT, bootstrap_budget, first_hits, held,
    json_write, load_panel, model_score, order_stat_cutoff, stats, top_budget,
)

OUT = ROOT / "model_results/fv2_next_causal_analogs"
VOLUME = "거래물량_kg"
K = 60
MIN_SPACING_DAYS = 14
PRIOR_WEIGHT = 8
PRICE_FIELDS = ["r1", "r3", "r7", "r14", "volatility7", "volatility28", "below_peak28"]
VOLUME_FIELDS = ["volume_surprise", "volume_recent"]
WEATHER_FIELDS = ["temp_mean_c_mean_7d_lag3", "log_rain"]
STATIC = [*PRICE_FIELDS, *VOLUME_FIELDS, *WEATHER_FIELDS]
DIRECT = [*STATIC, "season_sin", "season_cos"]
VARIANTS = {
    "plain_60": (False, False, False),
    "spaced_60": (True, False, False),
    "spaced_season": (True, True, False),
    "spaced_shrink_season": (True, True, True),
}
MIXES = {
    "hgb_plus_spaced_35": ("spaced_60", .35),
    "hgb_plus_season_35": ("spaced_season", .35),
    "hgb_plus_season_70": ("spaced_season", .70),
    "hgb_plus_shrink_35": ("spaced_shrink_season", .35),
}
DEV_CANDIDATES = ("hgb_same_inputs", *VARIANTS, *MIXES)


def prepare(data, manifest):
    volume = pd.read_csv(
        DATA / manifest["panel"], usecols=["item", DATE, VOLUME], parse_dates=[DATE],
        float_precision="round_trip",
    )
    data = data.merge(volume, on=["item", DATE], validate="one_to_one")
    assert data[VOLUME].gt(0).all() and data.origin_price.gt(0).all()
    groups = []
    for _, group in data.groupby("item", sort=False):
        group = group.sort_values(DATE).copy()
        price, volume = np.log(group.origin_price), np.log(group[VOLUME])
        change = price.diff()
        group["history_start"] = group[DATE].shift(28)
        for lag in (1, 3, 7, 14):
            group[f"r{lag}"] = price.diff(lag)
        group["volatility7"] = change.rolling(7).std()
        group["volatility28"] = change.rolling(28).std()
        group["below_peak28"] = price - price.rolling(28).max()
        group["volume_surprise"] = volume - volume.shift().rolling(28).median()
        group["volume_recent"] = volume.rolling(7).median() - volume.rolling(28).median()
        group["log_rain"] = np.log1p(group.rain_reported_sum_7d_lag3)
        season_index = pd.to_datetime("2000-" + group[DATE].dt.strftime("%m-%d")).dt.dayofyear - 1
        season = (2 * np.pi / 366) * season_index
        group["season_sin"], group["season_cos"] = np.sin(season), np.cos(season)
        group["season_index"] = season_index
        groups.append(group)
    data = pd.concat(groups, ignore_index=True)
    data = data.loc[data.actual_price.notna() & data.history_start.notna()].copy()
    assert np.isfinite(data[DIRECT]).all().all()
    assert data.history_start.lt(data[DATE]).all()
    data["spike_label"] = data.actual_price.ge(1.2 * data.origin_price).astype(int)
    return data


def frozen_weather_reference(source, weather):
    logs = np.log(source.origin_price).groupby(source.item)
    price_history = pd.DataFrame({f"price_lag{lag}": logs.shift(lag) for lag in range(28)})
    crop = pd.get_dummies(source.item, prefix="crop", dtype=float)
    recent = source.groupby("item")[DATE].shift(27).notna()
    frames = pd.concat([source, price_history, crop], axis=1)
    rows = frames.loc[recent & frames.actual_price.notna()].copy()
    rows["spike_label"] = rows.actual_price.ge(1.2 * rows.origin_price).astype(int)
    return rows, [*price_history, *crop, *DIFFS, *weather]


def neighbor_distances(train, query):
    x, z = train[STATIC].to_numpy(), query[STATIC].to_numpy()
    lo, hi = np.quantile(x, [.25, .75], axis=0)
    scale = np.maximum(hi - lo, 1e-8)
    center = np.median(x, axis=0)
    x = np.clip((x - center) / scale, -8, 8)
    z = np.clip((z - center) / scale, -8, 8)
    plain = cdist(z, x, metric="sqeuclidean")
    seasonal_gap = np.abs(query.season_index.to_numpy()[:, None] - train.season_index.to_numpy()[None])
    seasonal_gap = np.minimum(seasonal_gap, 366 - seasonal_gap)
    components = {}
    for shrink in (False, True):
        offset, distances = 0, []
        for group in (PRICE_FIELDS, VOLUME_FIELDS, WEATHER_FIELDS):
            count = len(group)
            xs, zs = x[:, offset:offset + count], z[:, offset:offset + count]
            if shrink:
                covariance = LedoitWolf().fit(xs)
                distance = cdist(zs, xs, metric="mahalanobis", VI=covariance.precision_) ** 2
                # Divide by the number of coordinates and the usual historical spread.
                spread = np.mean(np.sum((xs - xs.mean(axis=0)) @ covariance.precision_
                                        * (xs - xs.mean(axis=0)), axis=1))
                distance /= max(spread, 1e-8)
            else:
                distance = cdist(zs, xs, metric="sqeuclidean") / count
            distances.append(distance)
            offset += count
        components[shrink] = np.mean(distances, axis=0)
    return plain, components, seasonal_gap


def nearest(distance, train_day, spaced):
    ranks = np.argsort(distance, kind="stable")
    if not spaced:
        return ranks[:K]
    # Use elapsed calendar days rather than trading row positions for the gap.
    used = np.zeros(train_day[-1] - train_day[0] + 1, dtype=bool)
    relatives = train_day - train_day[0]
    accepted = []
    radius = MIN_SPACING_DAYS - 1
    for index in ranks:
        relative = relatives[index]
        if used[relative]:
            continue
        accepted.append(index)
        used[max(0, relative - radius):relative + radius + 1] = True
        if len(accepted) == K:
            break
    assert len(accepted) == K
    return np.asarray(accepted)


def historical_scores(train, query, cutoff):
    assert train.resolved_at.max() < cutoff <= query[DATE].min()
    predictions, audits = [], []
    for crop, rows in query.groupby("item", sort=False):
        past = train.loc[train.item.eq(crop)].sort_values(DATE)
        responses = past.spike_label.to_numpy()
        remote = past[DATE].to_numpy().astype("datetime64[D]").astype(int)
        resolved = past.resolved_at.to_numpy()
        global_prior = responses.mean()
        plain, group_distances, seasonal_gap = neighbor_distances(past, rows)
        near_season = seasonal_gap <= 45
        seasonal_prior = (near_season @ responses + 40 * global_prior) / (near_season.sum(axis=1) + 40)
        sample = rows[KEYS].copy()
        for name, (spaced, season, shrink) in VARIANTS.items():
            prior = seasonal_prior if season else np.full(len(rows), global_prior)
            if name == "plain_60":
                distance = plain
            else:
                distance = group_distances[shrink]
                if season:
                    distance = distance + .2 * np.minimum((seasonal_gap / 45) ** 2, 4)
            estimates, effective = [], []
            last_resolved, minimum_gaps = [], []
            for d, p in zip(distance, prior, strict=True):
                found = nearest(d, remote, spaced)
                if name == "plain_60":
                    weights = np.ones(K)
                else:
                    nearest_distance = d[found]
                    weights = np.exp(-nearest_distance / max(np.median(nearest_distance), 1e-8))
                weights /= weights.sum()
                n_eff = 1 / (weights @ weights)
                p_local = weights @ responses[found]
                p_adjusted = (n_eff * p_local + PRIOR_WEIGHT * p) / (n_eff + PRIOR_WEIGHT)
                estimates.append(p_adjusted)
                effective.append(n_eff)
                last_resolved.append(resolved[found].max())
                minimum_gaps.append(np.diff(np.sort(remote[found])).min())
            assert max(last_resolved) < cutoff.to_datetime64()
            if spaced:
                assert min(minimum_gaps) >= MIN_SPACING_DAYS
            sample[name] = estimates
            audits.append(rows[KEYS].assign(
                method=name, cutoff=cutoff, last_analog_resolved=last_resolved,
                min_analog_gap=minimum_gaps, effective_n=effective,
            ))
        predictions.append(sample)
    return pd.concat(predictions, ignore_index=True), pd.concat(audits, ignore_index=True)


def score(train, query, cutoff, reference_rows, reference_columns):
    analogs, audit = historical_scores(train, query, cutoff)
    matched_hgb = model_score("histgb", train, query, DIRECT, cutoff)
    reference_train = reference_rows.loc[reference_rows.resolved_at.lt(cutoff)]
    reference_query = query[KEYS + ["run_id"]].merge(reference_rows, on=KEYS, validate="one_to_one")
    reference = model_score("histgb", reference_train, reference_query, reference_columns, cutoff)
    table = matched_hgb.rename(columns={"score": "hgb_same_inputs"}).merge(analogs, on=KEYS, validate="one_to_one")
    table = table.merge(
        reference[KEYS + ["score"]].rename(columns={"score": "hgb_raw18_diff"}),
        on=KEYS, validate="one_to_one",
    )
    # The mixtures are ranking scores. Their logits are not calibrated event probabilities.
    direct_logit = logit(table.hgb_same_inputs.clip(1e-6, 1 - 1e-6))
    for name, (analog, share) in MIXES.items():
        analog_logit = logit(table[analog].clip(1e-6, 1 - 1e-6))
        table[name] = expit((1 - share) * direct_logit + share * analog_logit)
    assert np.isfinite(table[[*DEV_CANDIDATES, "hgb_raw18_diff"]]).all().all()
    return table, audit


def chronological_validation(rows, validation, reference_rows, reference_columns, out):
    fold_metrics, audits = [], []
    old_scores = None
    for start, stop in zip(FOLDS[:-1], FOLDS[1:], strict=True):
        train = rows.loc[rows.resolved_at.lt(start)]
        query = validation.loc[validation[DATE].ge(start) & validation[DATE].lt(stop)]
        if old_scores is None:
            # A single 2024-model vintage gives cutoff comparison scores throughout 2025.
            old_scores, audit = score(train, validation, start, reference_rows, reference_columns)
            audits.append(audit.assign(stage="calibration_vintage"))
            table = old_scores.loc[old_scores[DATE].ge(start) & old_scores[DATE].lt(stop)].copy()
        else:
            table, audit = score(train, query, start, reference_rows, reference_columns)
            audits.append(audit.assign(stage="selection_fold"))
        for method in (*DEV_CANDIDATES, "hgb_raw18_diff"):
            method_scores = table.rename(columns={method: "score"})
            fold_metrics.append(dict(
                fold=str(start.date()), method=method, training_n=len(train),
                last_training_resolved=train.resolved_at.max().date(),
                **stats(method_scores, top_budget(method_scores)),
            ))
        print(f"Scored {len(query)} validation rows for {start.date()}.", flush=True)
    metrics = pd.DataFrame(fold_metrics)
    selection = metrics.groupby("method", as_index=False).agg(
        validation_hits=("tp", "sum"), validation_false_alarms=("fp", "sum"),
        mean_fold_macro_ap=("macro_crop_ap", "mean"), validation_alerts=("alerts", "sum"),
    )
    selection["eligible"] = selection.method.isin(DEV_CANDIDATES)
    selection = selection.sort_values(
        ["eligible", "validation_hits", "mean_fold_macro_ap", "method"],
        ascending=[False, False, False, True],
    )
    selected = selection.method.iloc[0]
    selection["selected"] = selection.method.eq(selected)
    metrics.to_csv(out / "validation_fold_metrics.csv", index=False)
    selection.to_csv(out / "validation_selection.csv", index=False)
    return selected, old_scores, audits


def audit_pairs(predictions, selected, quota, out):
    columns = [*KEYS, *TARGETS]
    frame = {k: df.sort_values(KEYS, ignore_index=True) for k, df in predictions.groupby("method")}
    reference = frame["hgb_same_inputs"]
    weights, blocks = resample_weights(reference, DRAWS)
    groups = reference.groupby("item", sort=True).indices
    draws = {}
    for method, row in frame.items():
        pd.testing.assert_frame_equal(reference[columns], row[columns])
        by_crop = [bootstrap_budget(row, inds, [quota[crop]], weights)[quota[crop]][1]
                   for crop, inds in groups.items()]
        draws[method] = np.sum(by_crop, axis=0)
    pairs = [(base, method) for base in ("hgb_same_inputs", "plain_60") for method in frame if method != base]
    if selected != "hgb_raw18_diff":
        pairs.append(("hgb_raw18_diff", selected))
    comparisons, episode_rows = [], []
    for base, method in pairs:
        old, new = frame[base], frame[method]
        interval = np.quantile(draws[method] - draws[base], [.025, .975])
        for policy in ("fixed_2025_cutoff", "equal_116"):
            old_hits, new_hits = first_hits(old, policy), first_hits(new, policy)
            shared = old_hits.index.intersection(new_hits.index)
            gained = new_hits.index.difference(old_hits.index)
            lost = old_hits.index.difference(new_hits.index)
            timing = new_hits.loc[shared] - old_hits.loc[shared]
            comparisons.append(dict(
                baseline=base, method=method, policy=policy, retained=len(shared), gained=len(gained),
                lost=len(lost), earlier=int(timing.lt(pd.Timedelta(0)).sum()),
                later=int(timing.gt(pd.Timedelta(0)).sum()),
                block_count=blocks if policy == "equal_116" else None,
                delta_hit_95_low=interval[0] if policy == "equal_116" else None,
                delta_hit_95_high=interval[1] if policy == "equal_116" else None,
            ))
            for kind, indices in (("retained", shared), ("gained", gained), ("lost", lost)):
                for crop, episode in indices:
                    episode_rows.append(dict(
                        baseline=base, method=method, policy=policy, item=crop, run_id=episode, status=kind,
                        baseline_first=old_hits.get((crop, episode)), method_first=new_hits.get((crop, episode)),
                    ))
    pd.DataFrame(comparisons).to_csv(out / "test_paired_comparison.csv", index=False)
    pd.DataFrame(episode_rows).to_csv(out / "test_paired_episodes.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    source, weather, manifest = load_panel()
    rows = prepare(source, manifest)
    reference_rows, reference_columns = frozen_weather_reference(source, weather)
    validation = held(rows, "validation")
    quota = (validation.groupby("item").size() // 10).to_dict()
    assert sum(quota.values()) == 116
    with threadpool_limits(limits=2):
        selected, old_scores, audits = chronological_validation(
            rows, validation, reference_rows, reference_columns, out
        )
        json_write(out / "protocol_before_test.json", dict(
            source_sha256=manifest["sha256"], selected=selected, quota=quota,
            choice="2025 four out-of-time quarters, within-crop 10% quota; maximize hit days then "
                   "mean fold macro AP, then alphabetic method",
            event="observed exact calendar day t+7 price at least 20% higher than t",
            test_origin="2026-01-01", train_outcomes="resolved strictly before forecast block origin",
            own_arms=DEV_CANDIDATES, earlier_raw_weather_benchmark="hgb_raw18_diff",
            price_columns=PRICE_FIELDS, volume_columns=VOLUME_FIELDS, weather_columns=WEATHER_FIELDS,
            analog_count=K, minimum_calendar_spacing=MIN_SPACING_DAYS, prior_weight=PRIOR_WEIGHT,
        ))
        test = held(rows, "test")
        assert test.loc[test.spike_label.eq(1), ["item", "run_id"]].drop_duplicates().shape[0] == 54
        train = rows.loc[rows.resolved_at.lt(FOLDS[-1])]
        table, audit = score(train, test, FOLDS[-1], reference_rows, reference_columns)
        audits.append(audit.assign(stage="test"))
    pd.concat(audits, ignore_index=True).to_csv(out / "neighbor_time_audit.csv.gz", index=False,
                                               compression={"method": "gzip", "mtime": 0})
    forecasts, metrics = [], []
    for method in (*DEV_CANDIDATES, "hgb_raw18_diff"):
        scores = table[KEYS + TARGETS + [method]].rename(columns={method: "score"})
        thresholds = {crop: order_stat_cutoff(group.loc[group.spike_label.eq(0), method].to_numpy(), 90)
                      for crop, group in old_scores.groupby("item")}
        scores = scores.assign(method=method, threshold=scores.item.map(thresholds))
        scores["fixed_2025_cutoff"] = scores.score.ge(scores.threshold)
        scores["equal_116"] = top_budget(scores, quota)
        for policy in ("fixed_2025_cutoff", "equal_116"):
            metrics.append(dict(method=method, policy=policy, selected_in_2025=method == selected,
                                **stats(scores, scores[policy].to_numpy())))
        forecasts.append(scores)
    result = pd.DataFrame(metrics)
    result.to_csv(out / "test_metrics.csv", index=False)
    predictions = pd.concat(forecasts, ignore_index=True)
    predictions.to_csv(out / "test_scores.csv", index=False)
    audit_pairs(predictions, selected, quota, out)
    print(result.loc[result.policy.eq("equal_116"),
                     ["method", "selected_in_2025", "ap", "macro_crop_ap", "tp", "fp",
                      "detected_episodes"]].to_string(index=False))


if __name__ == "__main__":
    main()
