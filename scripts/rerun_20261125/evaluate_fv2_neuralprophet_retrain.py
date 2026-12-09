"""Compare causal feature encodings in the fv2 NeuralProphet spike classifier."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from sklearn.metrics import average_precision_score

import evaluate_direct_spike_neuralprophet as np_classifier
from build_exact7_price_diff_panel import DIFF_COLUMNS, PRICE, load_diff_panel
from evaluate_common_exact7_weather import WEATHER
from evaluate_exact7_distribution import cohorts
from evaluate_exact7_factorial import DATE, KEYS, ROOT, WINDOW, prepare
from evaluate_exact7_factorial_direct import OUT as PRIOR
from evaluate_exact7_matched_alert_budget import top_budget
from summarize_direct_spike_2026 import metrics, select_alerts
from summarize_exact7_route_ablation import boot_scores, bootstrap_weights


OUTPUT = ROOT / "model_results/fv2_next_np_retrain"
SEED = 20261204
SEEDS = (SEED, SEED + 1, SEED + 2)
TEST_START = pd.Timestamp("2026-01-01")
VALIDATION_STARTS = pd.date_range("2025-01-01", "2025-10-01", freq="QS")
LABELS = KEYS + ["origin_price", "actual_price", "spike_label", "run_id", "split"]
PRICE_FIELDS = [f"price_lag{lag}" for lag in reversed(range(WINDOW))]
RELATIVE_FIELDS = [f"relative_price_lag{lag}" for lag in reversed(range(1, WINDOW))] + [PRICE_FIELDS[-1]]
CHANGE_FIELDS = [f"log_change_obs{lag}" for lag in (1, 3, 5, 7)]
SHAPE_FIELDS = ["at_peak_required", "relative_median28", "absolute_volatility7", "absolute_volatility28",
                "position_in_range", "price_acceleration"]
CALENDAR_FIELDS = ["days_since_trade", "calendar_span7", "month_day_sin", "month_day_cos", "seasonal_price_anomaly"]
MARKET_FIELDS = ["log_volume_vs_28", "active_market_count", "market_breadth7", "market_mix7", "market_shift7"]
BASE = PRICE_FIELDS + WEATHER + DIFF_COLUMNS
RELATIVE = RELATIVE_FIELDS + WEATHER + CHANGE_FIELDS
SHAPE = RELATIVE + SHAPE_FIELDS
FEATURES = {
    "incumbent": BASE,
    "relative": RELATIVE,
    "shape": SHAPE,
    "shape_calendar": SHAPE + CALENDAR_FIELDS,
    "shape_market": SHAPE + MARKET_FIELDS,
}
VARIANTS = (*FEATURES, "incumbent_3_seeds")


def predictors(data, windows):
    ids = data.idx.to_numpy()
    raw_prices = windows[ids, :, 0]
    prices = raw_prices.astype(float)
    now = prices[:, -1]
    frame = data.join(pd.DataFrame(raw_prices, columns=PRICE_FIELDS, index=data.index))
    frame[WEATHER + DIFF_COLUMNS] = windows[ids, -1, 1:]
    frame = frame.join(pd.DataFrame(prices[:, :-1] - now[:, None], columns=RELATIVE_FIELDS[:-1], index=data.index))
    for lag, name in zip((1, 3, 5, 7), CHANGE_FIELDS, strict=True):
        frame[name] = now - prices[:, -1 - lag]
    changes = np.diff(prices, axis=1)
    high, low = np.max(prices, axis=1), np.min(prices, axis=1)
    frame["at_peak_required"] = np.maximum(now + np.log(1.2) - high, 0.0)
    frame["relative_median28"] = now - np.median(prices, axis=1)
    frame["absolute_volatility7"] = np.std(changes[:, -7:], axis=1, ddof=1)
    frame["absolute_volatility28"] = np.std(changes, axis=1, ddof=1)
    frame["position_in_range"] = (now - low) / np.maximum(high - low, 0.01)
    frame["price_acceleration"] = (now - prices[:, -4]) - (prices[:, -4] - prices[:, -7])
    dates = frame.groupby("item", sort=True)[DATE]
    frame["days_since_trade"] = dates.diff().dt.days
    frame["calendar_span7"] = dates.diff(7).dt.days
    angle = 2 * np.pi * (frame[DATE].dt.day - 1) / frame[DATE].dt.days_in_month
    frame["month_day_sin"], frame["month_day_cos"] = np.sin(angle), np.cos(angle)
    for _, series in frame.groupby("item", sort=True):
        price = np.log(series.set_index(DATE)[PRICE])
        daily = price.reindex(pd.date_range(price.index.min(), price.index.max()))
        anchor = daily.rolling(43, min_periods=15).median().shift(344).reindex(price.index)
        frame.loc[series.index, "seasonal_price_anomaly"] = (price - anchor).to_numpy()
    frame["seasonal_price_anomaly"] = frame.seasonal_price_anomaly.fillna(frame.relative_median28)
    frame["log_volume_vs_28"] = np.log(frame.volume_vs_past28.clip(lower=0.03)).fillna(0)
    frame["active_market_count"] = frame.n_markets.fillna(0)
    frame["market_breadth7"] = frame.fraction_up_five_pct_7d.fillna(0)
    frame["market_mix7"] = frame.mix_7d.fillna(0)
    frame["market_shift7"] = frame.within_market_price_7d.fillna(0)
    return frame


def eligible(frame, lock):
    known = frame.loc[frame.history_start.notna() & frame.target_price.notna()].copy()
    known["spike_label"] = known.target_price.ge(1.2 * known.origin_price).astype(float)
    usable = sorted({name for names in FEATURES.values() for name in names})
    assert np.isfinite(known[usable].to_numpy()).all()
    query = lock.merge(frame[KEYS + usable], on=KEYS, validate="one_to_one")
    assert len(query) == len(lock) and np.isfinite(query[usable].to_numpy()).all()
    pd.testing.assert_frame_equal(query[LABELS], lock[LABELS])
    return known, query


def predict_fold(known, query, start, folder):
    destination = folder / f"{start:%Y-%m-%d}.csv"
    if destination.exists():
        saved = pd.read_csv(destination, parse_dates=KEYS[1:]).sort_values(KEYS, ignore_index=True)
        pd.testing.assert_frame_equal(saved[KEYS + ["spike_label", "run_id"]],
                                      query[KEYS + ["spike_label", "run_id"]].sort_values(KEYS, ignore_index=True))
        assert np.isfinite(saved[list(VARIANTS)]).all().all()
        return saved
    learn = known.loc[known.resolved_at.lt(start)]
    parts = []
    for item, crop_query in query.groupby("item", sort=True):
        train = learn.loc[learn.item.eq(item)]
        assert train.resolved_at.max() < start <= crop_query[DATE].min()
        out = {}
        for name, fields in FEATURES.items():
            np_classifier.SEED = SEED
            out[name] = np_classifier.predict_spikes(train, crop_query, fields)
        ensemble = [out["incumbent"]]
        for seed in SEEDS[1:]:
            np_classifier.SEED = seed
            ensemble.append(np_classifier.predict_spikes(train, crop_query, BASE))
        out["incumbent_3_seeds"] = np.mean(ensemble, axis=0)
        parts.append(crop_query[LABELS].assign(**out))
        print(f"{start:%Y-%m-%d} {item} trained={len(train)} scored={len(crop_query)}", flush=True)
    joined = pd.concat(parts, ignore_index=True).sort_values(KEYS, ignore_index=True)
    pd.testing.assert_frame_equal(joined[LABELS], query[LABELS].sort_values(KEYS, ignore_index=True))
    assert np.isfinite(joined[list(VARIANTS)]).all().all()
    joined.to_csv(destination, index=False, encoding="utf-8-sig")
    return joined


def compare(valid, test, selected, input_selected, out):
    by_crop = valid.groupby("item").size() // 10
    regions = []
    thresholds = []
    weights = bootstrap_weights(test)
    labels = test.spike_label.to_numpy(dtype=bool)
    positives = weights @ labels
    groups = test.groupby("item", sort=True).indices
    draws = {}
    for name in VARIANTS:
        alert_name = f"alert_{name}"
        thresholds.extend(select_alerts(valid, test, "neuralprophet", name, name, alert_name))
        top = np.zeros(len(test), dtype=bool)
        hits = np.zeros(len(weights))
        score_frame = test[[DATE, "spike_label", name]].rename(columns={name: "score"})
        for item, indices in groups.items():
            count = by_crop[item]
            selected_rows, matched_hits, _ = top_budget(score_frame, indices, [count], weights)[count]
            top[selected_rows] = True
            hits += matched_hits
        assert int(top.sum()) == 116
        test[f"equal116_{name}"] = top
        draws[name] = boot_scores(labels, test[name].to_numpy(), test[alert_name].to_numpy(dtype=bool), weights)
        draws[name]["equal116_f1"] = 2 * hits / (positives + 116)
        for item, group in [("전체", test), *test.groupby("item", sort=True)]:
            for rule in ("validation_fpr10", "equal116"):
                alert = group[alert_name].to_numpy(dtype=bool) if rule == "validation_fpr10" else top[group.index]
                regions.append(dict(variant=name, item=item, policy=rule, selected=name == selected,
                                    input_selected=name == input_selected, **metrics(group, group[name].to_numpy(), alert)))
    test.to_csv(out / "test_scores.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(thresholds).to_csv(out / "thresholds.csv", index=False, encoding="utf-8-sig")
    compared = pd.DataFrame(regions)
    compared.to_csv(out / "test_metrics.csv", index=False, encoding="utf-8-sig")
    intervals = []
    for name in VARIANTS[1:]:
        for metric, values in draws[name].items():
            lo, hi = np.nanquantile(values - draws["incumbent"][metric], [0.025, 0.975])
            intervals.append(dict(variant=name, metric=metric, lower_95=lo, upper_95=hi))
    pd.DataFrame(intervals).to_csv(out / "paired_28day_intervals.csv", index=False, encoding="utf-8-sig")
    fields = ["variant", "policy", "selected", "ap", "f1", "alerts", "tp", "fp", "detected_episodes"]
    print(compared.loc[compared.item.eq("전체"), fields].round(5).to_string(index=False), flush=True)


@threadpool_limits.wrap(limits=2)
def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=OUTPUT)
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    folds_out = args.out / "frozen_score_folds"
    folds_out.mkdir(exist_ok=True)
    np_classifier.set_log_level("ERROR")
    torch.set_num_threads(2)
    panel, manifest = load_diff_panel()
    lock = cohorts()
    data, windows, _ = prepare(panel, lock, WEATHER + DIFF_COLUMNS)
    known, query = eligible(predictors(data, windows), lock)
    valid = []
    for start in VALIDATION_STARTS:
        rows = query.loc[query.split.eq("validation") & query[DATE].ge(start)
                         & query[DATE].lt(start + pd.offsets.QuarterBegin(startingMonth=1))]
        valid.append(predict_fold(known, rows, start, folds_out))
    validation = pd.concat(valid, ignore_index=True).sort_values(KEYS, ignore_index=True)
    pd.testing.assert_frame_equal(validation[KEYS], query.loc[query.split.eq("validation"), KEYS].reset_index(drop=True))
    assert (len(validation), int(validation.spike_label.sum())) == (1191, 133)
    ap = {variant: average_precision_score(validation.spike_label, validation[variant]) for variant in VARIANTS}
    selected = max(ap, key=ap.get)
    input_selected = max(FEATURES, key=ap.get)
    print(f"2025 selected={selected}, input-only selected={input_selected}: {ap}", flush=True)
    pd.DataFrame([dict(variant=name, pooled_ap=score, selected=name == selected, input_selected=name == input_selected)
                  for name, score in ap.items()]).to_csv(args.out / "validation_selection.csv", index=False, encoding="utf-8-sig")
    validation.to_csv(args.out / "validation_scores.csv", index=False, encoding="utf-8-sig")
    test = predict_fold(known, query.loc[query.split.eq("test")], TEST_START, folds_out)
    reference = pd.read_csv(PRIOR / "neuralprophet/long/both/predictions.csv",
                            parse_dates=KEYS[1:]).sort_values(KEYS, ignore_index=True)
    pd.testing.assert_frame_equal(test[KEYS], reference[KEYS])
    np.testing.assert_allclose(test.incumbent, reference.score, atol=1e-7, rtol=0)
    assert (len(test), int(test.spike_label.sum())) == (1099, 126)
    compare(validation, test, selected, input_selected, args.out)
    (args.out / "protocol.json").write_text(json.dumps({
        "source_sha256": manifest["sha256"],
        "fixed_architecture": "fv2 NeuralProphet binary loss, unchanged weekly and yearly seasonality",
        "seeds": SEEDS, "features": FEATURES, "selected_by": "maximum 2025 pooled AP from four expanding-quarter fits",
        "selected": selected, "input_only_selected": input_selected,
        "test_scoring": "all candidates predefined before 2026 scoring",
        "eligibility": "observed target dates strictly before fit cutoff, target exactly seven calendar days over 20%",
        "initial_missing": "unavailable seasonal price reference uses current deviation from 28-trade median; missing market fields use zero",
        "cutoff": "per variant and crop, selected from all four 2025 folds under 10% nonspike alarm limit",
        "uncertainty": "2,000 paired 28-calendar-day block draws with fixed fit and validation cutoff",
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
