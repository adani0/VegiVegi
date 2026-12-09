"""Convert fixed exact-seven-day price forecasts to spike risks using prior forecast errors."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

from build_exact7_price_diff_panel import PRICE, load_diff_panel
from evaluate_exact7_distribution import cohorts
from evaluate_exact7_factorial import DATE, KEYS, OUT as PRICE_OUT, ROOT
from summarize_direct_spike_2026 import metrics, select_alerts
from summarize_exact7_route_ablation import boot_scores, bootstrap_weights


OUTPUT = ROOT / "model_results/fv2_next_residual_tail"
MODELS = ("neuralprophet", "arima")
METHODS = ("point_return", "empirical", "volatility_scaled", "similarity_weighted")
FOLDS = pd.DatetimeIndex(["2025-04-01", "2025-07-01", "2025-10-01", "2026-01-01"])
TEST_START = FOLDS[-1]
COHORT_COLUMNS = KEYS + ["origin_price", "actual_price", "spike_label", "run_id", "split"]
STATE = ["log_volatility", "level_vs_median28", "rise_obs7"]
VOL_FLOOR = 0.01
UNIFORM_WEIGHT = 0.25


def states(panel):
    frames = []
    for crop, frame in panel.groupby("item", sort=True):
        source = frame.sort_values(DATE)
        price = np.log(source[PRICE])
        volatility = price.diff().rolling(27).std().clip(lower=VOL_FLOOR)
        frames.append(source[["item", DATE]].assign(
            volatility=volatility, log_volatility=np.log(volatility),
            level_vs_median28=price - price.rolling(28).median(), rise_obs7=price.diff(7),
        ))
    return pd.concat(frames, ignore_index=True)


def stream(model, lock, state):
    folder = PRICE_OUT / model / "long" / "both"
    parts = []
    for split, reference in lock.groupby("split", sort=False):
        reference = reference.sort_values(KEYS, ignore_index=True)
        frame = pd.read_csv(folder / f"{split}_raw.csv", parse_dates=KEYS[1:],
                            float_precision="round_trip").sort_values(KEYS, ignore_index=True)
        tags = KEYS + ["spike_label", "run_id", "split"]
        pd.testing.assert_frame_equal(frame[tags], reference[tags])
        for field in ("origin_price", "actual_price"):
            np.testing.assert_allclose(frame[field], reference[field], atol=1e-9, rtol=0)
        assert frame.forecast.gt(0).all()
        parts.append(reference.assign(forecast=frame.forecast))
    data = pd.concat(parts, ignore_index=True).merge(state, on=["item", DATE], validate="one_to_one")
    assert np.isfinite(data[["forecast", "volatility", *STATE]]).all().all()
    data["point_return"] = data.forecast / data.origin_price - 1
    data["required_error"] = np.log(1.2 * data.origin_price / data.forecast)
    data["realized_error"] = np.log(data.actual_price / data.forecast)
    return data


def tail_log_odds(values, threshold, weights=None):
    """Interpolate weighted mid-CDF knots with a monotone log-odds scale."""
    order = np.argsort(values, kind="stable")
    knots, starts = np.unique(values[order], return_index=True)
    assert len(knots) > 1
    if weights is None:
        masses = np.diff(np.r_[starts, len(values)]) / len(values)
    else:
        masses = np.add.reduceat(weights[order], starts)
        masses = masses / masses.sum()
    levels = logit(masses.cumsum() - masses / 2)
    slope_low = (levels[1] - levels[0]) / max(knots[1] - knots[0], 0.05)
    slope_high = (levels[-1] - levels[-2]) / max(knots[-1] - knots[-2], 0.05)
    middle = np.interp(threshold, knots, levels)
    middle = middle + np.minimum(threshold - knots[0], 0) * slope_low
    middle = middle + np.maximum(threshold - knots[-1], 0) * slope_high
    return -middle


def estimate(history, query):
    residual = history.realized_error.to_numpy()
    required = query.required_error.to_numpy()
    scaled_residual = residual / history.volatility.to_numpy()
    scaled_required = required / query.volatility.to_numpy()
    empirical = tail_log_odds(residual, required)
    volatility = tail_log_odds(scaled_residual, scaled_required)
    past_state = history[STATE].to_numpy()
    now_state = query[STATE].to_numpy()
    spread = np.maximum(past_state.std(axis=0, ddof=1), 1e-7)
    conditional = np.empty(len(query))
    for i, (state, cut) in enumerate(zip(now_state, scaled_required, strict=True)):
        distance = np.clip((past_state - state) / spread, -4, 4)
        kernel = np.exp(-0.5 * np.mean(distance ** 2, axis=1))
        weights = UNIFORM_WEIGHT / len(kernel) + (1 - UNIFORM_WEIGHT) * kernel / kernel.sum()
        conditional[i] = tail_log_odds(scaled_residual, cut, weights)
    return query.assign(empirical=empirical, volatility_scaled=volatility, similarity_weighted=conditional)


def score_fold(past, query, cutoff):
    rows, status = [], []
    for crop, crop_query in query.groupby("item", sort=True):
        eligible = past.loc[past.item.eq(crop) & past.resolved_at.lt(cutoff)]
        assert len(eligible) >= 50 and eligible.resolved_at.max() < cutoff <= crop_query[DATE].min()
        assert eligible[DATE].dt.year.eq(2025).all()
        rows.append(estimate(eligible, crop_query))
        status.append(dict(item=crop, cutoff=cutoff, residual_n=len(eligible),
                           last_resolved=eligible.resolved_at.max(), query_n=len(crop_query)))
    result = pd.concat(rows, ignore_index=True).sort_values(KEYS, ignore_index=True)
    pd.testing.assert_frame_equal(result[COHORT_COLUMNS], query[COHORT_COLUMNS].sort_values(KEYS, ignore_index=True))
    assert np.isfinite(result[list(METHODS)]).all().all()
    return result, status


def validation_run(data):
    outputs, status = [], []
    for start, stop in zip(FOLDS[:-1], FOLDS[1:], strict=True):
        observed = data.loc[data[DATE].ge(start) & data[DATE].lt(stop)]
        result, audit = score_fold(data, observed, start)
        outputs.append(result)
        status.extend(audit)
    valid = pd.concat(outputs, ignore_index=True).sort_values(KEYS, ignore_index=True)
    assert valid.resolved_at.lt(TEST_START).all() and valid.split.eq("validation").all()
    return valid, status


def evaluate_model(model, lock, state, out):
    data = stream(model, lock, state)
    history = data.loc[data.split.eq("validation")]
    valid, folds = validation_run(history)
    validated = {name: average_precision_score(valid.spike_label, valid[name]) for name in METHODS}
    selection = max(validated, key=validated.get)
    # Validation-based method selection is finished before scoring this test cohort.
    test, audit = score_fold(history, data.loc[data.split.eq("test")], TEST_START)
    base_counts = history.groupby("item").size()
    labels = test.spike_label.to_numpy(dtype=bool)
    assert (len(test), int(labels.sum())) == (1099, 126)
    weights = bootstrap_weights(test)
    records, fixed, thresholds, draws = [], [], [], {}
    for method in METHODS:
        thresholds.extend(select_alerts(valid, test, model, method, method, f"alert_{method}"))
        alert = test[f"alert_{method}"].to_numpy(dtype=bool)
        ranked = np.zeros(len(test), dtype=bool)
        for crop, subset in test.groupby("item", sort=True):
            best = subset.sort_values([method, DATE], ascending=[False, True]).head(base_counts[crop] // 10)
            ranked[best.index] = True
        assert int(ranked.sum()) == 116
        test[f"equal116_{method}"] = ranked
        for item, group in [("전체", test), *test.groupby("item", sort=True)]:
            actual = metrics(group, group[method].to_numpy(), alert[group.index])
            matched = metrics(group, group[method].to_numpy(), ranked[group.index])
            records.append(dict(model=model, method=method, item=item, selected=method == selection, **actual))
            fixed.append(dict(model=model, method=method, item=item, selected=method == selection, **matched))
        draws[method] = boot_scores(labels, test[method].to_numpy(), alert, weights)
    intervals = []
    for method in METHODS[1:]:
        for metric in ("ap", "f1"):
            delta = draws[method][metric] - draws[METHODS[0]][metric]
            lo, hi = np.nanquantile(delta, [0.025, 0.975])
            intervals.append(dict(model=model, method=method, metric=metric, lower_95=lo, upper_95=hi))
    for group in (test, valid):
        for method in METHODS[1:]:
            group[f"risk_{method}"] = expit(group[method])
    folder = out / model
    folder.mkdir(parents=True, exist_ok=True)
    valid.to_csv(folder / "validation_scores.csv", index=False, encoding="utf-8-sig")
    test.to_csv(folder / "test_scores.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(thresholds).to_csv(folder / "thresholds.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(folds + audit).to_csv(folder / "residual_pool_audit.csv", index=False, encoding="utf-8-sig")
    selection_records = [dict(model=model, method=method, pooled_ap=ap, n=len(valid),
                              actual_spikes=int(valid.spike_label.sum()), selected=method == selection)
                         for method, ap in validated.items()]
    return records, fixed, selection_records, intervals


@threadpool_limits.wrap(limits=2)
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    panel, manifest = load_diff_panel()
    state = states(panel)
    lock = cohorts()
    columns = ("fpr10_metrics.csv", "equal116_metrics.csv", "validation_selection.csv", "paired_28day_intervals.csv")
    results = [[], [], [], []]
    for model in MODELS:
        for rows, new in zip(results, evaluate_model(model, lock, state, args.out), strict=True):
            rows.extend(new)
    for table, file in zip(results, columns, strict=True):
        pd.DataFrame(table).to_csv(args.out / file, index=False, encoding="utf-8-sig")
    (args.out / "protocol.json").write_text(json.dumps({
        "dataset_sha256": manifest["sha256"],
        "price_streams": "original fv2 2016 start, weather plus price differences for NeuralProphet and ARIMA",
        "risk": "P(log(actual / forecast) >= log(1.20 * current_price / forecast)) estimated from historic residuals",
        "method_selection": "maximum pooled AP of fixed candidates on same 2025 Q2–Q4 out-of-fold scores",
        "warmup": "2025 Q1 residuals included when their target day is strictly before the relevant cutoff",
        "allowed_residuals": "2025 issue dates; for each validation quarter and 2026 fit target dates strictly before cutoff",
        "test_updates": "none; all 2026 tail estimates based on the frozen 2025 pool",
        "cutoff": "per model, method and crop; at most 10% FPR on common Q2–Q4 2025 scored rows",
        "equal_count": "29 per crop from 10% of full 2025 validation count, ranked retrospectively on 2026 scores",
        "uncertainty": "2,000 paired 28-calendar-day block draws, fixed scores and alerts",
        "scaling": {"volatility": "sample SD of 27 log moves within 28 trades through issue",
                    "volatility_floor": VOL_FLOOR, "similarity_fields": STATE,
                    "similarity_weights_uniform_share": UNIFORM_WEIGHT},
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    fields = ["model", "method", "selected", "ap", "f1", "alerts", "tp", "fp", "detected_episodes"]
    for name, result in zip(columns[:2], results[:2], strict=True):
        stats = pd.DataFrame(result)
        print(name, flush=True)
        print(stats.loc[stats.item.eq("전체"), fields].round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
