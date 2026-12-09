"""Re-evaluate TimesFM-3 using observed covariate histories in the exact-day-seven experiment."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from build_exact7_price_diff_panel import DIFF_COLUMNS, load_diff_panel
from evaluate_exact7_distribution import cohorts
from evaluate_exact7_factorial import (
    ARMS, DATE, KEYS, OUT as PRIOR, ROOT, SPLITS, STARTS, WINDOW,
    adapt_timesfm, prepare, timesfm_outputs,
)
from evaluate_exact7_factorial_direct import OUT as PRIOR_DIRECT, timesfm_direct
from summarize_direct_spike_2026 import metrics, select_alerts
from summarize_exact7_route_ablation import boot_scores, bootstrap_weights


OUT = ROOT / "model_results/fv2_next_timesfm"
CHECKPOINT = ROOT / "tmp/timesfm3_runtime/windows_checkpoint"
FIELDS = ARMS["both"]
COHORT_COLUMNS = KEYS + ["origin_price", "actual_price", "spike_label", "run_id"]


def historical_channels(panel, data, windows):
    """Keep each covariate recorded at its own trade date, ending at the issue date."""
    for crop, group in data.groupby("item", sort=True):
        source = panel.loc[panel.item.eq(crop)].sort_values(DATE)
        pd.testing.assert_index_equal(pd.Index(group[DATE]), pd.Index(source[DATE]))
        values = source[FIELDS].to_numpy(dtype=np.float32, copy=True)
        weather_count = len(FIELDS) - len(DIFF_COLUMNS)
        assert np.isfinite(values[:, :weather_count]).all()
        for column, lag in enumerate((1, 3, 5, 7), start=weather_count):
            assert np.isnan(values[:lag, column]).all() and np.isfinite(values[lag:, column]).all()
            # At the start of the source there are too few prior trades for the difference.
            # Preserve the common training cohort using a neutral change, with no backfill.
            values[:lag, column] = 0.0
        positions = np.arange(WINDOW - 1, len(source))
        history = positions[:, None] + np.arange(1 - WINDOW, 1)
        frame_ids = group.idx.to_numpy()[positions]
        assert np.array_equal(values[positions], windows[frame_ids, -1, 1:])
        windows[frame_ids, :, 1:] = values[history]
        assert np.all(history <= positions[:, None])
    return windows


def load_cache(path, rows):
    with np.load(path) as cache:
        np.testing.assert_array_equal(cache["ids"], rows.idx.to_numpy())
        values = cache["output"]
    assert values.shape == (len(rows), 9) and np.isfinite(values).all()
    return values


def fit_and_score(quantiles, rows, held, split, cutoff, start):
    eligible = rows.loc[rows.history_start.ge(start) & rows.resolved_at.lt(cutoff)]
    query = held.loc[held.split.eq(split)]
    assert eligible.resolved_at.max() < query[DATE].min()
    cache = pd.DataFrame(quantiles, index=rows.idx)
    parts, fits = [], []
    for crop, crop_query in query.groupby("item", sort=True):
        train = eligible.loc[eligible.item.eq(crop)].copy()
        train["spike_label"] = train.target_price.ge(1.2 * train.origin_price).astype(float)
        assert train.spike_label.nunique() == 2
        forecast = adapt_timesfm(quantiles, rows, train, crop_query)
        score_direct = timesfm_direct(cache, train, crop_query)
        assert np.isfinite(forecast).all() and (forecast > 0).all()
        assert np.isfinite(score_direct).all() and ((score_direct >= 0) & (score_direct <= 1)).all()
        parts.append(crop_query.assign(forecast=forecast, score_direct=score_direct))
        fits.append(dict(split=split, item=crop, n=len(train),
                         first_origin=str(train[DATE].min().date()), last_target=str(train.resolved_at.max().date())))
    result = pd.concat(parts, ignore_index=True).sort_values(KEYS, ignore_index=True)
    pd.testing.assert_frame_equal(result[COHORT_COLUMNS], query[COHORT_COLUMNS].reset_index(drop=True))
    result["score_price"] = result.forecast / result.origin_price - 1
    return result, fits


def evaluate(quantiles, rows, held, period, variant, folder):
    frames = {}
    fits = []
    for split, cutoff in SPLITS.items():
        frames[split], audit = fit_and_score(quantiles, rows, held, split, cutoff, STARTS[period])
        fits.extend(audit)
    valid, test = frames["validation"], frames["test"]
    records, thresholds = [], []
    for route in ("price", "direct"):
        thresholds.extend(select_alerts(valid, test, "timesfm3", route, f"score_{route}", f"alert_{route}"))
        if variant in ("price_only", "repeated_covariates"):
            prior_root = PRIOR if route == "price" else PRIOR_DIRECT
            prior_arm = "base" if variant == "price_only" else "both"
            frozen = pd.read_csv(prior_root / "timesfm3" / period / prior_arm / "predictions.csv",
                                 parse_dates=KEYS[1:]).sort_values(KEYS, ignore_index=True)
            pd.testing.assert_frame_equal(frozen[KEYS], test[KEYS])
            np.testing.assert_allclose(frozen.score, test[f"score_{route}"], atol=1e-9, rtol=0)
            np.testing.assert_array_equal(frozen.alert, test[f"alert_{route}"])
        for item, subset in [("전체", test), *test.groupby("item", sort=True)]:
            result = metrics(subset, subset[f"score_{route}"].to_numpy(), subset[f"alert_{route}"].to_numpy(dtype=bool))
            records.append(dict(period=period, variant=variant, item=item, route=route, **result))
    count = len(test), int(test.spike_label.sum()), test.loc[test.spike_label.eq(1), ["item", "run_id"]].drop_duplicates().shape[0]
    assert len(valid) == 1191 and count == (1099, 126, 54)
    folder.mkdir(parents=True, exist_ok=True)
    valid.to_csv(folder / "validation_scores.csv", index=False, encoding="utf-8-sig")
    test.to_csv(folder / "test_scores.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(thresholds).to_csv(folder / "thresholds.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(fits).to_csv(folder / "fit_audit.csv", index=False, encoding="utf-8-sig")
    return records, valid, test


def budget_and_intervals(frames, output):
    budget, intervals = [], []
    for period, variants in frames.items():
        reference = variants["price_only"][1]
        weights = bootstrap_weights(reference)
        truth = reference.spike_label.to_numpy(dtype=bool)
        for route in ("price", "direct"):
            draws = {}
            for variant, (valid, test) in variants.items():
                pd.testing.assert_frame_equal(test[COHORT_COLUMNS], reference[COHORT_COLUMNS])
                field = f"score_{route}"
                scores = test[field].to_numpy()
                draws[variant] = boot_scores(truth, scores, test[f"alert_{route}"].to_numpy(dtype=bool), weights)
                quotas = valid.groupby("item").size() // 10
                top = np.zeros(len(test), dtype=bool)
                for crop, subset in test.groupby("item", sort=True):
                    chosen = subset.sort_values([field, DATE], ascending=[False, True]).head(quotas[crop])
                    top[chosen.index] = True
                assert int(top.sum()) == 116
                result = metrics(test, scores, top)
                budget.append(dict(period=period, variant=variant, route=route, **result))
            for before in ("price_only", "repeated_covariates"):
                for metric in ("ap", "f1"):
                    delta = draws["historical_covariates"][metric] - draws[before][metric]
                    lo, hi = np.nanquantile(delta, [0.025, 0.975])
                    intervals.append(dict(period=period, route=route, before=before, metric=metric,
                                          lower_95=lo, upper_95=hi))
    pd.DataFrame(budget).to_csv(output / "equal_116_alerts.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(intervals).to_csv(output / "paired_28day_intervals.csv", index=False, encoding="utf-8-sig")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    panel, manifest = load_diff_panel()
    data, windows, held = prepare(panel, cohorts(), FIELDS)
    rows = data.loc[data.history_start.notna() & data.target_price.notna() & data[DATE].le(held[DATE].max())]
    assert args.checkpoint.is_dir() and len(rows) == 13175
    args.out.mkdir(parents=True, exist_ok=True)
    base = load_cache(PRIOR / "timesfm_pretrained_base.npz", rows)
    repeated = load_cache(PRIOR / "timesfm_pretrained_both.npz", rows)
    windows = historical_channels(panel, data, windows)
    scope = windows[rows.idx.to_numpy()]
    assert np.isfinite(scope).all()
    test_covariates = windows[held.loc[held.split.eq("test"), "idx"].to_numpy(), :, 1:]
    variable_windows = (np.ptp(test_covariates, axis=1) > 0).sum(axis=0)
    start = time.perf_counter()
    varying = timesfm_outputs(windows, rows, args.out / "varying_quantiles.npz", str(args.checkpoint), args.device)
    assert varying.shape == base.shape and np.isfinite(varying).all()
    assert not np.array_equal(varying, repeated)
    stats, frames = [], {}
    for period in STARTS:
        frames[period] = {}
        for variant, quantiles in (
            ("price_only", base), ("repeated_covariates", repeated), ("historical_covariates", varying),
        ):
            records, valid, test = evaluate(quantiles, rows, held, period, variant, args.out / period / variant)
            stats.extend(records)
            frames[period][variant] = (valid, test)
    compared = pd.DataFrame(stats)
    compared.to_csv(args.out / "metrics.csv", index=False, encoding="utf-8-sig")
    overall = compared.loc[compared.item.eq("전체")].copy()
    overall.to_csv(args.out / "comparison_overall.csv", index=False, encoding="utf-8-sig")
    budget_and_intervals(frames, args.out)
    (args.out / "protocol.json").write_text(json.dumps({
        "dataset_sha256": manifest["sha256"],
        "checkpoint_config_sha256": hashlib.sha256((args.checkpoint / "config.json").read_bytes()).hexdigest(),
        "checkpoint_cached_revision_checked": "297aa8f81ab7e152fa70c00de64e2da596d50572",
        "timesfm_implementation_version": "3.0.2, upstream 918df02c9d366b2145bc5876135fa2131d3ed2a6",
        "channels": FIELDS, "window_trading_observations": WINDOW,
        "forecast_contexts": len(rows),
        "test_windows_with_within_channel_variation": dict(zip(FIELDS, variable_windows.tolist(), strict=True)),
        "history": "per-trade covariates at each observed date, through the issue date",
        "weather": "source weather summaries ending three days before each trade observation",
        "missing": "initial price differences with insufficient preceding trades filled with zero; no backward filling",
        "query": "frozen validation 1,191, test 1,099 rows including 126 spikes in 54 crop-specific episodes",
        "direct_target": "price at exactly t+7 calendar days at least 1.20 times issue price",
        "adaptation": "same price Ridge residual and direct logistic fits on the nine quantiles of forecast step 7",
        "training_boundary": "target prices observed strictly before each split cutoff",
        "threshold": "same 2025 nonspike 10% upper limit, separately by route, variant, period, crop",
        "equal_116_alerts": "retrospective highest 29 scores per crop; ties favor earlier issue dates",
        "paired_intervals": "2,000 draws of common 28-calendar-day blocks with fitted models and thresholds fixed",
        "comparison_check": "scores and alert flags of previous base and repeated arms regenerated from cached quantiles and checked",
        "elapsed_seconds_for_this_invocation": time.perf_counter() - start,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(overall[["period", "variant", "route", "ap", "roc_auc", "f1", "alerts", "tp", "fp",
                   "detected_episodes"]].round(5).to_string(index=False), flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=4):
        main()
