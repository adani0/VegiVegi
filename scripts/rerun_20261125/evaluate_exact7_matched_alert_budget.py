"""Compare stored exact-seven-day forecasts at the same alert count per crop."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
INPUTS = {
    "price": ROOT / "model_results/four_crop_exact7_factorial_v01",
    "direct": ROOT / "model_results/four_crop_exact7_factorial_direct_v01",
}
OUT = ROOT / "model_results/four_crop_exact7_matched_alert_budget_v01"
DATE = "경매일자"
KEYS = ["item", DATE, "resolved_at"]
TARGETS = ["origin_price", "actual_price", "spike_label", "run_id"]
MODELS = ("arima", "sarima", "xgboost", "neuralprophet", "fno", "qwen", "timesfm3")
ARMS = ("base", "weather", "diff", "both")
PERIODS = ("short", "long")
RATES = (5, 10, 15, 20)
DRAWS = 2000
BLOCK_DAYS = 28
SEED = 20261205


def read_frame(path):
    frame = pd.read_csv(path, parse_dates=KEYS[1:], float_precision="round_trip")
    frame = frame.sort_values(KEYS, ignore_index=True)
    assert frame[KEYS].notna().all().all() and not frame.duplicated(KEYS[:2]).any(), path
    assert (frame.resolved_at - frame[DATE]).eq(pd.Timedelta(days=7)).all(), path
    return frame


def replay(folder, reference):
    frame = read_frame(folder / "predictions.csv")
    pd.testing.assert_frame_equal(frame[KEYS + TARGETS], reference)
    cutoffs = pd.read_csv(folder / "thresholds.csv", float_precision="round_trip").set_index("item")
    assert cutoffs.validation_false_positive_rate.le(0.10).all()
    assert cutoffs.last_validation_label.str.startswith("2025-").all()
    assert np.isfinite(frame.score).all()
    replayed = frame.score.ge(frame.item.map(cutoffs.threshold))
    np.testing.assert_array_equal(replayed, frame.alert)
    return frame


def resample_weights(reference, draws):
    date_blocks = (reference[DATE] - reference[DATE].min()).dt.days.to_numpy() // BLOCK_DAYS
    count = int(date_blocks.max()) + 1
    block_weights = np.random.default_rng(SEED).multinomial(
        count, np.full(count, 1 / count), size=draws
    )
    return block_weights[:, date_blocks], count


def top_budget(frame, indices, quotas, weights):
    """Hold the per-crop count fixed in both the sample and every replicate."""
    ranked = frame.iloc[indices].sort_values(["score", DATE], ascending=[False, True])
    order = ranked.index.to_numpy()
    y = ranked.spike_label.to_numpy(dtype=np.int64)
    scores = ranked.score.to_numpy()
    counts = weights[:, order]
    cumulative = counts.cumsum(axis=1)
    hits = (counts * y).cumsum(axis=1)
    assert cumulative[:, -1].min() >= max(quotas)
    draw = np.arange(len(weights))
    result = {}
    for k in quotas:
        stop = np.argmax(cumulative >= k, axis=1)
        # Repeated rows in a resampled block may straddle the final slot.
        tp_draws = hits[draw, stop] - (cumulative[draw, stop] - k) * y[stop]
        result[k] = (order[:k], tp_draws, bool(scores[k - 1] == scores[k]))
    return result


def metrics(reference, selected, n, positives):
    rows = reference.iloc[selected]
    hits = rows.loc[rows.spike_label.eq(1)]
    tp = len(hits)
    k = len(rows)
    fp = k - tp
    return {
        "alerts": k, "tp": tp, "fp": fp, "fn": positives - tp,
        "f1": 2 * tp / (positives + k),
        "recall": tp / positives, "precision": tp / k if k else 0.0,
        "fpr": fp / (n - positives),
        "detected_episodes": hits[["item", "run_id"]].drop_duplicates().shape[0],
    }


def paired_row(keys, short, long, interval):
    return {
        **keys,
        **{f"{metric}_short": value for metric, value in short.items()},
        **{f"{metric}_long": value for metric, value in long.items()},
        **{f"delta_{metric}": long[metric] - short[metric] for metric in short},
        "delta_f1_lower_95": interval[0], "delta_f1_upper_95": interval[1],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()

    first = INPUTS["price"] / "arima/short/base"
    calibration = read_frame(first / "validation_raw.csv")
    reference = read_frame(first / "predictions.csv")[KEYS + TARGETS]
    assert (len(calibration), int(calibration.spike_label.sum())) == (1191, 133)
    assert calibration[DATE].dt.year.eq(2025).all() and calibration.resolved_at.dt.year.eq(2025).all()
    assert (len(reference), int(reference.spike_label.sum())) == (1099, 126)
    assert reference[DATE].dt.year.eq(2026).all()
    assert reference.loc[reference.spike_label.eq(1), ["item", "run_id"]].drop_duplicates().shape[0] == 54
    y = reference.spike_label.to_numpy(dtype=np.int64)
    groups = reference.groupby("item", sort=True).indices
    validation_counts = calibration.groupby("item").size().to_dict()
    quotas = {rate: {crop: rate * validation_counts[crop] // 100 for crop in groups} for rate in RATES}
    weights, block_count = resample_weights(reference, DRAWS)
    positives_draws = weights @ y

    matched, original = [], []
    for (route, directory), model, arm in product(INPUTS.items(), MODELS, ARMS):
        frames = {
            period: replay(directory / model / period / arm, reference)
            for period in PERIODS
        }
        per_crop = {
            period: {
                crop: top_budget(frames[period], indices, [quotas[rate][crop] for rate in RATES], weights)
                for crop, indices in groups.items()
            }
            for period in PERIODS
        }
        original_metrics = {
            period: metrics(reference, np.flatnonzero(frames[period].alert), len(y), int(y.sum()))
            for period in PERIODS
        }
        original_f1_draws = {}
        for period in PERIODS:
            alert = frames[period].alert.to_numpy(dtype=np.int64)
            original_f1_draws[period] = 2 * (weights @ (y * alert)) / (positives_draws + weights @ alert)
        ids = {"route": route, "model": model, "arm": arm}
        original.append(paired_row(
            ids, original_metrics["short"], original_metrics["long"],
            np.quantile(original_f1_draws["long"] - original_f1_draws["short"], [0.025, 0.975]),
        ))

        for rate in RATES:
            pooled_indices, pooled_hits = {p: [] for p in PERIODS}, {p: [] for p in PERIODS}
            for crop, indices in groups.items():
                k = quotas[rate][crop]
                observations_draws = weights[:, indices]
                crop_positives = observations_draws @ y[indices]
                rows = {}
                draws = {}
                for period in PERIODS:
                    selected, hit_draws, cutoff_tied = per_crop[period][crop][k]
                    pooled_indices[period].append(selected)
                    pooled_hits[period].append(hit_draws)
                    rows[period] = {
                        **metrics(reference, selected, len(indices), int(y[indices].sum())),
                        "cutoff_tied": int(cutoff_tied),
                    }
                    draws[period] = 2 * hit_draws / (crop_positives + k)
                matched.append(paired_row(
                    {**ids, "rate_pct": rate, "item": crop, "quota": k},
                    rows["short"], rows["long"], np.quantile(draws["long"] - draws["short"], [0.025, 0.975]),
                ))

            total_k = sum(quotas[rate].values())
            totals = {
                period: metrics(reference, np.concatenate(pooled_indices[period]), len(y), int(y.sum()))
                for period in PERIODS
            }
            total_draws = {
                period: 2 * np.sum(pooled_hits[period], axis=0) / (positives_draws + total_k)
                for period in PERIODS
            }
            matched.append(paired_row(
                {**ids, "rate_pct": rate, "item": "전체", "quota": total_k},
                totals["short"], totals["long"],
                np.quantile(total_draws["long"] - total_draws["short"], [0.025, 0.975]),
            ))

    results = pd.DataFrame(matched)
    baseline = pd.DataFrame(original)
    expected = pd.read_csv(
        INPUTS["direct"] / "matched_metrics_overall.csv", float_precision="round_trip"
    ).query("period == 'long'").set_index(["model", "arm"])
    assert len(results) == 1120 and len(baseline) == 56
    assert results.alerts_short.eq(results.quota).all() and results.alerts_long.eq(results.quota).all()
    for row in baseline.itertuples():
        for metric in ("f1", "tp", "fp"):
            np.testing.assert_allclose(
                getattr(row, f"delta_{metric}"),
                expected.loc[(row.model, row.arm), f"{metric}_{row.route}_change_vs_short"],
                rtol=0, atol=1e-12,
            )

    summary = []
    baseline = baseline.assign(policy="original_2025_fpr", rate_pct=10)
    all_pairs = pd.concat([
        baseline, results.loc[results.item.eq("전체")].assign(policy="matched_2026_alert_count"),
    ])
    for (policy, route, rate), part in all_pairs.groupby(["policy", "route", "rate_pct"]):
        f1 = part.delta_f1
        summary.append({
            "policy": policy, "route": route, "rate_pct": rate, "pairs": len(part),
            "f1_up": int(f1.gt(1e-12).sum()), "f1_down": int(f1.lt(-1e-12).sum()),
            "f1_tied": int(f1.abs().le(1e-12).sum()), "delta_f1_median": f1.median(),
            "delta_tp_median": part.delta_tp.median(),
            "delta_fp_median": part.delta_fp.median(),
            "delta_alerts_median": part.delta_alerts.median(),
            "delta_detected_episodes_median": part.delta_detected_episodes.median(),
            "f1_interval_above_zero": int(part.delta_f1_lower_95.gt(0).sum()),
            "f1_interval_below_zero": int(part.delta_f1_upper_95.lt(0).sum()),
        })
    args.out.mkdir(parents=True, exist_ok=True)
    results.to_csv(args.out / "matched_budget_pairs.csv", index=False, encoding="utf-8-sig")
    baseline.to_csv(args.out / "original_policy_pairs.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(summary).to_csv(args.out / "summary.csv", index=False, encoding="utf-8-sig")
    metadata = {
        "validation_counts": validation_counts, "quotas": quotas, "primary_rate_pct": 10,
        "quota_rule": "floor(rate * 2025 validation rows per crop); all 2026 test scores ranked within crop",
        "tie_rule": "earlier issue date first; never use test labels to break score ties",
        "bootstrap": {"replicates": DRAWS, "block_days": BLOCK_DAYS, "blocks": block_count, "seed": SEED},
        "interpretation": "Retrospective ranking comparison at a common alert count, not a chronological alert policy.",
    }
    (args.out / "protocol.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    main()
