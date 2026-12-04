"""Check the fixed 20% experiment and resample paired pre/post metric differences."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


DATE = "경매일자"
MODELS = ("arima", "sarima", "neuralprophet", "xgboost", "qwen", "fno")
METRICS = ("roc_auc", "f1", "recall", "accuracy", "ap")
BLOCK_LENGTHS = (14, 28)
DRAWS = 4000
SEED = 83


def block_weights(dates, length):
    """Apply the same sampled calendar blocks to both arms and all crops."""
    offsets = (dates - dates.min()).dt.days.to_numpy()
    _, block = np.unique(offsets // length, return_inverse=True)
    size = block.max() + 1
    choices = np.random.default_rng(SEED).integers(size, size=(DRAWS, size))
    counts = np.zeros((DRAWS, size), dtype=np.int16)
    np.add.at(counts, (np.arange(DRAWS)[:, None], choices), 1)
    return counts[:, block]


def weighted_metrics(weights, positive, alerts, scores):
    positives = weights @ positive.astype(np.int16)
    negatives = weights @ (~positive).astype(np.int16)
    tp = weights @ (positive & alerts).astype(np.int16)
    fp = weights @ (~positive & alerts).astype(np.int16)
    tn = negatives - fp
    total = positives + negatives
    valid = (positives > 0) & (negatives > 0)

    order = np.argsort(-scores, kind="stable")
    sorted_scores = scores[order]
    group_starts = np.r_[0, np.flatnonzero(sorted_scores[1:] != sorted_scores[:-1]) + 1]
    ordered_weights = weights[:, order]
    sorted_positive = positive[order]
    added_positive = np.add.reduceat(ordered_weights * sorted_positive, group_starts, axis=1)
    added_negative = np.add.reduceat(ordered_weights * ~sorted_positive, group_starts, axis=1)
    cumulative_positive = np.cumsum(added_positive, axis=1)
    cumulative_negative = np.cumsum(added_negative, axis=1)

    # Trapezoids award half credit for a tied positive/negative pair.
    auc_numerator = ((cumulative_positive - 0.5 * added_positive) * added_negative).sum(axis=1)
    ranked_total = cumulative_positive + cumulative_negative
    ranked_precision = np.divide(cumulative_positive, ranked_total,
                                 out=np.zeros_like(ranked_total, dtype=float), where=ranked_total > 0)
    ap_numerator = (ranked_precision * added_positive).sum(axis=1)
    return np.column_stack((
        np.divide(auc_numerator, positives.astype(float) * negatives,
                  out=np.full(len(weights), np.nan), where=valid),
        np.divide(2 * tp, tp + fp + positives, out=np.zeros(len(weights)), where=tp + fp + positives > 0),
        np.divide(tp, positives, out=np.full(len(weights), np.nan), where=positives > 0),
        (tp + tn) / total,
        np.divide(ap_numerator, positives, out=np.full(len(weights), np.nan), where=positives > 0),
    ))


def audit_cohort(rows):
    assert len(rows) == 1099
    assert not rows.duplicated(["item", DATE]).any()
    assert (rows.resolved_at - rows[DATE]).eq(pd.Timedelta(days=7)).all()
    positive = rows.actual_price.ge(1.20 * rows.origin_price)
    assert positive.equals(rows.actual_spike_20)
    assert positive.sum() == 126
    assert rows.loc[positive, ["item", "run_id"]].drop_duplicates().shape[0] == 54
    assert rows.run_id.ge(0).eq(positive).all()
    return positive.to_numpy()


def compare(rows, positive, official):
    point_weights = np.ones((1, len(rows)), dtype=np.int16)
    weights = {length: block_weights(rows[DATE], length) for length in BLOCK_LENGTHS}
    records = []
    for model in MODELS:
        point, resampled = {}, {}
        for variant, column in (("without_diffs", f"{model}_no_added_diffs"), ("with_diffs", model)):
            prices = rows[column].to_numpy()
            origin = rows.origin_price.to_numpy()
            assert np.isfinite(prices).all() and (prices > 0).all()
            scores = prices / origin - 1
            alerts = prices >= 1.20 * origin
            measured = weighted_metrics(point_weights, positive, alerts, scores)[0]
            existing = official.loc[(model, variant)]
            np.testing.assert_allclose(measured, existing[list(METRICS)].to_numpy(dtype=float), rtol=0, atol=1e-12)
            np.testing.assert_array_equal(
                [(positive & alerts).sum(), (~positive & alerts).sum(),
                 (positive & ~alerts).sum(), (~positive & ~alerts).sum()],
                existing[["tp", "fp", "fn", "tn"]].to_numpy(),
            )
            detected = rows.loc[positive & alerts, ["item", "run_id"]].drop_duplicates().shape[0]
            assert detected == existing.detected_episodes
            point[variant] = measured
            resampled[variant] = {length: weighted_metrics(weight, positive, alerts, scores)
                                  for length, weight in weights.items()}
        for length in BLOCK_LENGTHS:
            deltas = resampled["with_diffs"][length] - resampled["without_diffs"][length]
            for j, metric in enumerate(METRICS):
                valid = deltas[np.isfinite(deltas[:, j]), j]
                low, high = np.quantile(valid, [.025, .975])
                before, after = point["without_diffs"][j], point["with_diffs"][j]
                records.append({"model": model, "metric": metric, "block_days": length, "draws": DRAWS,
                                "valid_draws": len(valid), "before": before, "after": after,
                                "after_minus_before": after - before, "lower_95": low, "upper_95": high})
    return pd.DataFrame(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Existing spine and matched price forecasts")
    parser.add_argument("--reference", required=True, type=Path, help="Published per-item metrics CSV")
    parser.add_argument("--out", required=True, type=Path, help="Paired metric intervals CSV")
    args = parser.parse_args()
    rows = pd.read_csv(args.input, parse_dates=[DATE, "resolved_at"], float_precision="round_trip")
    positive = audit_cohort(rows)
    official = pd.read_csv(args.reference, float_precision="round_trip").query("item == '전체'")
    official = official.set_index(["model", "variant"])
    assert official.index.is_unique
    results = compare(rows, positive, official)
    results.to_csv(args.out, index=False, encoding="utf-8-sig")
    print(f"Verified {len(official)} model/arm point results, {len(rows)} rows, "
          f"{positive.sum()} positives, 54 crop-specific episodes.")
    print(results.query("block_days == 28").to_string(index=False, float_format="{:.5f}".format))


if __name__ == "__main__":
    main()
