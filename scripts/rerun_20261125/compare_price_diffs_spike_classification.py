"""Compare before/after difference features at the same 20% spike threshold."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from check_price_diffs_exact7_spike20 import THRESHOLD, average_precision, episode_count
from freeze_exact7_weather_panel import CROPS
from summarize_price_diffs_2026 import KEYS, PRICES, READ, checked_predictions


MODELS = ("arima", "sarima", "neuralprophet", "xgboost", "qwen", "fno")
LABEL = "actual_spike_20"


def roc(actual, scores):
    groups = (pd.DataFrame({"score": scores, "actual": actual.astype(int)})
              .groupby("score", sort=True).actual.agg(["sum", "count"]).iloc[::-1])
    positive = int(actual.sum())
    negative = len(actual) - positive
    assert positive > 0 and negative > 0
    tp = np.r_[0, groups["sum"].cumsum().to_numpy()]
    fp = np.r_[0, (groups["count"] - groups["sum"]).cumsum().to_numpy()]
    fpr, tpr = fp / negative, tp / positive
    area = float(np.trapezoid(tpr, fpr))
    rank = scores.rank(method="average")
    rank_area = (rank[actual].sum() - positive * (positive + 1) / 2) / (positive * negative)
    np.testing.assert_allclose(area, rank_area, rtol=0, atol=1e-14)
    return pd.DataFrame({"threshold": np.r_[np.inf, groups.index.to_numpy()],
                         "fpr": fpr, "tpr": tpr}), area


def classify(frame, price_column):
    actual = frame[LABEL]
    scores = frame[price_column] / frame.origin_price - 1
    alert = frame[price_column].ge(THRESHOLD * frame.origin_price)
    tp = int((actual & alert).sum())
    fp = int((~actual & alert).sum())
    fn = int((actual & ~alert).sum())
    tn = int((~actual & ~alert).sum())
    assert tp + fp + fn + tn == len(frame)
    recall = tp / (tp + fn)
    specificity = tn / (tn + fp)
    points, auc = roc(actual, scores)
    stats = {
        "n": len(frame), "actual_spike_days": tp + fn, "actual_nonspike_days": tn + fp,
        "alerts": tp + fp, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "detected_episodes": episode_count(frame.loc[actual & alert]),
        "recall": recall, "accuracy": (tp + tn) / len(frame), "roc_auc": auc,
        "f1": 2 * tp / (2 * tp + fp + fn),
        "precision": tp / (tp + fp) if tp + fp else np.nan,
        "specificity": specificity, "balanced_accuracy": (recall + specificity) / 2,
        "ap": average_precision(actual, scores), "max_predicted_change": scores.max(),
    }
    return points, stats


def load_predictions(root):
    daily = root / "spike20_point_forecasts_v01" / "daily_predictions.csv"
    book = pd.read_csv(daily, **READ).sort_values(KEYS, ignore_index=True)
    assert len(book) == 1099 and not book.duplicated(KEYS).any()
    assert book[LABEL].eq(book.actual_price.ge(THRESHOLD * book.origin_price)).all()
    assert book[LABEL].eq(book.run_id.ge(0)).all()
    assert (book.resolved_at - book[KEYS[1]]).eq(pd.Timedelta(days=7)).all()
    qwen_path = root / "qwen_no_added_diffs" / "predictions.csv"
    control = checked_predictions(qwen_path, book)
    column = "qwen_no_added_diffs" if "qwen_no_added_diffs" in control else "qwen"
    book["qwen_no_added_diffs"] = control[column]
    columns = [*MODELS, *(f"{m}_no_added_diffs" for m in MODELS)]
    assert np.isfinite(book[columns].to_numpy()).all() and book[columns].gt(0).all().all()
    verify_qwen_protocols(root)
    return book


def verify_qwen_protocols(root):
    before = json.loads((root / "qwen_no_added_diffs/protocol.json").read_text(encoding="utf-8"))
    after = json.loads((root / "qwen/protocol.json").read_text(encoding="utf-8"))
    for key in ("model_snapshot", "target", "scope", "training_rows", "test_rows", "train_first_origin",
                "last_train_target", "test_first_origin", "test_last_origin", "market_inputs",
                "weather_inputs", "calendar_inputs", "epochs_preassigned", "validation_or_test_used_for_fit",
                "lora_rank", "adapter_lr", "head_lr", "batch_size", "seed", "dataset_sha256", "cohort_sha256"):
        if before[key] != after[key]:
            raise ValueError(f"Qwen training protocol mismatch: {key}")
    assert not before["difference_inputs"] and len(after["difference_inputs"]) == 4


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--runs", type=Path, required=True)
    args = cli.parse_args()
    book = load_predictions(args.runs)
    assert int(book[LABEL].sum()) == 126 and episode_count(book.loc[book[LABEL]]) == 54
    metrics, curves = [], []
    for item, frame in [("전체", book), *((crop, book.loc[book.item.eq(crop)]) for crop in CROPS)]:
        for model in MODELS:
            for variant, column in (("without_diffs", f"{model}_no_added_diffs"), ("with_diffs", model)):
                points, stats = classify(frame, column)
                ids = {"item": item, "model": model, "variant": variant}
                metrics.append({**ids, **stats})
                curves.append(points.assign(**ids, auc=stats["roc_auc"]))
    _, baseline = classify(book, "origin_price")
    np.testing.assert_allclose(baseline["roc_auc"], .5, rtol=0, atol=1e-15)
    wide = pd.DataFrame(metrics)
    cols = ["recall", "accuracy", "roc_auc", "f1", "ap", "precision", "detected_episodes", "alerts", "tp", "fp"]
    left = wide.loc[wide.variant.eq("without_diffs")].set_index(["item", "model"])[cols]
    right = wide.loc[wide.variant.eq("with_diffs")].set_index(["item", "model"])[cols]
    comparison = left.add_suffix("_before").join(right.add_suffix("_after"), validate="one_to_one")
    for key in cols:
        comparison[f"{key}_delta"] = comparison[f"{key}_after"] - comparison[f"{key}_before"]
    out = args.runs / "spike20_paired_v02"
    out.mkdir(exist_ok=False)
    wide.to_csv(out / "metrics.csv", index=False, encoding="utf-8-sig")
    comparison.reset_index().to_csv(out / "comparison.csv", index=False, encoding="utf-8-sig")
    pd.concat(curves, ignore_index=True).to_csv(out / "roc_points.csv", index=False, encoding="utf-8-sig")
    book[KEYS + PRICES + [LABEL, "run_id", *MODELS, *(f"{m}_no_added_diffs" for m in MODELS)]].to_csv(
        out / "matched_prices.csv", index=False, encoding="utf-8-sig"
    )
    (out / "protocol.json").write_text(json.dumps({
        "evaluation_rows": len(book), "positive_rows": 126, "negative_rows": len(book) - 126,
        "actual_spike_episodes": 54, "horizon": "exact 7 calendar days",
        "threshold_metrics": "predicted price >= 1.2 times issue price", "roc_score": "predicted price / issue price - 1",
        "control": "same 2026 cohort and candidate settings, fitted separately with the four new differences excluded",
        "zero_alert_f1": "zero if no true alerts; precision undefined if there are no alerts",
        "persistence": {key: None if pd.isna(value) else value for key, value in baseline.items()},
    }, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(wide.loc[wide.item.eq("전체"), ["model", "variant", "tp", "fp", "fn", "tn", *cols[:4]]]
          .round(5).to_string(index=False))


if __name__ == "__main__":
    main()
