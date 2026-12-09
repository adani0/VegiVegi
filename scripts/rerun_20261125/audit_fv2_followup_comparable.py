"""Re-score follow-up experiments on the identical fv2 cohort and 29 alerts per crop."""
from __future__ import annotations

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "model_results"
OUT = RESULTS / "fv2_next_summary"
DATE = "경매일자"
KEY = ["item", DATE, "resolved_at"]
IDENTITY = [*KEY, "spike_label", "run_id"]
N_PER_CROP = 29


def read(path):
    return pd.read_csv(path, parse_dates=KEY[1:])


def keys(frame):
    return frame[IDENTITY].sort_values(KEY, ignore_index=True)


def replay(frame):
    y = frame.spike_label.to_numpy(bool)
    score = frame.score.to_numpy(float)
    n = len(y)
    picked = frame.sort_values(["item", "score", DATE], ascending=[True, False, True])
    picked = picked.groupby("item", sort=False).head(N_PER_CROP)
    picked_labels = picked.spike_label.to_numpy(bool)
    tp = int(picked_labels.sum())
    alerts = len(picked)
    assert alerts == N_PER_CROP * frame.item.nunique()
    ap = average_precision_score(y, score)
    labels = picked.loc[picked_labels]
    return {"n": n, "spikes": int(y.sum()), "alerts": alerts, "ap": ap,
            "roc_auc": roc_auc_score(y, score), "precision": tp / alerts,
            "recall": tp / y.sum(), "f1": 2 * tp / (alerts + y.sum()),
            "tp": tp, "fp": alerts - tp, "accuracy": (n - y.sum() - alerts + 2 * tp) / n,
            "detected": len(labels[["item", "run_id"]].drop_duplicates())}


def whole_group(path, fields, *, where=None):
    f = read(path)
    if where is not None:
        f = where(f)
    for candidate, rows in f.groupby(fields, sort=False):
        yield "|".join(candidate if isinstance(candidate, tuple) else (candidate,)), rows


def cases():
    original = ("arima", "sarima", "xgboost", "neuralprophet", "fno", "qwen", "timesfm3")
    for route, model, period, arm in product(("price", "direct"), original, ("short", "long"),
                                            ("base", "weather", "diff", "both")):
        root = "four_crop_exact7_factorial_v01" if route == "price" else "four_crop_exact7_factorial_direct_v01"
        path = RESULTS / root / model / period / arm / "test_raw.csv"
        frame = read(path)
        if route == "price":
            frame = frame.assign(score=frame.forecast / frame.origin_price - 1)
        yield "fv2_original", "|".join((route, model, period, arm)), path, frame
    path = RESULTS / "fv2_next_np_retrain" / "test_scores.csv"
    neuralprophet = read(path)
    for variant in ("incumbent", "relative", "shape", "shape_calendar", "shape_market", "incumbent_3_seeds"):
        yield "np_retrain", variant, path, neuralprophet.assign(score=neuralprophet[variant])
    fixed = ("distribution_rank", "multitask", "tabpfn", "calendar", "neuralprophet_seed_combine")
    for experiment in fixed:
        path = RESULTS / f"fv2_next_{experiment}"
        for f in sorted(path.glob("test_*.csv")):
            if f.name == "test_metrics.csv":
                continue
            yield experiment, f.stem.removeprefix("test_"), f, read(f)
    for experiment, filename, fields, which in (
        ("score_ensemble", "predictions.csv", ["scope", "candidate"], lambda f: f.loc[f.split.eq("test")]),
        ("seasonal_market", "predictions.csv", "candidate", lambda f: f.loc[f.split.eq("test")]),
        ("weather_preprocess", "test_scores.csv", ["model", "weather"], None),
    ):
        path = RESULTS / f"fv2_next_{experiment}" / filename
        for name, score in whole_group(path, fields, where=which):
            yield experiment, name, path, score
    for period, mode in product(("short", "long"), ("price_only", "repeated_covariates", "historical_covariates")):
        path = RESULTS / "fv2_next_timesfm" / period / mode / "test_scores.csv"
        data = read(path)
        for route in ("price", "direct"):
            yield "timesfm", "|".join((period, mode, route)), path, data.assign(score=data[f"score_{route}"])
    for model in ("arima", "neuralprophet"):
        path = RESULTS / "fv2_next_residual_tail" / model / "test_scores.csv"
        data = read(path)
        for variant in ("point_return", "empirical", "volatility_scaled", "similarity_weighted"):
            yield "residual_tail", f"{model}|{variant}", path, data.assign(score=data[variant])


def main():
    OUT.mkdir(exist_ok=True)
    anchor = read(RESULTS / "fv2_next_distribution_rank/test_fv2_direct_neuralprophet_both.csv")
    reference = keys(anchor)
    assert len(reference) == 1099 and reference.spike_label.sum() == 126
    assert (reference.resolved_at - reference[DATE]).eq(pd.Timedelta(days=7)).all()
    metrics, audit = [], []
    for experiment, variant, path, frame in cases():
        if len(frame) != len(reference):
            raise ValueError(f"{path} / {variant}: {len(frame)} rows expected {len(reference)}")
        pd.testing.assert_frame_equal(keys(frame), reference, check_dtype=False, obj=f"{experiment}/{variant}")
        assert np.isfinite(frame.score).all()
        for item, subset in [("전체", frame), *frame.groupby("item", sort=True)]:
            metrics.append({"experiment": experiment, "candidate": variant, "item": item, **replay(subset)})
        audit.append({"experiment": experiment, "candidate": variant, "exact_keys": True,
                      "labels_and_episode_ids_identical": True, "rows": len(frame),
                      "source": str(path.relative_to(ROOT)).replace("\\", "/")})
    pd.DataFrame(metrics).to_csv(OUT / "matched_comparison_2026.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(audit).to_csv(OUT / "cohort_audit.csv", index=False, encoding="utf-8-sig")
    print(f"Replayed {len(audit)} score sets against identical issue dates, targets, labels and episode IDs.")


if __name__ == "__main__":
    main()

