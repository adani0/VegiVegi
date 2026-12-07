"""Cross the two historical cutoff vectors with the two price-return score runs."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "model_results/four_crop_exact7_factorial_v01"
OUT = ROOT / "model_results/four_crop_exact7_threshold_cross_v01"
MODELS = ("arima", "sarima", "xgboost", "neuralprophet", "fno", "qwen", "timesfm3")
ARMS = ("base", "weather", "diff", "both")
HISTORIES = ("short", "long")
KEYS = ["item", "경매일자"]
SHARED = KEYS + ["resolved_at", "spike_label", "run_id", "origin_price", "actual_price"]
F1_SCORES = ("f1_ss", "f1_sl", "f1_ls", "f1_ll")


def load_run(directory):
    val, test = [
        pd.read_csv(directory / filename, float_precision="round_trip").sort_values(KEYS, ignore_index=True)
        for filename in ("validation_raw.csv", "predictions.csv")
    ]
    threshold = pd.read_csv(directory / "thresholds.csv", float_precision="round_trip").set_index("item")
    prior = pd.read_csv(directory / "metrics.csv", float_precision="round_trip").set_index("item")
    val["score"] = val.forecast / val.origin_price - 1
    np.testing.assert_allclose(test.score, test.forecast / test.origin_price - 1, rtol=0, atol=1e-12)
    assert len(val) == 1191 and int(val.spike_label.sum()) == 133 and val.resolved_at.max() == "2025-12-31"
    assert len(test) == 1099 and int(test.spike_label.sum()) == 126 and test[KEYS[1]].min() == "2026-01-01"
    for item, rows in val.loc[val.spike_label.eq(0)].groupby("item"):
        negatives = np.sort(rows.score.to_numpy())[::-1]
        cut = float(threshold.loc[item, "threshold"])
        budget = len(negatives) // 10
        assert cut == np.nextafter(negatives[budget], np.inf)
        assert int((negatives >= cut).sum()) <= budget
    return val, test, threshold.threshold, prior


def score_cross(frame, thresholds):
    return frame.score.ge(frame.item.map(thresholds))


def confusion_scores(frame, alarm):
    positive = frame.spike_label.eq(1)
    tp = int((positive & alarm).sum())
    fp = int((~positive & alarm).sum())
    fn = int((positive & ~alarm).sum())
    tn = int((~positive & ~alarm).sum())
    return {
        "n": len(frame), "actual_spikes": tp + fn, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "alerts": tp + fp, "f1": 2 * tp / (2 * tp + fp + fn),
        "fpr": fp / (fp + tn),
        "detected_episodes": len(frame.loc[positive & alarm, ["item", "run_id"]].drop_duplicates()),
    }


def compare_cell(model, arm, reference, original_cells):
    runs = {history: load_run(SOURCE / model / history / arm) for history in HISTORIES}
    rows = []
    outcomes = {}
    for score_history, (val, test, _, prior) in runs.items():
        pd.testing.assert_frame_equal(val[SHARED], reference[0], check_exact=False, rtol=0, atol=1e-9)
        pd.testing.assert_frame_equal(test[SHARED], reference[1], check_exact=False, rtol=0, atol=1e-9)
        for cutoff_history, (_, _, threshold, _) in runs.items():
            val_alert, test_alert = score_cross(val, threshold), score_cross(test, threshold)
            if score_history == cutoff_history:
                np.testing.assert_array_equal(test_alert, test.alert)
                original_cells.append((model, arm, score_history))
            for item, frame in [("전체", test), *test.groupby("item", sort=True)]:
                validation = val if item == "전체" else val.loc[val.item.eq(item)]
                va_scores = confusion_scores(validation, val_alert.loc[validation.index])
                te_scores = confusion_scores(frame, test_alert.loc[frame.index])
                row = dict(model=model, arm=arm, score_history=score_history, cutoff_history=cutoff_history,
                           item=item, **te_scores, validation_fp=va_scores["fp"],
                           validation_negatives=va_scores["fp"]+va_scores["tn"], validation_fpr=va_scores["fpr"])
                if score_history == cutoff_history:
                    for metric in ("tp", "fp", "fn", "tn", "alerts", "detected_episodes"):
                        assert te_scores[metric] == prior.at[item, metric]
                    np.testing.assert_allclose(te_scores["f1"], prior.at[item, "f1"], rtol=0, atol=1e-12)
                rows.append(row)
                if item == "전체":
                    outcomes[score_history[0], cutoff_history[0]] = te_scores["f1"]
    ss, sl, ls, ll = (outcomes[key] for key in (("s", "s"), ("s", "l"), ("l", "s"), ("l", "l")))
    score_under_short, score_under_long = ls - ss, ll - sl
    cutoff_under_short, cutoff_under_long = sl - ss, ll - ls
    score_part = (score_under_short + score_under_long) / 2
    cutoff_part = (cutoff_under_short + cutoff_under_long) / 2
    assert np.isclose(score_part + cutoff_part, ll - ss, rtol=0, atol=1e-12)
    contrasts = dict(
        model=model, arm=arm, **dict(zip(F1_SCORES, (ss, sl, ls, ll), strict=True)), joint=ll-ss,
        scores_long_minus_short_cutoff_short=score_under_short,
        scores_long_minus_short_cutoff_long=score_under_long,
        cutoff_long_minus_short_scores_short=cutoff_under_short,
        cutoff_long_minus_short_scores_long=cutoff_under_long,
        symmetric_score_component=score_part, symmetric_cutoff_component=cutoff_part,
        interaction=score_under_long-score_under_short,
    )
    return rows, contrasts


def summary_table(contrasts):
    rows = []
    for name in contrasts.columns.difference(["model", "arm", *F1_SCORES], sort=False):
        values = contrasts[name]
        rows.append(dict(contrast=name, n=len(values), positive=int(values.gt(1e-12).sum()),
                         zero=int(values.abs().le(1e-12).sum()), negative=int(values.lt(-1e-12).sum()),
                         mean=values.mean(), median=values.median(),
                         q25=values.quantile(.25, interpolation="linear"),
                         q75=values.quantile(.75, interpolation="linear"), minimum=values.min(),
                         maximum=values.max()))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    reference = tuple(frame[SHARED] for frame in load_run(SOURCE / "arima" / "short" / "base")[:2])
    metrics, contrasts, original_cells = [], [], []
    for model in MODELS:
        for arm in ARMS:
            rows, row = compare_cell(model, arm, reference, original_cells)
            metrics.extend(rows)
            contrasts.append(row)
    assert len(metrics) == 560 and len(contrasts) == 28 and len(original_cells) == 56
    args.out.mkdir(parents=True, exist_ok=False)
    contrasts = pd.DataFrame(contrasts)
    summary = summary_table(contrasts)
    pd.DataFrame(metrics).to_csv(args.out / "crossed_metrics.csv", index=False, encoding="utf-8-sig")
    contrasts.to_csv(args.out / "f1_contrasts.csv", index=False, encoding="utf-8-sig")
    summary.to_csv(args.out / "f1_contrast_summary.csv", index=False, encoding="utf-8-sig")
    protocol = {
        "source": str(SOURCE.relative_to(ROOT)), "route": "price return only", "pairs": 28,
        "calibration": "each 2025 validation run's archived four-crop numeric return cutoffs",
        "test": "shared 1099 observations in 2026; no refit or label-based threshold selection",
        "verified_original_configurations": len(original_cells),
        "interpretation": "historical fixed-cutoff sensitivity and arithmetic F1 decomposition",
        "crossed_limit": "a cutoff from a different score run need not preserve its 2025 false-positive cap",
    }
    (args.out / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    print(summary.round(6).to_string(index=False))


if __name__ == "__main__":
    main()
