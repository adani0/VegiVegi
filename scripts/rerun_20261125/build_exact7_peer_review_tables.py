"""Build manuscript tables and cross-check temporal boundaries from the review rerun."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from build_exact7_price_paper_tables import CROPS, DATE, LABELS, block_range, emit


ROOT = Path(__file__).resolve().parents[2] / "model_results/four_crop_exact7_peer_review_v02"
MATCHED_LABELS = {
    "lightgbm_return_market": "LightGBM 변화율",
    "lightgbm_return_weather": "LightGBM 변화율+기상",
    "fno_level_market": "FNO 수준",
    "fno_level_weather": "FNO 수준+기상",
    "fno_matched_return_market": "FNO 변화율",
    "fno_matched_return_weather": "FNO 변화율+기상",
}
EVENT_LABELS = {"historical_rate": "과거 급등률", "lr_market": "로지스틱",
                "lr_weather": "로지스틱+기상", "fno_tail_market": "FNO",
                "fno_tail_weather": "FNO+기상"}
TARGET_PAIRS = (
    ("lightgbm", "market", "lightgbm_market", "lightgbm_return_market"),
    ("lightgbm", "weather", "lightgbm_weather", "lightgbm_return_weather"),
    ("fno", "market", "fno_level_market", "fno_matched_return_market"),
    ("fno", "weather", "fno_level_weather", "fno_matched_return_weather"),
)


def target_ranges(stats):
    for crop in CROPS:
        rows = pd.read_csv(ROOT / f"{crop}_price_predictions.csv", parse_dates=[DATE], float_precision="round_trip")
        for model, arm, level, change in TARGET_PAIRS:
            delta = (rows[change] - rows.actual_price).abs() - (rows[level] - rows.actual_price).abs()
            mean = delta.mean()
            expected = stats.loc[(crop, "all", change), "mae"] - stats.loc[(crop, "all", level), "mae"]
            # Exported quantile predictions omit trailing float32 digits.
            np.testing.assert_allclose(mean, expected, rtol=0, atol=1e-4)
            for length in (14, 28):
                lo, hi = block_range(rows, delta, np.ones(len(rows)), length, np.random.default_rng(83))
                yield {"item": crop, "model": model, "input": arm, "block_days": length,
                       "mean": mean, "lower": lo, "upper": hi}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    stats = pd.read_csv(ROOT / "price_metrics.csv").set_index(["item", "group", "model"]).sort_index()
    events = pd.read_csv(ROOT / "event_metrics.csv").set_index(["item", "model"])
    flow = pd.read_csv(ROOT / "evaluation_flow.csv").set_index("item")
    fits = pd.read_csv(ROOT / "fit_audit.csv", parse_dates=["last_train_target", "quarter", "first_test"])
    audit = pd.read_csv(ROOT / "event_calibration_audit.csv", parse_dates=["last_calibration_target", "last_threshold_target"])
    assert len(fits) == 80 and fits.last_train_target.lt(fits.quarter).all()
    assert (audit.threshold_false <= np.floor(.10 * audit.threshold_negatives)).all()
    assert (audit.last_calibration_target.dt.year < audit.year).all()
    assert (audit.last_threshold_target.dt.year < audit.year).all()
    assert flow.evaluated.sum() == 5985
    parts = []

    def mae(crop, group, model):
        return stats.loc[(crop, group, model), "mae"]

    parts.append(emit("FlowRows", [[crop, *(f"{int(flow.loc[crop,key]):,}" for key in flow.columns)]
                                  for crop in CROPS] + [["전체", *(f"{int(flow[key].sum()):,}" for key in flow.columns)]]))
    parts.append(emit("ShiftRows", [[crop, *(f"{mae(crop, group, m):.1f}" for group in ("all", "spike_20")
                                            for m in ("carry", "fixed_up_10", "fno_weather"))] for crop in CROPS]))

    parts.append(emit("TargetRows", [
        [crop, *(f"{mae(crop,'all',level):.1f} / {mae(crop,'all',change):.1f}"
                 for _, _, level, change in TARGET_PAIRS)]
        for crop in CROPS
    ]))
    point_labels = LABELS | MATCHED_LABELS
    best_rows = []
    for crop in CROPS:
        by_model = stats.loc[(crop, "all"), "mae"].reindex(point_labels.keys())
        best = by_model.idxmin()
        carry = by_model["carry"]
        best_rows.append([crop, point_labels[best], f"{carry:.1f}", f"{by_model[best]:.1f}",
                          f"{100 * (1 - by_model[best] / carry):.1f}"])
    parts.append(emit("ReviewBestRows", best_rows))

    parts.append(emit("VolatilityRows", [
        [crop, int(stats.loc[(crop, "high_volatility", "carry"), "n"]),
         *(f"{mae(crop, group, 'fno_weather')-mae(crop,group,'carry'):+.1f}"
           for group in ("other_volatility", "high_volatility"))]
        for crop in CROPS
    ]))

    parts.append(emit("EventReviewRows", [
        [label, *(f"{events.loc[(crop,method), 'year_mean_ap']:.3f} / {events.loc[(crop,method),'brier']:.3f}"
                  for crop in CROPS)]
        for method, label in EVENT_LABELS.items()
    ]))
    parts.append(emit("EventReviewCountRows", [
        [crop, int(events.loc[(crop, "lr_market"), "episodes"]),
         *(f"{int(events.loc[(crop,method),'detected_episodes'])} / {int(events.loc[(crop,method),'false_alerts'])}"
           for method in EVENT_LABELS if method != "historical_rate")]
        for crop in CROPS
    ]))

    conditional_models = LABELS | MATCHED_LABELS
    notes = []
    for crop in CROPS:
        for threshold in (15, 20, 25, 30):
            group = f"spike_{threshold}"
            by_model = stats.loc[(crop, group), "mae"].reindex(conditional_models.keys())
            best_id = by_model.idxmin()
            notes.append([crop, threshold, int(stats.loc[(crop,group,"carry"),"n"]),
                          conditional_models[best_id], f"{by_model.min():.1f}"])
    parts.append(emit("ThresholdRows", notes))
    parts.append(emit("FullConditionalRows", [
        [label, *(f"{mae(crop,'non_spike_20',model):.1f} / {mae(crop,'spike_20',model):.1f}" for crop in CROPS)]
        for model, label in conditional_models.items()
    ]))
    annual = pd.read_csv(ROOT / "annual_price_metrics.csv").set_index(["item", "year", "model"])
    parts.append(emit("AnnualReviewRows", [
        [crop, *(f"{annual.loc[(crop,year,'fno_weather'),'mae']-annual.loc[(crop,year,'carry'),'mae']:+.1f}"
                 for year in range(2022, 2027))]
        for crop in CROPS
    ]))
    (args.out / "review_tables.tex").write_text("\n".join(parts), encoding="utf-8")
    pd.DataFrame(target_ranges(stats)).to_csv(args.out / "target_block_ranges.csv", index=False, encoding="utf-8-sig")
    print(events.round(4).to_string())


if __name__ == "__main__":
    main()
