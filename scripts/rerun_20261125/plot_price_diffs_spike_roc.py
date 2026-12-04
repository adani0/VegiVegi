"""Plot paired ROC curves for exact-seven-calendar-day 20% price spikes."""
from argparse import ArgumentParser
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from plot_frozen_price_paper_diagnostics import chart_font


ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "model_results/four_crop_exact7_diffs_2026_v01/spike20_paired_v02"
COLORS = "#243247"
MODEL_STYLES = {
    "arima": ("ARIMA", "#3465a4", "-"),
    "sarima": ("SARIMA", "#8c64aa", (0, (5, 2))),
    "neuralprophet": ("NeuralProphet", "#9a6419", (0, (1, 1.7))),
    "xgboost": ("XGBoost", "#007b5e", "-"),
    "qwen": ("Qwen", "#b14419", (0, (6, 2, 1.1, 2))),
    "fno": ("FNO", "#283746", (0, (3, 1.5, 1, 1.5))),
}
VARIANTS = ("without_diffs", "with_diffs")


def load_curves(path):
    frame = pd.read_csv(path)
    frame = frame.loc[frame.item.eq("전체") & frame.variant.isin(VARIANTS)].copy()
    frame["model"] = frame.model.str.lower()
    frame = frame.loc[frame.model.isin(MODEL_STYLES)]
    expected = {(variant, model) for variant in VARIANTS for model in MODEL_STYLES}
    curves = {}
    for key, points in frame.groupby(["variant", "model"], sort=False):
        points = points.sort_values(["fpr", "tpr"], ignore_index=True)
        values = points[["fpr", "tpr", "auc"]].to_numpy()
        if not np.isfinite(values).all() or (values < 0).any() or (values > 1).any():
            raise ValueError(f"Invalid ROC/AUC values for {key}")
        np.testing.assert_allclose(values[[0, -1], :2], [[0, 0], [1, 1]], atol=1e-8)
        if (np.diff(values[:, :2], axis=0) < -1e-10).any():
            raise ValueError(f"Non-monotone ROC points for {key}")
        np.testing.assert_allclose(values[:, 2], values[0, 2], atol=1e-10)
        auc = values[0, 2]
        integrated = np.sum(np.diff(values[:, 0]) * (values[:-1, 1] + values[1:, 1]) / 2)
        np.testing.assert_allclose(integrated, auc, atol=.00051)
        curves[key] = points
    if set(curves) != expected:
        raise ValueError(f"Missing ROC curves: {sorted(expected.difference(curves))}")
    return curves


def draw_axis(axis, curves, variant, title, korean):
    axis.plot((0, 1), (0, 1), color="#8b97a6", linewidth=1.05, linestyle=(0, (3, 3)), zorder=1)
    for model, (label, color, style) in MODEL_STYLES.items():
        points = curves[variant, model]
        axis.plot(points.fpr, points.tpr, color=color, linestyle=style, linewidth=1.55,
                  label=f"{label}  {points.auc.iloc[0]:.3f}", zorder=2)
    axis.set(xlim=(0, 1), ylim=(0, 1), xlabel="오경보율 (FPR)" if korean else "False positive rate (FPR)")
    axis.set_box_aspect(1)
    axis.set_xticks(np.linspace(0, 1, 6))
    axis.set_yticks(np.linspace(0, 1, 6))
    axis.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    axis.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    axis.set_title(title, loc="left", fontweight="bold", pad=9)
    axis.grid(color="#e8edf2", linewidth=.65)
    axis.legend(loc="upper center", bbox_to_anchor=(.5, -.15), frameon=False, ncol=2,
                title="모형별 ROC-AUC" if korean else "ROC-AUC by model",
                fontsize=9, title_fontsize=9, handlelength=2.45, columnspacing=1.2)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=RUN / "roc_points.csv")
    parser.add_argument("--out", type=Path, default=RUN / "roc_before_after.png")
    args = parser.parse_args()
    curves = load_curves(args.input)
    font = chart_font()
    korean = bool(font)
    plt.rcParams.update({
        "font.family": font or "DejaVu Sans", "font.size": 10, "axes.titlesize": 12.5,
        "text.color": COLORS, "axes.labelcolor": COLORS, "xtick.color": COLORS, "ytick.color": COLORS,
        "axes.spines.right": False, "axes.spines.top": False, "axes.edgecolor": "#acb8c5",
        "axes.axisbelow": True, "xtick.major.width": .7, "ytick.major.width": .7,
    })
    figure, (before, after) = plt.subplots(ncols=2, figsize=(10.2, 6.5), sharey=True)
    figure.subplots_adjust(left=.09, right=.958, top=.823, bottom=.29, wspace=.25)
    figure.text(.09, .948, "7달력일 뒤 20% 급등 예측 ROC" if korean else "ROC for 20% spikes seven calendar days ahead",
                fontsize=16, fontweight="bold")
    subtitle = "2026년 공통 평가 표본 1,099건" if korean else "Common 2026 evaluation sample (N = 1,099)"
    figure.text(.09, .9, subtitle, fontsize=10)
    titles = ("A   차분 추가 전", "B   차분 추가 후") if korean else ("A   Without differences", "B   With differences")
    for axis, variant, title in zip((before, after), VARIANTS, titles, strict=True):
        draw_axis(axis, curves, variant, title, korean)
    before.set_ylabel("급등 재현율 (TPR)" if korean else "True positive rate (TPR)")
    note = ("회색 점선은 무작위 기준이다. 각 곡선은 예상 상승률의 경보 기준을 바꿔 계산했다."
            if korean else "The dashed diagonal is the random baseline. Curves vary the predicted-growth alert threshold.")
    figure.text(.09, .045, note, fontsize=9)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.out, dpi=280, facecolor="white", metadata={"Source": args.input.name})
    plt.close(figure)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
