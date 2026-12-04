"""Draw conditional-error and observed-price diagnostics from rolling price predictions."""
from argparse import ArgumentParser
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from matplotlib.ticker import StrMethodFormatter

from build_exact7_price_paper_tables import block_range


ROOT = Path(__file__).resolve().parents[2]
PRIMARY = ROOT / "model_results/four_crop_exact7_frozen_paper_v01/rolling_predictions.csv"
REFERENCE = ROOT / "model_results/four_crop_exact7_2016_source_recheck_v01/rolling_predictions.csv"
OUTPUT = ROOT / "deliverables/EXACT7_FROZEN_PAPER_EVIDENCE_V01/price_target_diagnostics.png"
DATE = "경매일자"
LEVEL, CHANGE, ACTUAL, CARRY = "level_weather", "change_weather", "actual_price", "origin_price"
NORMAL, ANCHORED, POSITIVE = "#304055", "#176b86", "#a35335"


def chart_font():
    candidates = (
        Path("C:/Windows/Fonts/malgun.ttf"),
        Path("/mnt/c/Windows/Fonts/malgun.ttf"),
        Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"),
        Path("/usr/share/fonts/truetype/nanum/NanumGothic.ttf"),
    )
    for file in candidates:
        if file.is_file():
            font_manager.fontManager.addfont(file)
            bold = file.with_name("malgunbd.ttf")
            if bold.is_file():
                font_manager.fontManager.addfont(bold)
            return font_manager.FontProperties(fname=file).get_name()
    return None


def load_results(path):
    frame = pd.read_csv(path, parse_dates=[DATE, "resolved_at"])
    if {"separate_level_weather", "separate_change_weather"}.issubset(frame.columns):
        frame = frame.rename(columns={"separate_level_weather": LEVEL, "separate_change_weather": CHANGE})
    np.testing.assert_array_equal(frame.resolved_at - frame[DATE], np.repeat(np.timedelta64(7, "D"), len(frame)))
    assert not frame.duplicated(["item", DATE]).any()
    assert not frame[[ACTUAL, CARRY, LEVEL, CHANGE]].isna().any().any()
    return frame.assign(year=frame[DATE].dt.year)


def paired_annual(frame):
    estimates = []
    for year, rows in frame.groupby("year"):
        delta = (rows[CHANGE] - rows[ACTUAL]).abs() - (rows[LEVEL] - rows[ACTUAL]).abs()
        low, high = block_range(rows, delta, np.ones(len(rows)), 28, np.random.default_rng(83))
        estimates.append({"year": year, "mean": delta.mean(), "low": low, "high": high})
    return pd.DataFrame(estimates)


def annual_axis(axis, scores, korean):
    axis.invert_yaxis()
    for i, estimate in enumerate(scores.itertuples(index=False)):
        color = ANCHORED if estimate.mean < 0 else POSITIVE
        axis.hlines(i, estimate.low, estimate.high, linewidth=1.45, color=color, alpha=.78)
        axis.plot(estimate.mean, i, "o", markersize=5.15, color=color, markeredgecolor="white", markeredgewidth=.55)
        axis.annotate(f"{estimate.mean:+.1f}", (estimate.mean, i), xytext=(8, 6), textcoords="offset points",
                      fontsize=9, color=color, ha="left", va="center",
                      bbox={"facecolor": "white", "edgecolor": "none", "pad": .25})
    axis.axvline(0, color="#647287", linewidth=.9, linestyle=(0, (3, 3)))
    axis.set_yticks(range(len(scores)), scores.year.astype(str))
    axis.set_xlabel("변화율 모형 MAE - 수준 모형 MAE (원/kg)" if korean else "Change MAE - level MAE (KRW/kg)")
    axis.set_title("A   연도별 오차 차이" if korean else "A   Annual error difference", loc="left", fontweight="bold")
    axis.grid(axis="x", color="#e8edf2", linewidth=.6)
    axis.margins(x=.08, y=.11)


def episode_axis(axis, frame, korean):
    rows = frame.loc[frame.item.eq("대파") & frame[DATE].between("2021-01-01", "2021-03-31")].sort_values(DATE)
    labels = ("실제 가격", "수준 모형", "변화율 모형") if korean else ("Observed", "Level model", "Change model")
    for column, color, width, linestyle, label in zip((ACTUAL, LEVEL, CHANGE), (NORMAL, POSITIVE, ANCHORED),
                                                       (1.75, 1.35, 1.45), ("-", "--", "-"), labels, strict=True):
        axis.plot(rows[DATE], rows[column], color=color, linewidth=width, linestyle=linestyle, label=label)
    axis.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    months = pd.date_range("2021-01-01", "2021-03-01", freq="MS")
    if korean:
        axis.set_xticks(months, [f"{date.month}월" for date in months])
        axis.set(xlabel="예측 기준일", ylabel="7일 뒤 가격 (원/kg)")
    else:
        axis.set_xticks(months)
        axis.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
        axis.set(xlabel="Forecast origin", ylabel="Price at t + 7 (KRW/kg)")
    axis.set_xlim(pd.Timestamp("2021-01-01"), pd.Timestamp("2021-04-01"))
    axis.set_title("B   2021년 1분기 대파" if korean else "B   Green onion in 2021 Q1", loc="left", fontweight="bold")
    axis.grid(axis="y", color="#e8edf2", linewidth=.6)
    axis.legend(loc="lower center", bbox_to_anchor=(.5, -.33), frameon=False, ncol=3, handlelength=2,
                columnspacing=1.3, borderaxespad=0, fontsize=9.3)
    axis.margins(x=.02)
    return [(rows[column] - rows[ACTUAL]).abs().mean() for column in (LEVEL, CHANGE, CARRY)]


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=PRIMARY if PRIMARY.exists() else REFERENCE)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    frame = load_results(args.input)
    font = chart_font()
    plt.rcParams.update({
        "font.family": font or "DejaVu Sans", "font.size": 10.2, "axes.titlesize": 12.3,
        "text.color": NORMAL, "axes.labelcolor": NORMAL, "xtick.color": NORMAL, "ytick.color": NORMAL,
        "axes.spines.right": False, "axes.spines.top": False, "axes.edgecolor": "#aab6c2", "axes.axisbelow": True,
        "xtick.major.width": .7, "ytick.major.width": .7, "axes.unicode_minus": False,
    })
    figure, (left, right) = plt.subplots(ncols=2, figsize=(10.4, 4.25), gridspec_kw={"width_ratios": (1, 1.32)})
    figure.subplots_adjust(left=.072, right=.982, bottom=.287, top=.89, wspace=.34)
    annual_axis(left, paired_annual(frame), bool(font))
    level, change, carry = episode_axis(right, frame, bool(font))
    note = (f"A   28달력일 블록 재표집 95% 구간. 음수는 변화율 모형의 평균오차가 작음을 나타낸다.\n"
            f"B   MAE (원/kg)   수준 {level:,.1f}  ·  변화율 {change:,.1f}  ·  현재가 유지 {carry:,.1f}"
            if font else
            f"A   95% intervals from a 28-calendar-day block bootstrap. Negative values favor the change model.\n"
            f"B   MAE (KRW/kg)   Level {level:,.1f}  ·  Change {change:,.1f}  ·  Persistence {carry:,.1f}")
    figure.text(.072, .045, note, va="bottom", fontsize=9.0, linespacing=1.5)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.out, dpi=270, facecolor="white", metadata={"Source": args.input.name})
    plt.close(figure)
    print(f"Saved {args.out} from {args.input}")


if __name__ == "__main__":
    main()
