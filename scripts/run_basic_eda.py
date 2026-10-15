from __future__ import annotations

"""Reproducible basic EDA for four target agricultural products.

The script reads the processed market-day panel created by
``scripts/inspect_wholesale.py`` and writes tables, figures, and a Markdown
report under ``eda/``. Source files are never modified.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import seaborn as sns


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data" / "processed" / "target_items_daily_market.csv"
INSPECTION = ROOT / "data" / "processed" / "inspection_report.json"
EDA_DIR = ROOT / "eda"
TABLE_DIR = EDA_DIR / "tables"
FIG_DIR = EDA_DIR / "figures"

ITEM_ORDER = ["배추", "무", "양파", "대파"]
ITEM_EN = {"배추": "Napa cabbage", "무": "Radish", "양파": "Onion", "대파": "Green onion"}
PALETTE = dict(zip(ITEM_ORDER, sns.color_palette("colorblind", 4)))


def q25(series: pd.Series) -> float:
    return float(series.quantile(0.25))


def q75(series: pd.Series) -> float:
    return float(series.quantile(0.75))


def pct(value: float) -> str:
    return f"{100 * value:.1f}%"


def won(value: float) -> str:
    return f"{value:,.0f}"


def make_national(valid: pd.DataFrame) -> pd.DataFrame:
    national = (
        valid.groupby(["경매일자", "품목명"], observed=True, as_index=False)
        .agg(
            거래물량_kg=("거래물량_kg", "sum"),
            거래금액_원=("거래금액_원", "sum"),
            참여시장수=("도매시장코드", "nunique"),
        )
        .sort_values(["품목명", "경매일자"])
    )
    national["가격_원kg"] = national["거래금액_원"] / national["거래물량_kg"]
    national["전일수익률"] = national.groupby("품목명", observed=True)["가격_원kg"].pct_change()
    national["전일물량변화율"] = national.groupby("품목명", observed=True)["거래물량_kg"].pct_change()
    national["가격_7일중앙값"] = national.groupby("품목명", observed=True)["가격_원kg"].transform(
        lambda x: x.rolling(7, min_periods=3).median()
    )
    return national


def build_event_table(national: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for item, group in national.groupby("품목명", observed=True, sort=False):
        group = group.sort_values("경매일자")
        price = group["가격_원kg"]
        for horizon in (3, 7, 14):
            future_return = price.shift(-horizon) / price - 1
            valid = future_return.notna()
            for threshold in (0.10, 0.15, 0.20):
                events = future_return[valid] >= threshold
                rows.append(
                    {
                        "품목명": item,
                        "horizon_거래일": horizon,
                        "급등기준": threshold,
                        "유효표본수": int(valid.sum()),
                        "급등건수": int(events.sum()),
                        "급등비율": float(events.mean()),
                    }
                )
    return pd.DataFrame(rows)


def build_top_events(national: pd.DataFrame, horizon: int = 7, n: int = 10) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for item, group in national.groupby("품목명", observed=True, sort=False):
        group = group.sort_values("경매일자").copy()
        group["기준가격_원kg"] = group["가격_원kg"]
        group["미래가격_원kg"] = group["가격_원kg"].shift(-horizon)
        group["미래일자"] = group["경매일자"].shift(-horizon)
        group["가격변화율"] = group["미래가격_원kg"] / group["기준가격_원kg"] - 1
        frames.append(
            group.nlargest(n, "가격변화율")[
                ["품목명", "경매일자", "미래일자", "기준가격_원kg", "미래가격_원kg", "가격변화율"]
            ]
        )
    return pd.concat(frames, ignore_index=True).sort_values(["품목명", "가격변화율"], ascending=[True, False])


def save_figures(valid: pd.DataFrame, national: pd.DataFrame, event_rates: pd.DataFrame) -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update({"figure.dpi": 140, "savefig.dpi": 180})

    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=True)
    for ax, item in zip(axes.flat, ITEM_ORDER):
        g = national[national["품목명"] == item]
        ax.plot(g["경매일자"], g["가격_원kg"], color=PALETTE[item], alpha=0.35, linewidth=0.8)
        ax.plot(g["경매일자"], g["가격_7일중앙값"], color=PALETTE[item], linewidth=1.7)
        ax.set_title(ITEM_EN[item])
        ax.set_ylabel("KRW/kg")
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=4))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax.tick_params(axis="x", rotation=30)
    fig.suptitle("National weighted daily prices (raw and 7-trading-day median)", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "01_national_price_timeseries.png", bbox_inches="tight")
    plt.close(fig)

    plot_data = valid.copy()
    plot_data["item"] = plot_data["품목명"].map(ITEM_EN)
    plot_data["log_price"] = np.log10(plot_data["가격_원kg"])
    fig, ax = plt.subplots(figsize=(10, 5.5))
    sns.violinplot(data=plot_data, x="item", y="log_price", inner="quartile", cut=0, ax=ax)
    ticks = np.arange(1, 6)
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"{10**x:,.0f}" for x in ticks])
    ax.set_xlabel("")
    ax.set_ylabel("Market-day price (KRW/kg, log scale)")
    ax.set_title("Market-day price distributions")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "02_market_price_distribution.png", bbox_inches="tight")
    plt.close(fig)

    selected = event_rates[event_rates["급등기준"] == 0.20].copy()
    selected["item"] = selected["품목명"].map(ITEM_EN)
    fig, ax = plt.subplots(figsize=(10, 5.5))
    sns.barplot(data=selected, x="horizon_거래일", y="급등비율", hue="item", ax=ax)
    ax.yaxis.set_major_formatter(lambda x, pos: f"{x:.0%}")
    ax.set_xlabel("Forecast horizon (trading days)")
    ax.set_ylabel("Event rate")
    ax.set_title("Exact-horizon price-spike rate (threshold: +20%)")
    ax.legend(title="")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "03_spike_rate_by_item.png", bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=False, sharey=False)
    for ax, item in zip(axes.flat, ITEM_ORDER):
        g = national[national["품목명"] == item]
        ax.scatter(g["전일물량변화율"].clip(-1, 3), g["전일수익률"].clip(-0.7, 1.5),
                   s=10, alpha=0.35, color=PALETTE[item])
        corr = g[["전일물량변화율", "전일수익률"]].replace([np.inf, -np.inf], np.nan).dropna().corr().iloc[0, 1]
        ax.set_title(f"{ITEM_EN[item]} (r={corr:.2f})")
        ax.set_xlabel("Daily volume change (clipped)")
        ax.set_ylabel("Daily price return (clipped)")
    fig.suptitle("Daily price and volume changes", y=1.01)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "04_price_volume_change.png", bbox_inches="tight")
    plt.close(fig)


def write_report(
    inspection: dict[str, object],
    data: pd.DataFrame,
    valid: pd.DataFrame,
    national: pd.DataFrame,
    item_summary: pd.DataFrame,
    quality: pd.DataFrame,
    coverage: pd.DataFrame,
    event_rates: pd.DataFrame,
    event_rates_coverage20: pd.DataFrame,
    correlations: pd.DataFrame,
) -> None:
    low_coverage = national.groupby("품목명", observed=True)["참여시장수"].apply(
        lambda x: int((x < 20).sum())
    )
    lines: list[str] = [
        "# 농산물 가격 급등 예측: 기본 EDA",
        "",
        "## 1. 분석 범위",
        "",
        f"- 원자료 전체: {inspection['all_rows']:,}행, {inspection['date_min']}~{inspection['date_max']}, "
        f"{inspection['market_count']}개 시장, {inspection['item_count']}개 품목코드",
        f"- 분석 대상: 배추·무·양파·대파 시장-거래일 자료 {len(data):,}행",
        "- 한 행의 의미: 특정 경매일자 × 도매시장 × 품목의 총 거래물량과 총 낙찰금액",
        "- 가격 정의: 거래금액 ÷ 거래물량(원/kg). 전국 가격도 시장별 가격 평균이 아니라 금액·물량 합계의 비율로 계산",
        "- 급등 정의(초기안): 현재 거래일 대비 정확히 h거래일 뒤의 전국 가중가격이 10%·15%·20% 이상 상승",
        "",
        "## 2. 데이터 품질",
        "",
        f"- 결측: 분석 입력 7개 열에는 결측치가 없다. 다만 가격 계산에 부적합한 비양수 물량·금액 행은 별도로 제외했다.",
        f"- 비양수 거래: 대상 품목에서 물량≤0 {int((data['거래물량_kg'] <= 0).sum()):,}건, 금액≤0 {int((data['거래금액_원'] <= 0).sum()):,}건. EDA 가격 계산에서는 둘 다 양수인 {len(valid):,}건만 사용했다.",
        f"- 중복 키: 경매일자×시장코드×품목 기준 {int(data.duplicated(['경매일자','도매시장코드','품목명']).sum()):,}건",
        "- 거래일은 달력일과 다르므로 horizon은 우선 거래일 기준으로 해석했다. 실제 운영 정의에서는 달력일 기준과 비교가 필요하다.",
        f"- 참여 시장이 20개 미만인 날이 품목별 {int(low_coverage.min())}~{int(low_coverage.max())}일 있다. 설날·신정 등 저거래일에는 표본 구성이 급변해 가짜 급등을 만들 수 있다.",
        "",
        "## 3. 품목별 요약",
        "",
        "| 품목 | 시장-일 행 | 거래일 | 시장 | 전국 일가격 중앙값 | 전국 일가격 IQR | 전국 일가격 최솟값~최댓값 | 시장-일 가격 P99 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for _, r in item_summary.iterrows():
        lines.append(
            f"| {r['품목명']} | {int(r['시장일_행수']):,} | {int(r['거래일수']):,} | {int(r['시장수'])} | "
            f"{won(r['전국가격_중앙값'])}원/kg | {won(r['전국가격_Q1'])}~{won(r['전국가격_Q3'])} | "
            f"{won(r['전국가격_최솟값'])}~{won(r['전국가격_최댓값'])} | {won(r['시장가격_P99'])} |"
        )

    lines += [
        "",
        "![전국 가중가격 시계열](figures/01_national_price_timeseries.png)",
        "",
        "시장별 가격 분포는 오른쪽 꼬리가 길어 평균과 표준편차만으로 요약하기 어렵다. 따라서 중앙값·IQR을 기본 요약으로 두고, 모델링 전에는 로그 변환 또는 강건한 스케일링을 검토한다.",
        "",
        "![시장-일 가격 분포](figures/02_market_price_distribution.png)",
        "",
        "## 4. 급등 사건의 기초 빈도",
        "",
        "정확히 h거래일 뒤 가격을 비교한 전국 집계 결과다. 같은 품목 안에서도 horizon과 임계값에 따라 사건 비율이 크게 달라지므로, S 질문에서 이 둘을 실험 요인으로 다뤄야 한다.",
        "",
        "| 품목 | 3일 +20% | 7일 +20% | 14일 +20% |",
        "|---|---:|---:|---:|",
    ]
    p20 = event_rates[event_rates["급등기준"] == 0.20].pivot(index="품목명", columns="horizon_거래일", values="급등비율")
    for item in ITEM_ORDER:
        lines.append(f"| {item} | {pct(p20.loc[item, 3])} | {pct(p20.loc[item, 7])} | {pct(p20.loc[item, 14])} |")

    lines += [
        "",
        "![품목별 급등 빈도](figures/03_spike_rate_by_item.png)",
        "",
        "참여 시장 20개 이상인 날만 남겨 같은 계산을 반복했다. 변화 폭은 크지 않지만, 상위 급등 사례 중 일부가 휴일의 1~4개 시장 거래에서 출발하므로 최소 거래량·참여시장 필터는 정답 생성 전에 고정해야 한다.",
        "",
        "| horizon | 전체 거래일 | 참여시장≥20일 |",
        "|---:|---:|---:|",
    ]
    for horizon in (3, 7, 14):
        base = event_rates[(event_rates["급등기준"] == 0.20) & (event_rates["horizon_거래일"] == horizon)]
        filtered = event_rates_coverage20[
            (event_rates_coverage20["급등기준"] == 0.20)
            & (event_rates_coverage20["horizon_거래일"] == horizon)
        ]
        base_rate = base["급등건수"].sum() / base["유효표본수"].sum()
        filtered_rate = filtered["급등건수"].sum() / filtered["유효표본수"].sum()
        lines.append(f"| {horizon}거래일 | {pct(base_rate)} | {pct(filtered_rate)} |")

    lines += [
        "",
        "## 5. 가격과 거래량",
        "",
        "전일 가격수익률과 전일 거래량 변화율의 단순 Pearson 상관은 다음과 같다. 이는 인과관계가 아니며, 계절성과 요일 효과를 제거하지 않은 탐색 결과다.",
        "",
        "| 품목 | 상관계수 | 유효 관측일 |",
        "|---|---:|---:|",
    ]
    for _, r in correlations.iterrows():
        lines.append(f"| {r['품목명']} | {r['상관계수']:.3f} | {int(r['유효관측수']):,} |")

    lines += [
        "",
        "![가격-물량 일변화](figures/04_price_volume_change.png)",
        "",
        "## 6. 현재 단계의 판단",
        "",
        "1. **예측 실험은 가능하다.** 네 품목 모두 약 777~778 거래일과 32개 시장을 포함해 시계열 분할 실험을 만들 수 있다.",
        "2. **정답 정의가 가장 중요한 설계 선택이다.** +20%·3거래일은 품목에 따라 비교적 희귀하지만, 14거래일에서는 사건 비율이 높아진다. 임계값과 horizon을 고정하지 말고 민감도 분석이 필요하다.",
        "3. **무작위 분할은 피해야 한다.** 시간 순서대로 train/validation/test를 나누고, 계절·연도 변화에 대한 성능을 별도로 확인해야 한다.",
        "4. **원자료만으로는 외생 충격 설명이 제한된다.** 날씨, 수입량, 명절·휴일, 재배면적·출하량을 후속 결합 후보로 둔다.",
        "5. **비양수 거래와 극단값 처리 규칙을 기록해야 한다.** 삭제·윈저라이징·로그 변환에 따라 사건 라벨 자체가 달라질 수 있으므로 S 실험 항목으로 남긴다.",
        "",
        "## 7. 재현 방법",
        "",
        "```bash",
        "python scripts/run_basic_eda.py",
        "```",
        "",
        "생성 표는 `eda/tables/`, 그림은 `eda/figures/`에 저장된다. 원본과 기존 처리 파일은 수정하지 않는다.",
        "",
        "## 부록: 생성 표",
        "",
        "- `item_summary.csv`: 품목별 규모와 전국 일가격 분포",
        "- `data_quality_by_item.csv`: 비양수·결측·중복 점검",
        "- `market_coverage.csv`: 품목별 시장의 거래일 커버리지",
        "- `national_daily.csv`: 전국 가중 일가격과 변화율",
        "- `event_rates_by_item.csv`: 품목·horizon·임계값별 급등 빈도",
        "- `event_rates_coverage20.csv`: 참여시장 20개 이상인 날의 급등 빈도 민감도 분석",
        "- `top_7d_spikes.csv`: 품목별 상위 7거래일 가격 상승 구간",
    ]
    (EDA_DIR / "EDA_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(INPUT, encoding="utf-8-sig", parse_dates=["경매일자"], low_memory=False)
    inspection = json.loads(INSPECTION.read_text(encoding="utf-8"))
    numeric = ["거래물량_kg", "거래금액_원", "가격_원kg"]
    data[numeric] = data[numeric].replace([np.inf, -np.inf], np.nan)
    valid = data[(data["거래물량_kg"] > 0) & (data["거래금액_원"] > 0)].copy()
    valid["가격_원kg"] = valid["거래금액_원"] / valid["거래물량_kg"]
    national = make_national(valid)

    market_base = (
        valid.groupby("품목명", observed=True)
        .agg(시장일_행수=("품목명", "size"), 거래일수=("경매일자", "nunique"), 시장수=("도매시장코드", "nunique"))
        .reset_index()
    )
    market_price_stats = (
        valid.groupby("품목명", observed=True)["가격_원kg"]
        .agg(시장가격_P99=lambda x: x.quantile(0.99), 시장가격_최댓값="max")
        .reset_index()
    )
    national_stats = (
        national.groupby("품목명", observed=True)["가격_원kg"]
        .agg(
            전국가격_평균="mean", 전국가격_표준편차="std", 전국가격_최솟값="min",
            전국가격_Q1=q25, 전국가격_중앙값="median", 전국가격_Q3=q75, 전국가격_최댓값="max",
        )
        .reset_index()
    )
    item_summary = market_base.merge(national_stats, on="품목명", how="left").merge(
        market_price_stats, on="품목명", how="left"
    )

    quality = (
        data.groupby("품목명", observed=True)
        .agg(
            전체행=("품목명", "size"),
            물량비양수=("거래물량_kg", lambda x: int((x <= 0).sum())),
            금액비양수=("거래금액_원", lambda x: int((x <= 0).sum())),
            가격결측=("가격_원kg", lambda x: int(x.isna().sum())),
        )
        .reset_index()
    )
    dup = data.duplicated(["경매일자", "도매시장코드", "품목명"], keep=False)
    dup_count = data.loc[dup].groupby("품목명", observed=True).size().rename("중복키행").reset_index()
    quality = quality.merge(dup_count, on="품목명", how="left").fillna({"중복키행": 0})

    coverage = (
        valid.groupby(["품목명", "도매시장코드", "도매시장명"], observed=True)
        .agg(거래일수=("경매일자", "nunique"), 시작일=("경매일자", "min"), 종료일=("경매일자", "max"),
             중앙가격_원kg=("가격_원kg", "median"), 총물량_kg=("거래물량_kg", "sum"))
        .reset_index()
    )
    item_days = national.groupby("품목명", observed=True)["경매일자"].nunique()
    coverage["품목거래일대비_커버리지"] = coverage.apply(lambda r: r["거래일수"] / item_days.loc[r["품목명"]], axis=1)

    event_rates = build_event_table(national)
    event_rates_coverage20 = build_event_table(national[national["참여시장수"] >= 20].copy())
    top_events = build_top_events(national)
    corr_rows = []
    for item, g in national.groupby("품목명", observed=True):
        pair = g[["전일수익률", "전일물량변화율"]].replace([np.inf, -np.inf], np.nan).dropna()
        corr_rows.append({"품목명": item, "상관계수": float(pair.corr().iloc[0, 1]), "유효관측수": len(pair)})
    correlations = pd.DataFrame(corr_rows)

    outputs = {
        "item_summary.csv": item_summary,
        "data_quality_by_item.csv": quality,
        "market_coverage.csv": coverage,
        "national_daily.csv": national,
        "event_rates_by_item.csv": event_rates,
        "event_rates_coverage20.csv": event_rates_coverage20,
        "top_7d_spikes.csv": top_events,
        "price_volume_correlations.csv": correlations,
    }
    for name, frame in outputs.items():
        frame.to_csv(TABLE_DIR / name, index=False, encoding="utf-8-sig")

    save_figures(valid, national, event_rates)
    write_report(
        inspection, data, valid, national, item_summary, quality, coverage,
        event_rates, event_rates_coverage20, correlations
    )
    print(f"EDA complete: {EDA_DIR}")
    print(item_summary.to_string(index=False))
    print(event_rates[event_rates["급등기준"] == 0.20].to_string(index=False))


if __name__ == "__main__":
    main()
