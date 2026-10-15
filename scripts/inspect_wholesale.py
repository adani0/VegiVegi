from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "wholesale_transactions"
HISTORICAL_FILE = ROOT / "data" / "raw" / "historical_20240731_version.csv"
OUT_DIR = ROOT / "data" / "processed"
TARGET_ITEMS = ["배추", "무", "양파", "대파"]


def period_key(path: Path) -> str:
    match = re.search(r"(20\d{6})_(20\d{6})", path.name)
    if not match:
        raise ValueError(f"Cannot identify date range in {path.name!r}")
    return f"{match.group(1)}_{match.group(2)}"


def main() -> None:
    files = sorted(RAW_DIR.glob("*.csv"), key=period_key)
    if not files:
        raise FileNotFoundError(f"No CSV files found under {RAW_DIR}")

    frames: list[pd.DataFrame] = []
    file_stats: list[dict[str, object]] = []
    for path in files:
        frame = pd.read_csv(path, encoding="cp949")
        frame["경매일자"] = pd.to_datetime(frame["경매일자"], errors="raise")
        frames.append(frame)
        file_stats.append(
            {
                "period": period_key(path),
                "rows": int(len(frame)),
                "date_min": frame["경매일자"].min().date().isoformat(),
                "date_max": frame["경매일자"].max().date().isoformat(),
            }
        )

    current = pd.concat(frames, ignore_index=True)
    current_start = current["경매일자"].min()

    historical = pd.read_csv(HISTORICAL_FILE, encoding="utf-8-sig", low_memory=False)
    historical["경매일자"] = pd.to_datetime(historical["경매일자"], errors="raise")
    historical = historical[historical["경매일자"] < current_start]
    historical = (
        historical.groupby(
            ["경매일자", "도매시장코드", "도매시장명", "품목코드", "품목명"],
            observed=True,
            as_index=False,
        )
        .agg(변경총물량=("물량", "sum"), 경매낙찰총금액=("낙찰금액", "sum"))
    )
    file_stats.insert(
        0,
        {
            "period": "20240101_20240707_historical",
            "rows": int(len(historical)),
            "date_min": historical["경매일자"].min().date().isoformat(),
            "date_max": historical["경매일자"].max().date().isoformat(),
        },
    )

    data = pd.concat([historical, current], ignore_index=True)
    data["kg당평균낙찰가"] = data["경매낙찰총금액"] / data["변경총물량"]
    target = data[data["품목명"].isin(TARGET_ITEMS)].copy()

    target_summary = (
        target.groupby("품목명", observed=True)
        .agg(
            행수=("품목명", "size"),
            시작일=("경매일자", "min"),
            종료일=("경매일자", "max"),
            시장수=("도매시장코드", "nunique"),
            거래일수=("경매일자", "nunique"),
            총물량_kg=("변경총물량", "sum"),
            총금액_원=("경매낙찰총금액", "sum"),
        )
        .reset_index()
    )
    target_summary["전체기간가중평균_원kg"] = (
        target_summary["총금액_원"] / target_summary["총물량_kg"]
    )

    daily = (
        target.groupby(["경매일자", "도매시장코드", "도매시장명", "품목명"], observed=True)
        .agg(거래물량_kg=("변경총물량", "sum"), 거래금액_원=("경매낙찰총금액", "sum"))
        .reset_index()
    )
    daily["가격_원kg"] = daily["거래금액_원"] / daily["거래물량_kg"]
    daily = daily.sort_values(["품목명", "도매시장코드", "경매일자"])

    daily_valid = daily[(daily["거래물량_kg"] > 0) & (daily["거래금액_원"] > 0)].copy()
    national = (
        daily_valid.groupby(["경매일자", "품목명"], observed=True)
        .agg(거래물량_kg=("거래물량_kg", "sum"), 거래금액_원=("거래금액_원", "sum"))
        .reset_index()
    )
    national["가격_원kg"] = national["거래금액_원"] / national["거래물량_kg"]
    national = national.sort_values(["품목명", "경매일자"])

    label_rows: list[dict[str, object]] = []
    for scope, scoped, group_cols in (
        ("시장별", daily_valid, ["품목명", "도매시장코드"]),
        ("전국합산", national, ["품목명"]),
    ):
        grouped_price = scoped.groupby(group_cols, observed=True)["가격_원kg"]
        for horizon in (3, 7, 14):
            future_price = grouped_price.shift(-horizon)
            future_return = future_price / scoped["가격_원kg"] - 1
            for threshold in (0.10, 0.15, 0.20):
                valid = future_return.notna()
                events = future_return[valid] >= threshold
                label_rows.append(
                    {
                        "집계범위": scope,
                        "horizon_거래일": horizon,
                        "급등기준": threshold,
                        "유효표본수": int(valid.sum()),
                        "급등건수": int(events.sum()),
                        "급등비율": float(events.mean()),
                    }
                )
    label_stats = pd.DataFrame(label_rows)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    daily.to_csv(OUT_DIR / "target_items_daily_market.csv", index=False, encoding="utf-8-sig")
    target_summary.to_csv(OUT_DIR / "target_items_summary.csv", index=False, encoding="utf-8-sig")
    label_stats.to_csv(OUT_DIR / "spike_label_stats.csv", index=False, encoding="utf-8-sig")

    report = {
        "source_files": file_stats,
        "columns": list(data.columns[:-1]),
        "all_rows": int(len(data)),
        "date_min": data["경매일자"].min().date().isoformat(),
        "date_max": data["경매일자"].max().date().isoformat(),
        "market_count": int(data["도매시장코드"].nunique()),
        "item_count": int(data["품목코드"].nunique()),
        "duplicate_business_keys": int(
            data.duplicated(["경매일자", "도매시장코드", "품목코드"]).sum()
        ),
        "missing_by_column": {k: int(v) for k, v in data.isna().sum().items()},
        "nonpositive_weight_rows": int((data["변경총물량"] <= 0).sum()),
        "nonpositive_amount_rows": int((data["경매낙찰총금액"] <= 0).sum()),
        "target_rows": int(len(target)),
        "target_summary": json.loads(target_summary.to_json(orient="records", date_format="iso")),
        "label_stats": json.loads(label_stats.to_json(orient="records")),
    }
    (OUT_DIR / "inspection_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
