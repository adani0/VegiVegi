"""Fetch exact-HSK monthly imports from KATI and attach leakage-safe features."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests


ROOT = Path(__file__).resolve().parents[1]
WEATHER_INPUT = ROOT / "data/processed/target_items_daily_market_weather.csv"
TRADE_INPUT = ROOT / "data/processed/target_items_daily_market.csv"
IMPORT_DIR = ROOT / "data/imports"
RAW_OUTPUT = IMPORT_DIR / "kati_monthly_hsk10_raw.csv"
MONTHLY_OUTPUT = IMPORT_DIR / "vegetable_import_features_monthly.csv"
JOINED_OUTPUT = ROOT / "data/processed/target_items_daily_market_weather_imports.csv"
REPORT_OUTPUT = IMPORT_DIR / "import_join_report.json"
PAGE_URL = "https://www.kati.net/statistics/monthlyPerformanceByProduct.do"
HSK10_ITEM_MAP = {
    "0704902000": "배추",
    "0706901000": "무",
    "0703101010": "양파",
    "0703101090": "양파",
    "0703902000": "대파",
}
START_PERIOD = pd.Period("2023-09", freq="M")
END_PERIOD = pd.Period("2026-06", freq="M")
ROW_PATTERN = re.compile(r"\{id:.*?\}", re.DOTALL)
FIELD_PATTERN = re.compile(r'(\w+): "([^"]*)"')


def number(value: str | None) -> float:
    if value in (None, "", "null"):
        return np.nan
    return float(value.replace(",", ""))


def query_periods() -> list[pd.Period]:
    all_periods = list(pd.period_range(START_PERIOD, END_PERIOD, freq="M"))
    selected = [all_periods[0]] + [all_periods[i] for i in range(2, len(all_periods), 2)]
    if all_periods[-1] not in selected:
        selected.append(all_periods[-1])
    return selected


def post_month(session: requests.Session, period: pd.Period) -> str:
    body = {
        "ieStandard": "I", "useTodt": "", "productType": "P",
        "classification": "0", "nationSearchType": "4", "period": "2",
        "basisYearMonth": period.strftime("%Y%m"), "unit": "Kg",
        "showComparisonBasisMonth": "true", "_showComparisonBasisMonth": "on",
        "showComparison1MonthAgo": "true", "_showComparison1MonthAgo": "on",
        "productRowEnabled": "true", "_productRowEnabled": "on",
    }
    last_error: Exception | None = None
    for attempt in range(4):
        try:
            response = session.post(PAGE_URL, data=body, timeout=90)
            response.raise_for_status()
            if "var data =" not in response.text:
                raise RuntimeError("data grid missing")
            return response.text
        except (requests.RequestException, RuntimeError) as exc:
            last_error = exc
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"KATI request failed for {period}: {last_error}")


def parse_response(html: str, selected_period: pd.Period) -> list[dict]:
    rows = []
    for match in ROW_PATTERN.finditer(html):
        fields = dict(FIELD_PATTERN.findall(match.group(0)))
        hsk = fields.get("hscd", "")
        if hsk not in HSK10_ITEM_MAP:
            continue
        for period, suffix in ((selected_period, "m"), (selected_period - 1, "m1")):
            if START_PERIOD <= period <= END_PERIOD:
                rows.append({
                    "품목명": HSK10_ITEM_MAP[hsk], "HSK10": hsk,
                    "세부품명": fields.get("agname"), "통계월": str(period),
                    "수입중량_kg": number(fields.get(f"i_cur_wgt_{suffix}")),
                    "수입금액_USD": number(fields.get(f"i_cur_amt_{suffix}")),
                })
    return rows


def fetch_raw() -> pd.DataFrame:
    if RAW_OUTPUT.exists():
        cached = pd.read_csv(RAW_OUTPUT, encoding="utf-8-sig", dtype={"HSK10": str, "통계월": str})
        expected_months = {str(p) for p in pd.period_range(START_PERIOD, END_PERIOD, freq="M")}
        if set(cached["통계월"]) == expected_months and set(cached["HSK10"]) == set(HSK10_ITEM_MAP):
            print(f"Using cached KATI data: {RAW_OUTPUT}")
            return cached
    collected = []
    with requests.Session() as session:
        session.headers.update({"User-Agent": "agri-price-spike-research/1.0"})
        session.get(PAGE_URL, timeout=60).raise_for_status()
        selected = query_periods()
        for index, period in enumerate(selected, start=1):
            print(f"[{index}/{len(selected)}] KATI {period}", flush=True)
            collected.extend(parse_response(post_month(session, period), period))
            time.sleep(0.2)
    raw = pd.DataFrame(collected)
    if raw.empty:
        raise RuntimeError("No target HSK10 records were parsed from KATI.")
    raw = raw.drop_duplicates(["품목명", "HSK10", "통계월"], keep="last")
    raw = raw.sort_values(["품목명", "통계월", "HSK10"])
    raw.to_csv(RAW_OUTPUT, index=False, encoding="utf-8-sig")
    return raw


def make_monthly_features(raw: pd.DataFrame) -> pd.DataFrame:
    monthly = (raw.groupby(["품목명", "통계월"], as_index=False)
               .agg(수입중량_kg=("수입중량_kg", "sum"), 수입금액_USD=("수입금액_USD", "sum"))
               .sort_values(["품목명", "통계월"]))
    monthly["수입없음_여부"] = (monthly["수입중량_kg"] <= 0).astype(int)
    monthly["수입단가_USDkg"] = monthly["수입금액_USD"] / monthly["수입중량_kg"].replace(0, np.nan)
    groups = monthly.groupby("품목명", sort=False)
    # Only information from earlier months is used. A zero-import month's unit
    # price is undefined, so carry the last observed price rather than using a
    # full-sample median. The indicator keeps the zero-import fact explicit.
    monthly["수입단가_USDkg"] = groups["수입단가_USDkg"].ffill().fillna(0.0)
    monthly["수입량_전월대비변화율"] = groups["수입중량_kg"].transform(
        lambda x: np.log1p(x).diff().fillna(0.0))
    monthly["수입량_최근3개월평균_kg"] = groups["수입중량_kg"].transform(
        lambda x: x.rolling(3, min_periods=1).mean())
    p = pd.PeriodIndex(monthly["통계월"], freq="M")
    monthly["수입통계_가용일"] = p.to_timestamp(how="end").normalize() + pd.Timedelta(days=15)
    return monthly.rename(columns={"통계월": "통계기준월"})


def attach_features(monthly: pd.DataFrame) -> pd.DataFrame:
    source = WEATHER_INPUT if WEATHER_INPUT.exists() else TRADE_INPUT
    trades = pd.read_csv(source, encoding="utf-8-sig", parse_dates=["경매일자"])
    columns = ["품목명", "통계기준월", "수입통계_가용일", "수입중량_kg", "수입금액_USD", "수입없음_여부",
               "수입단가_USDkg", "수입량_전월대비변화율", "수입량_최근3개월평균_kg"]
    pieces = []
    for item, item_trades in trades.groupby("품목명", sort=False):
        imports = monthly.loc[monthly["품목명"] == item, columns].sort_values("수입통계_가용일")
        pieces.append(pd.merge_asof(
            item_trades.sort_values("경매일자"), imports.drop(columns="품목명"),
            left_on="경매일자", right_on="수입통계_가용일", direction="backward"))
    joined = pd.concat(pieces, ignore_index=True).sort_values(["품목명", "도매시장코드", "경매일자"])
    joined.to_csv(JOINED_OUTPUT, index=False, encoding="utf-8-sig")
    return joined


def main() -> None:
    IMPORT_DIR.mkdir(parents=True, exist_ok=True)
    raw = fetch_raw()
    monthly = make_monthly_features(raw)
    monthly.to_csv(MONTHLY_OUTPUT, index=False, encoding="utf-8-sig")
    joined = attach_features(monthly)
    feature_columns = ["수입중량_kg", "수입금액_USD", "수입없음_여부", "수입단가_USDkg",
                       "수입량_전월대비변화율", "수입량_최근3개월평균_kg"]
    report = {
        "source": "KATI monthly product trade statistics", "url": PAGE_URL,
        "flow": "Korea imports, all partner countries", "period": [str(START_PERIOD), str(END_PERIOD)],
        "hsk10_item_map": HSK10_ITEM_MAP, "availability_rule": "reference month end + 15 days",
        "raw_rows": int(len(raw)), "monthly_rows": int(len(monthly)), "joined_rows": int(len(joined)),
        "missing_by_feature": {c: int(joined[c].isna().sum()) for c in feature_columns},
        "note": "Onion sums peeled and other fresh/chilled onion HSK10 rows.",
    }
    REPORT_OUTPUT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Complete: {JOINED_OUTPUT}")


if __name__ == "__main__":
    main()
