"""Download market-level rainfall and drought-proxy data and join it to trades.

Data source
-----------
Open-Meteo Historical Weather API (ERA5/ERA5-Land reanalysis)

For each wholesale market and trading date t, this script creates:

* 강수량_직전3일합_mm: precipitation sum over t-3, t-2, t-1
* 토양수분_직전3일평균: mean 0-7 cm soil moisture over t-3, t-2, t-1
* 가뭄지표_직전3일_z: standardized soil-moisture deficit. Higher means drier.

The drought proxy is standardized by market and calendar month using the
training-era weather through 2025-12-31. It is not an official KMA drought
index. All weather predictors use only days before the trading date.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests


ROOT = Path(__file__).resolve().parents[1]
TRADES = ROOT / "data" / "processed" / "target_items_daily_market.csv"
WEATHER_DIR = ROOT / "data" / "weather"
COORDINATES = WEATHER_DIR / "market_coordinates.csv"
DAILY_WEATHER = WEATHER_DIR / "market_daily_weather.csv"
ENRICHED_TRADES = ROOT / "data" / "processed" / "target_items_daily_market_weather.csv"
REPORT = WEATHER_DIR / "weather_join_report.json"

START_DATE = "2023-12-29"
END_DATE = "2026-06-30"
REFERENCE_END = pd.Timestamp("2025-12-31")

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"


# Markets in the same city share a city-scale weather grid point. This is more
# reproducible than fuzzy geocoding truncated market names such as "서울가락도매".
MARKET_CITY = {
    "서울가락도매": ("서울", "Seoul"),
    "서울강서도매": ("서울", "Seoul"),
    "부산엄궁도매": ("부산", "Busan"),
    "부산반여도매": ("부산", "Busan"),
    "대구북부도매": ("대구", "Daegu"),
    "인천구월도매": ("인천", "Incheon"),
    "인천삼산도매": ("인천", "Incheon"),
    "광주각화도매": ("광주", "Gwangju"),
    "광주서부도매": ("광주", "Gwangju"),
    "대전오정도매": ("대전", "Daejeon"),
    "대전노은도매": ("대전", "Daejeon"),
    "수원도매시장": ("수원", "Suwon"),
    "안양도매시장": ("안양", "Anyang-si"),
    "안산도매시장": ("안산", "Ansan-si"),
    "구리도매시장": ("구리", "Guri-si"),
    "춘천도매시장": ("춘천", "Chuncheon"),
    "원주도매시장": ("원주", "Wonju"),
    "강릉도매시장": ("강릉", "Gangneung"),
    "청주도매시장": ("청주", "Cheongju-si"),
    "충주도매시장": ("충주", "Chungju"),
    "천안도매시장": ("천안", "Cheonan"),
    "전주도매시장": ("전주", "Jeonju"),
    "익산도매시장": ("익산", "Iksan"),
    "정읍도매시장": ("정읍", "Jeongeup"),
    "순천도매시장": ("순천", "Suncheon"),
    "포항도매시장": ("포항", "Pohang"),
    "안동도매시장": ("안동", "Andong"),
    "구미도매시장": ("구미", "Gumi"),
    "창원팔용도매시장": ("창원", "Changwon"),
    "울산도매시장": ("울산", "Ulsan"),
    "창원내서도매시장": ("창원", "Changwon"),
    "진주도매시장": ("진주", "Jinju"),
}


def request_json(session: requests.Session, url: str, params: dict) -> dict:
    for attempt in range(5):
        try:
            response = session.get(url, params=params, timeout=90)
            response.raise_for_status()
            return response.json()
        except (requests.RequestException, ValueError):
            if attempt == 4:
                raise
            time.sleep(2**attempt)
    raise RuntimeError("unreachable")


def geocode_cities(session: requests.Session) -> dict[str, dict]:
    cities: dict[str, dict] = {}
    for city_ko, city_query in sorted(set(MARKET_CITY.values())):
        payload = request_json(
            session,
            GEOCODING_URL,
            {
                "name": city_query,
                "count": 10,
                "language": "en",
                "countryCode": "KR",
                "format": "json",
            },
        )
        candidates = [
            result
            for result in payload.get("results", [])
            if result.get("country_code") == "KR"
        ]
        if not candidates:
            raise RuntimeError(f"No Korean geocoding result for {city_query}")
        result = candidates[0]
        cities[city_query] = {
            "weather_city": city_ko,
            "geocoding_query": city_query,
            "latitude": float(result["latitude"]),
            "longitude": float(result["longitude"]),
            "geocoding_name": result.get("name"),
            "admin1": result.get("admin1"),
        }
        time.sleep(0.1)
    return cities


def build_coordinate_table(trades: pd.DataFrame, session: requests.Session) -> pd.DataFrame:
    markets = trades[["도매시장코드", "도매시장명"]].drop_duplicates()
    missing = sorted(set(markets["도매시장명"]) - set(MARKET_CITY))
    if missing:
        raise RuntimeError(f"Missing market-city mapping: {missing}")
    cities = geocode_cities(session)
    rows = []
    for row in markets.itertuples(index=False):
        city_ko, city_query = MARKET_CITY[row.도매시장명]
        coordinate = cities[city_query]
        rows.append(
            {
                "도매시장코드": row.도매시장코드,
                "도매시장명": row.도매시장명,
                **coordinate,
            }
        )
    coordinates = pd.DataFrame(rows).sort_values("도매시장코드")
    coordinates.to_csv(COORDINATES, index=False, encoding="utf-8-sig")
    return coordinates


def fetch_city_weather(
    session: requests.Session,
    city_coordinates: pd.DataFrame,
) -> pd.DataFrame:
    frames = []
    unique_locations = city_coordinates.drop_duplicates(
        ["geocoding_query", "latitude", "longitude"]
    )
    for location in unique_locations.itertuples(index=False):
        payload = request_json(
            session,
            ARCHIVE_URL,
            {
                "latitude": location.latitude,
                "longitude": location.longitude,
                "start_date": START_DATE,
                "end_date": END_DATE,
                "daily": "precipitation_sum,soil_moisture_0_to_7cm_mean",
                "timezone": "Asia/Seoul",
            },
        )
        daily = payload.get("daily", {})
        frame = pd.DataFrame(
            {
                "date": pd.to_datetime(daily["time"]),
                "precipitation_sum_mm": daily["precipitation_sum"],
                "soil_moisture_0_7cm": daily["soil_moisture_0_to_7cm_mean"],
            }
        )
        frame["geocoding_query"] = location.geocoding_query
        frames.append(frame)
        time.sleep(0.15)
    return pd.concat(frames, ignore_index=True)


def add_lagged_weather(weather: pd.DataFrame) -> pd.DataFrame:
    output = []
    for city, group in weather.groupby("geocoding_query", sort=False):
        frame = group.sort_values("date").copy()
        frame["강수량_직전3일합_mm"] = (
            frame["precipitation_sum_mm"].shift(1).rolling(3, min_periods=3).sum()
        )
        frame["토양수분_직전3일평균"] = (
            frame["soil_moisture_0_7cm"].shift(1).rolling(3, min_periods=3).mean()
        )
        output.append(frame)
    lagged = pd.concat(output, ignore_index=True)
    lagged["month"] = lagged["date"].dt.month

    reference = lagged[lagged["date"] <= REFERENCE_END]
    climatology = (
        reference.groupby(["geocoding_query", "month"])["토양수분_직전3일평균"]
        .agg(["mean", "std"])
        .reset_index()
        .rename(columns={"mean": "soil_month_mean", "std": "soil_month_std"})
    )
    lagged = lagged.merge(climatology, on=["geocoding_query", "month"], how="left")
    lagged["가뭄지표_직전3일_z"] = (
        lagged["soil_month_mean"] - lagged["토양수분_직전3일평균"]
    ) / lagged["soil_month_std"].replace(0, np.nan)
    return lagged


def main() -> None:
    WEATHER_DIR.mkdir(parents=True, exist_ok=True)
    trades = pd.read_csv(TRADES, encoding="utf-8-sig", parse_dates=["경매일자"])
    session = requests.Session()
    session.headers.update({"User-Agent": "agri-price-spike-pcs/1.0"})

    coordinates = build_coordinate_table(trades, session)
    city_weather = fetch_city_weather(session, coordinates)
    lagged_city_weather = add_lagged_weather(city_weather)

    market_weather = coordinates.merge(
        lagged_city_weather,
        on="geocoding_query",
        how="left",
        validate="many_to_many",
    )
    keep_weather = [
        "도매시장코드",
        "도매시장명",
        "weather_city",
        "latitude",
        "longitude",
        "date",
        "precipitation_sum_mm",
        "soil_moisture_0_7cm",
        "강수량_직전3일합_mm",
        "토양수분_직전3일평균",
        "가뭄지표_직전3일_z",
    ]
    market_weather = market_weather[keep_weather].sort_values(
        ["도매시장코드", "date"]
    )
    market_weather.to_csv(DAILY_WEATHER, index=False, encoding="utf-8-sig")

    enriched = trades.merge(
        market_weather,
        left_on=["도매시장코드", "도매시장명", "경매일자"],
        right_on=["도매시장코드", "도매시장명", "date"],
        how="left",
        validate="many_to_one",
    ).drop(columns="date")
    enriched.to_csv(ENRICHED_TRADES, index=False, encoding="utf-8-sig")

    weather_features = [
        "강수량_직전3일합_mm",
        "토양수분_직전3일평균",
        "가뭄지표_직전3일_z",
    ]
    report = {
        "source": "Open-Meteo Historical Weather API, ERA5/ERA5-Land reanalysis",
        "requested_period": [START_DATE, END_DATE],
        "market_count": int(coordinates["도매시장코드"].nunique()),
        "weather_city_count": int(coordinates["geocoding_query"].nunique()),
        "trade_rows": int(len(trades)),
        "enriched_rows": int(len(enriched)),
        "missing_weather_by_feature": {
            feature: int(enriched[feature].isna().sum()) for feature in weather_features
        },
        "feature_definition": {
            "강수량_직전3일합_mm": "t-3 through t-1 precipitation sum (mm)",
            "토양수분_직전3일평균": "t-3 through t-1 mean 0-7 cm soil moisture (m3/m3)",
            "가뭄지표_직전3일_z": "monthly standardized soil-moisture deficit; higher is drier",
        },
    }
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Weather-enriched trades: {ENRICHED_TRADES}")


if __name__ == "__main__":
    main()

