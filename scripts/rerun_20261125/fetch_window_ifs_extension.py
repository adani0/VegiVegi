"""Fetch archived 00 UTC IFS runs for recent trade dates."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, time, timedelta
import json
from pathlib import Path
from threading import Event

import pandas as pd
import requests


URL = 'https://single-runs-api.open-meteo.com/v1/forecast'


def fetch(day, regions, archive, rate_limit):
    path = archive / f'{day}.json'
    if path.is_file():
        data = json.loads(path.read_text(encoding='utf-8'))
    else:
        if rate_limit.is_set():
            return [], 'quota'
        params = dict(latitude=','.join(str(x[0]) for x in regions.values()),
                      longitude=','.join(str(x[1]) for x in regions.values()),
                      run=day + 'T00:00', models='ecmwf_ifs', hourly='precipitation,temperature_2m',
                      forecast_days=4, timezone='UTC')
        try:
            reply = requests.get(URL, params=params, timeout=(8, 35))
            if reply.status_code == 429:
                rate_limit.set()
            if not reply.ok:
                return [], str(reply.status_code)
            data = reply.json()
        except (requests.RequestException, ValueError) as exc:
            return [], type(exc).__name__
        if not isinstance(data, list) or len(data) != len(regions):
            return [], 'region count mismatch'
        path.write_bytes(reply.content)

    rows = []
    for region, response in zip(regions, data, strict=True):
        if 'hourly' not in response:
            continue
        hours = pd.DataFrame(response['hourly'])
        times = pd.to_datetime(hours['time']) + pd.Timedelta(hours=9)
        if times.duplicated().any():
            return [], 'duplicate forecast timestamp'
        for lead in (1, 2, 3):
            valid = pd.Timestamp(day) + pd.Timedelta(days=lead)
            sample = hours.loc[times.dt.normalize().eq(valid), ['precipitation', 'temperature_2m']]
            if len(sample) != 24:
                continue
            rain = sample.precipitation.sum(min_count=24)
            temp = sample.temperature_2m.mean() if sample.temperature_2m.count() == 24 else float('nan')
            rows.append(dict(region=region, origin_date=day, run_utc=day+'T00:00', lead=lead,
                             forecast_date=str(valid.date()), rain_mm=rain, temp_c=temp, hours=24))
    complete = len(rows) == len(regions)*3 and all(pd.notna(record[k]) for record in rows for k in ('rain_mm','temp_c'))
    return rows, 'ok' if complete else 'incomplete'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('out', 'mapping'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--trade', type=Path, action='append', required=True)
    parser.add_argument('--start', default='2026-07-01')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    archive = args.out / 'raw'
    archive.mkdir(exist_ok=True)
    regions = json.loads(args.mapping.read_text(encoding='utf-8'))['regions']
    dates = set()
    for file in args.trade:
        dates.update(pd.read_csv(file, usecols=['경매일자'])['경매일자'])
    dates = sorted(x for x in dates if x >= args.start)
    quota = Event()
    rows, statuses = [], []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for day, (record, status) in zip(dates, pool.map(lambda d: fetch(d, regions, archive, quota), dates), strict=True):
            rows.extend(record)
            statuses.append(dict(origin_date=day, status=status, region_lead_rows=len(record)))
            if len(statuses) % 25 == 0:
                print('IFS', len(statuses), 'of', len(dates), 'region-day-lead rows', len(rows), flush=True)
    pd.DataFrame(rows, columns=['region','origin_date','run_utc','lead','forecast_date','rain_mm','temp_c','hours']).to_csv(
        args.out/'ifs_region_forecasts.csv', index=False)
    pd.DataFrame(statuses).to_csv(args.out/'ifs_fetch_status.csv', index=False)
    print(pd.DataFrame(statuses).status.value_counts().to_string(), flush=True)


if __name__ == '__main__':
    main()

