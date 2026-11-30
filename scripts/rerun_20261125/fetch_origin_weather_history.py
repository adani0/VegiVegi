"""Archive the same reanalysis product for all representative growing regions."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import pandas as pd
import requests


URL = 'https://archive-api.open-meteo.com/v1/archive'
FIELDS = ('temperature_2m_max','temperature_2m_min','precipitation_sum','soil_moisture_0_to_7cm_mean')


def obtain(job):
    name, coordinates, args = job
    path = args.out / f'{name}.json'
    lat,lon = coordinates
    data = dict(latitude=lat,longitude=lon,start_date=args.start,end_date=args.end,timezone='Asia/Seoul',
                models=args.model,daily=','.join(FIELDS))
    if path.exists():
        raw=path.read_bytes()
    else:
        for attempt in range(3):
            try:
                response=requests.get(URL,params=data,timeout=(8,30))
                response.raise_for_status()
                raw=response.content
                break
            except requests.RequestException:
                if attempt==2:
                    raise
                time.sleep(2**attempt)
    payload=json.loads(raw)
    daily=payload['daily']
    dates=pd.to_datetime(daily['time'])
    expected=pd.date_range(args.start,args.end,freq='D')
    if not dates.equals(expected):
        raise ValueError(f'Incomplete dates for {name}')
    values=pd.DataFrame({k:daily[k] for k in FIELDS}).assign(region=name,date=dates)
    if values[list(FIELDS)[:3]].isna().any().any():
        raise ValueError(f'The selected air/precipitation fields have missing dates in {name}')
    path.write_bytes(raw)
    return values


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ('start','end'):
        parser.add_argument('--'+k,required=True)
    for k in ('mapping','out'):
        parser.add_argument('--'+k,type=Path,required=True)
    parser.add_argument('--model',default='era5')
    parser.add_argument('--existing-only',action='store_true',help='Build from archived responses and record missing regions')
    a=parser.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    mapping=json.loads(a.mapping.read_text(encoding='utf-8'))
    available = {n:xy for n,xy in mapping['regions'].items() if not a.existing_only or (a.out / f'{n}.json').is_file()}
    if not available:
        raise ValueError('No selected region archive is available')
    with ThreadPoolExecutor(max_workers=3) as pool:
        records=list(pool.map(obtain,[(name,coordinates,a) for name,coordinates in available.items()]))
    joined=pd.concat(records,ignore_index=True).sort_values(['region','date'])
    joined.to_csv(a.out/'origin_weather.csv',index=False)
    (a.out/'coverage.json').write_text(json.dumps(dict(model=a.model,start=a.start,end=a.end,available=list(available),
        missing=sorted(set(mapping['regions'])-set(available))),indent=2),encoding='utf-8')
    print(f'{len(joined)} daily region records, {joined.region.nunique()} regions',flush=True)


if __name__=='__main__':
    main()
