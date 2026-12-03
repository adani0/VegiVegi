"""Append KMA's public daily station observations without altering the existing panels."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date
import gzip
from itertools import product
import json
from pathlib import Path
import re
import time

from bs4 import BeautifulSoup
import numpy as np
import pandas as pd
import requests

from core import sha, writejson
from window_external_cohort import DATE, KEYS, ROOT


URL = 'https://www.weather.go.kr/w/weather/land/past-obs/obs-by-element.do'
STATIONS = {212:'홍천',261:'해남'}
FIELDS = {'07':'temp_mean_c','08':'temp_max_c','10':'temp_min_c','21':'rain_mm',
          '28':'new_snow_cm','06':'wind_m_s','12':'humidity_pct','35':'sunshine_h','59':'cloud_tenths'}
AUX = ROOT/'data/at_daily_external_2018_2026_v01/national_daily_with_reports_weather.csv'
MARKET = ROOT/'data/at_market_rebuilt_exact7_v01/full_panel/national_exact7_with_market_features.csv'
CROP='배추'


def fetch(job, folder, station_names=STATIONS):
    station,year,code = job
    params={'stn':station,'yy':year,'obs':code}
    for attempt in range(3):
        try:
            response=requests.get(URL,params=params,timeout=25)
            response.raise_for_status()
            page=BeautifulSoup(response.content,'html.parser')
            selected=[page.select_one(f'#select-{field} option[selected]') for field in ('stn','yy','obs')]
            if tuple(str(s.get('value')) if s else None for s in selected)!=tuple(map(str,job)):
                raise ValueError(f'The source did not select {job}')
            table=page.select_one('table.table-col')
            cells=[[c.get_text(' ',strip=True) for c in tr.select('th,td')] for tr in table.select('tr')]
            if cells[0]!=['일자',*(f'{m}월' for m in range(1,13))] or len(cells[1:32])!=31:
                raise ValueError(f'KMA annual calendar did not match {job}')
            data=[]
            for day, row in enumerate(cells[1:32],1):
                if len(row)!=13 or row[0]!=f'{day}일':
                    raise ValueError(f'KMA day labels changed for {job}')
                for month,raw in enumerate(row[1:],1):
                    try:
                        when=date(year,month,day)
                    except ValueError:
                        continue
                    value=float(raw) if re.fullmatch(r'[+-]?\d+(?:\.\d+)?',raw) else np.nan
                    data.append((station,station_names[station],pd.Timestamp(when),FIELDS[code],value,raw))
            saved=folder/f'station_{station}_{year}_{code}.html.gz'
            saved.write_bytes(gzip.compress(response.content,mtime=0))
            source=dict(station=station,year=year,element=code,variable=FIELDS[code],
                        url=response.url,archive=saved.name,sha256=sha(saved))
            return data,source
        except (requests.RequestException,ValueError,AttributeError):
            if attempt==2:
                raise
            time.sleep(attempt+1)


def summarize(stations, crop=CROP):
    rows=[]
    for site,group in stations.groupby('station_id'):
        a=group.set_index('observation_date').sort_index().asfreq('D')
        out=pd.DataFrame(index=a.index)
        for name in ('temp_mean_c','temp_min_c','temp_max_c','humidity_pct','wind_m_s','sunshine_h','cloud_tenths'):
            out['kma_'+name+'_1d']=a[name]
            out['kma_'+name+'_3d']=a[name].rolling(3,min_periods=2).mean()
            out['kma_'+name+'_7d']=a[name].rolling(7,min_periods=5).mean()
        out['kma_hot30_days_7d']=a.temp_max_c.ge(30).where(a.temp_max_c.notna()).rolling(7,min_periods=5).sum()
        out['kma_frost_days_7d']=a.temp_min_c.lt(0).where(a.temp_min_c.notna()).rolling(7,min_periods=5).sum()
        for col,stem in [('rain_mm','rain'),('new_snow_cm','snow')]:
            for n in (1,3,7,28):
                # Separate the sum of explicitly reported amounts from coverage of the observation.
                out[f'kma_{stem}_reported_sum_{n}d']=a[col].rolling(n,min_periods=1).sum()
                out[f'kma_{stem}_reported_days_{n}d']=a[col].notna().rolling(n,min_periods=n).sum()
        out['kma_observation_date']=out.index
        out['station_id']=site
        rows.append(out.reset_index(drop=True))
    per_site=pd.concat(rows,ignore_index=True)
    value_cols=[x for x in per_site if x.startswith('kma_') and x!='kma_observation_date']
    group=per_site.groupby('kma_observation_date')[value_cols]
    combined=group.mean().where(group.count().eq(stations.station_id.nunique()))
    training=[f'kma_{name}_{span}d' for name in ('temp_mean_c','temp_min_c','temp_max_c',
                                                'humidity_pct','wind_m_s','sunshine_h','cloud_tenths')
              for span in (3,7) if combined[f'kma_{name}_{span}d'].notna().any()]
    training+=['kma_hot30_days_7d','kma_frost_days_7d','kma_rain_reported_sum_7d',
               'kma_rain_reported_days_7d','kma_rain_reported_sum_28d','kma_rain_reported_days_28d']
    combined=combined.reset_index()
    combined['item']=crop
    # Completed KST calendar day before a trade; historical snapshots may contain later revisions.
    combined[DATE]=combined.kma_observation_date+pd.Timedelta(days=1)
    return per_site,combined,training


def join_preserving(source, extra):
    joined=source.merge(extra,on=KEYS,how='left',sort=False,validate='one_to_one')
    pd.testing.assert_frame_equal(source,joined[source.columns],check_dtype=True)
    return joined


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--last-observation',type=date.fromisoformat,required=True)
    parser.add_argument('--external',type=Path,default=AUX)
    parser.add_argument('--market',type=Path,default=MARKET)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    raw=args.out/'raw_html'
    raw.mkdir()
    jobs=list(product(STATIONS,range(2017,args.last_observation.year+1),FIELDS))
    values=[]
    sources=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,(data,source) in enumerate(pool.map(lambda job:fetch(job,raw),jobs),1):
            values.extend(data)
            sources.append(source)
            if i%30==0 or i==len(jobs):
                print(f'{i}/{len(jobs)} public KMA tables acquired',flush=True)
    day=pd.DataFrame(values,columns=['station_id','station','observation_date','variable','value','displayed_value'])
    day=day.loc[day.observation_date.between('2017-12-01',pd.Timestamp(args.last_observation))].copy()
    day['station_id']=day.station_id.astype(int)
    day.to_csv(args.out/'station_daily_long.csv',index=False,encoding='utf-8-sig')
    wide=day.pivot(index=['station_id','station','observation_date'],columns='variable',values='value').reset_index()
    wide.to_csv(args.out/'station_daily.csv',index=False,encoding='utf-8-sig')
    station_features,kma,training=summarize(wide)
    station_features.to_csv(args.out/'station_weather_features.csv',index=False,encoding='utf-8-sig')
    kma.to_csv(args.out/'cabbage_weather_features.csv',index=False,encoding='utf-8-sig')
    external=pd.read_csv(args.external,parse_dates=[DATE],float_precision='round_trip')
    market=pd.read_csv(args.market,parse_dates=[DATE],float_precision='round_trip')
    joined=join_preserving(external,kma)
    joined.to_csv(args.out/'national_daily_with_reports_weather_and_kma.csv',index=False,encoding='utf-8-sig')
    from_old=[c for c in external if c not in market]
    market_weather=join_preserving(market,external[KEYS+from_old])
    market_weather=join_preserving(market_weather,kma)
    market_weather.to_csv(args.out/'national_market_weather_panel.csv',index=False,encoding='utf-8-sig')
    coverage=[]
    for field,group in day.groupby(['station_id','variable']):
        valid=group.loc[group.value.notna(),'observation_date']
        coverage.append(dict(station=field[0],variable=field[1],observed=len(valid),start=valid.min(),
                             last=valid.max(),calendar_rows=len(group),missing=int(group.value.isna().sum())))
    pd.DataFrame(coverage).to_csv(args.out/'station_coverage.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(sources).to_csv(args.out/'source_index.csv',index=False,encoding='utf-8-sig')
    manifest=json.loads(args.external.with_name('manifest.json').read_text(encoding='utf-8'))
    manifest['feature_groups']['kma']=training
    metadata=dict(source_url=URL,stations=STATIONS,original_external_rows=len(external),
                  original_market_rows=len(market),external_sha=sha(args.external),market_sha=sha(args.market),
                  kma_fields=FIELDS,calendar_end=args.last_observation,kst_observation_lag=1,
                  blank_values='preserved; reported sums and reporting counts are separate',
                  joined_cabbage_rows=int(joined.loc[joined.item.eq(CROP),'kma_temp_mean_c_3d'].notna().sum()),
                  kma_primary_columns=training,original_columns_preserved=True,
                  no_numeric_values=sorted(x for x in FIELDS.values() if wide[x].notna().sum()==0))
    writejson(args.out/'manifest.json',{**manifest,'kma':metadata})
    print(metadata,flush=True)


if __name__=='__main__':
    main()
