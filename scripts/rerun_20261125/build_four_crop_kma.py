"""Construct four market-crop panels from the same public KMA elements and lag."""
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd

import add_kma_station_weather as station
from core import sha, writejson
from window_external_cohort import DATE, KEYS, ROOT


OLD = ROOT/'data/at_daily_external_2018_2026_v02_kma'
OUT = ROOT/'data/at_daily_external_2018_2026_v03_four_crop_kma'
SITES = {212:'홍천',261:'해남',184:'제주',165:'목포',285:'합천',100:'대관령',268:'진도군'}
REGIONS = {'배추':{'홍천':212,'해남':261},'무':{'홍천':212,'제주':184},
           '양파':{'무안':165,'창녕':285},'대파':{'평창':100,'진도':268,'신안':165}}
ELEMENTS = ['07','08','10','21','12','35','59']


def save_trading_panel():
    """Publish a verified versioned join without overwriting either input."""
    target=OUT/'national_market_with_crop_kma.csv'
    if target.exists():
        raise FileExistsError(target)
    baseline=pd.read_csv(station.MARKET,parse_dates=[DATE],float_precision='round_trip')
    weather=pd.read_csv(OUT/'origin_weather.csv',parse_dates=[DATE,'kma_observation_date'],float_precision='round_trip')
    merged=station.join_preserving(baseline,weather)
    assert merged.kma_observation_date.notna().all()
    merged.to_csv(target,index=False,encoding='utf-8-sig')
    check=pd.read_csv(target,usecols=baseline.columns,parse_dates=[DATE],float_precision='round_trip')
    pd.testing.assert_frame_equal(check,baseline,check_exact=True)
    writejson(OUT/'panel_audit.json',dict(original_sha=sha(station.MARKET),weather_sha=sha(OUT/'origin_weather.csv'),
        result_sha=sha(target),trading_rows=len(merged),original_columns=len(baseline.columns),
        all_original_values_verified=True))


def build():
    if (OUT/'manifest.json').exists():
        raise FileExistsError(OUT/'manifest.json')
    raw=OUT/'raw_html'
    raw.mkdir(parents=True,exist_ok=True)
    cache=OUT/'parsed_tables'
    cache.mkdir(exist_ok=True)
    def fetch(job):
        key='_'.join(map(str,job))
        parsed=cache/(key+'.csv.gz')
        meta=cache/(key+'.json')
        if meta.exists():
            source=json.loads(meta.read_text())
            if sha(raw/source['archive'])!=source['sha256'] or sha(parsed)!=source['parsed_sha']:
                raise ValueError('Calendar cache mismatch: '+key)
            return pd.read_csv(parsed,parse_dates=['observation_date']),source
        rows,source=station.fetch(job,raw,SITES)
        df=pd.DataFrame(rows,columns=['station_id','station','observation_date','variable','value','displayed'])
        df=df[['station_id','station','observation_date','variable','value']]
        df.to_csv(parsed,index=False)
        source['parsed_sha']=sha(parsed)
        writejson(meta,source)
        return df,source
    jobs=list(product([s for s in SITES if s not in station.STATIONS],range(2017,2027),ELEMENTS))
    sources,frames=[],[]
    with ThreadPoolExecutor(max_workers=5) as pool:
        for index,(df,source) in enumerate(pool.map(fetch,jobs),1):
            sources.append(source)
            frames.append(df)
            if index%35==0:
                print(index,'/',len(jobs),'official tables',flush=True)
    added=pd.concat(frames)
    added=added[added.observation_date.between('2017-12-01','2026-12-01')]
    wide=added.pivot(index=['station_id','station','observation_date'],columns='variable',values='value').reset_index()
    old=pd.read_csv(OLD/'station_daily.csv',parse_dates=['observation_date'],float_precision='round_trip')
    wide=pd.concat([old,wide],ignore_index=True)
    assert not wide.duplicated(['station_id','observation_date']).any()
    fields=json.loads((OLD/'manifest.json').read_text())['feature_groups']['kma']
    panels=[]
    for crop,sites in REGIONS.items():
        _,panel,_=station.summarize(wide[wide.station_id.isin(sites.values())],crop=crop)
        panels.append(panel[KEYS+['kma_observation_date']+fields])
    panel=pd.concat(panels,ignore_index=True)
    orig=pd.read_csv(OLD/'cabbage_weather_features.csv',usecols=panels[0].columns,parse_dates=[DATE,'kma_observation_date'],float_precision='round_trip')
    pd.testing.assert_frame_equal(orig[panels[0].columns].reset_index(drop=True),panels[0].reset_index(drop=True))
    assert not panel.duplicated(KEYS).any() and (panel[DATE]-panel.kma_observation_date).dt.days.eq(1).all()
    panel.to_csv(OUT/'origin_weather.csv',index=False)
    wide.to_csv(OUT/'station_daily.csv',index=False)
    pd.DataFrame(sources).to_csv(OUT/'new_source_index.csv',index=False)
    coverage=panel.groupby('item')[fields].count()
    coverage.to_csv(OUT/'weather_coverage.csv')
    print(coverage.T,flush=True)
    writejson(OUT/'manifest.json',dict(regions=REGIONS,stations=SITES,fields=fields,calendar_lag=1,
        cutoff='2026-12-01',source=station.URL,new_annual_tables=len(jobs),reference=sha(OLD/'station_daily.csv'),
        panel_sha=sha(OUT/'origin_weather.csv'),sources_sha=sha(OUT/'new_source_index.csv')))
    save_trading_panel()


if __name__=='__main__':
    build()
