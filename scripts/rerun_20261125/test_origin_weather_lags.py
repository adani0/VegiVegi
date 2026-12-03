"""Move station observations back in calendar time before applying fixed origin weights."""
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing

import numpy as np
import pandas as pd
from paired_origin_weather_release import DATA, DATE, CROPS, OUT as REFERENCE, WEATHER, compare, sha

OUT=REFERENCE.parent/'four_crop_origin_weather_lags_v01'
LAGS=(1,3,7,14)

def station_fields(raw):
    fields={}
    for name,part in raw.groupby('station_id'):
        obs=part.set_index('observation_day').sort_index().asfreq('D')
        block=obs.drop(columns='station_id').add_suffix('_prev_day')
        for field in ['temp_mean_c','temp_min_c','temp_max_c','humidity_pct','sunshine_h','cloud_tenths']:
            for days,minimum in [(3,2),(7,5)]:
                block[f'{field}_mean_{days}d']=obs[field].rolling(days,min_periods=minimum).mean()
        for key,event in [('hot30',obs.temp_max_c.ge(30).where(obs.temp_max_c.notna())),('frost',obs.temp_min_c.lt(0).where(obs.temp_min_c.notna()))]:
            block[key+'_days_7d']=event.rolling(7,min_periods=5).sum()
        for days in (7,28):
            block[f'rain_reported_sum_{days}d']=obs.rain_mm.rolling(days,min_periods=1).sum()
            block[f'rain_reported_days_{days}d']=obs.rain_mm.notna().astype(float).rolling(days,min_periods=days).sum()
        for col in block:fields.setdefault(col,{})[name]=block[col]
    return {col:pd.DataFrame(sites) for col,sites in fields.items()}

def prepare():
    raw_path=DATA/'station_observations.csv.gz'
    weight_path=DATA/'origin_station_weights.csv.gz'
    fields=station_fields(pd.read_csv(raw_path,parse_dates=['observation_day'],float_precision='round_trip'))
    weights=pd.read_csv(weight_path,parse_dates=['day'],float_precision='round_trip')
    OUT.mkdir(exist_ok=True)
    protocol=dict(lags=LAGS,source_weather_sha=sha(raw_path),source_weights_sha=sha(weight_path),
                  reference_protocol=json.loads((REFERENCE/'protocol.json').read_text()),alignment='station-level summaries ending t minus L calendar days, weighted with shipment shares from t-7 through t-1')
    (OUT/'protocol.json').write_text(json.dumps(protocol,indent=2,ensure_ascii=False))
    for crop in CROPS:
        release=pd.read_csv(REFERENCE/crop/'release.csv.gz',parse_dates=[DATE],float_precision='round_trip').set_index(DATE)
        w=weights[weights.item.eq(crop)].pivot(index='day',columns='station_id',values='prior7_national_share').reindex(release.index)
        for lag in LAGS:
            out=release.copy()
            for col,values in fields.items():
                z=values.shift(lag).reindex(index=w.index,columns=w.columns)
                cov=w.where(z.notna()).sum(axis=1)
                result=(w*z).sum(axis=1,min_count=1)/cov.where(cov.gt(0))
                if lag==1:
                    np.testing.assert_allclose(result,release[col],atol=1e-8,rtol=1e-8,equal_nan=True)
                out[col]=result
                out[col+'_coverage']=cov.where(release.prior7_weight_kg.gt(0))
            if lag>1:
                folder=OUT/f'lag{lag}'/crop
                folder.mkdir(parents=True,exist_ok=True)
                out.to_csv(folder/'release.csv.gz')
    print('Verified original station-weighted weather on all four crops. Starting lag comparisons.',flush=True)

def run(job):
    crop,lag=job
    return [dict(lag_days=lag,**r) for r in compare(crop,output_dir=OUT/f'lag{lag}',market_reference=REFERENCE) if r['rule'].endswith('weather')]

def main():
    prepare()
    result=[pd.read_csv(REFERENCE/'comparison.csv').assign(lag_days=lambda t:np.where(t.rule.str.endswith('weather'),1,0))]
    with ProcessPoolExecutor(4,mp_context=multiprocessing.get_context('spawn')) as pool:
        for group in pool.map(run,[(crop,lag) for lag in LAGS[1:] for crop in CROPS]):
            result.append(pd.DataFrame(group))
    out=pd.concat(result,ignore_index=True).sort_values(['item','rule','lag_days'])
    out.to_csv(OUT/'comparison.csv',index=False)
    print(out[['item','rule','lag_days','actual_episodes','episodes','fp','tp','ap']].to_string(index=False),flush=True)
if __name__=='__main__':main()
