"""Evaluate market and shipment-weighted weather on identical exact-seven-day outcomes."""
import json
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from four_crop_weather_multiyear import METHODS, LAST, DATE, KEYS, PRICE, fno, lgb, base, model_cuts
from core import sha
from rebuild_four_crop_shipments import ROOT, OUT as DATA, CROPS

SOURCE=DATA/'training_market_origin_weather.csv.gz'
OUT=ROOT/'model_results/four_crop_paired_origin_weather_v01'
WEATHER=[f'{var}_mean_{n}d' for var in ('temp_mean_c','temp_min_c','temp_max_c','humidity_pct','sunshine_h','cloud_tenths') for n in (3,7)]
WEATHER+=['hot30_days_7d','frost_days_7d','rain_reported_sum_7d','rain_reported_days_7d','rain_reported_sum_28d','rain_reported_days_28d']

def prepare_release(src, weather_fields=WEATHER):
    panel=pd.read_csv(src,parse_dates=[DATE],float_precision='round_trip').sort_values(DATE).set_index(DATE)
    rows,market=fno.dataset(src,market=True)
    variables=lgb.dataset(src)
    rows=rows.merge(variables[KEYS+list(lgb.FEATURES)],on=KEYS,validate='one_to_one').sort_values(DATE)
    idx=panel.index.get_indexer(rows[DATE])
    assert (idx>=fno.WINDOW-1).all() and np.array_equal(rows.feature_index,np.arange(len(rows)))
    weather=panel[weather_fields].to_numpy(dtype='float32')[idx[:,None]+np.arange(1-fno.WINDOW,1)]
    augmented=np.concatenate([market,weather],axis=-1)
    rows[weather_fields]=panel[weather_fields].reindex(rows[DATE]).to_numpy()
    rows['y_high']=np.log(rows.endpoint_price/rows.prior_high)
    rows['y_current']=np.log(rows.endpoint_price/rows.origin_price)
    valid=rows.y_current.notna()&rows.prior_high.notna()
    rows['spike_label']=rows.endpoint_price.ge(1.20*rows.origin_price).astype(int)
    np.testing.assert_array_equal(rows.loc[valid,'spike_label'],panel.spike20.reindex(rows.loc[valid,DATE]).to_numpy())
    boundary=rows.spike_label.ne(rows.spike_label.shift())|rows.feature_index.diff().ne(1)|~valid.shift(fill_value=False)
    rows['run_id']=boundary.cumsum().where(valid&rows.spike_label.eq(1),-1).astype(int)
    eligible=rows.loc[valid&rows[DATE].le(LAST)]
    return eligible, market, augmented


def compare(item, *, output_dir=OUT, market_reference=None, weather_fields=WEATHER):
    torch.set_num_threads(1)
    folder=output_dir/item
    eligible, market, augmented = prepare_release(folder/'release.csv.gz', weather_fields)
    pieces=[]
    for start in pd.date_range('2021-01-01','2026-10-01',freq='QS'):
        path=folder/f'{start.date()}.csv'
        if path.exists():
            pred=pd.read_csv(path,parse_dates=[DATE,'resolved_at'],float_precision='round_trip')
        else:
            fit=eligible[eligible.resolved_at.lt(start)]
            test=eligible[eligible[DATE].ge(start)&eligible[DATE].lt(start+pd.DateOffset(months=3))]
            assert fit.resolved_at.max()<test[DATE].min()
            pred=test[KEYS+['resolved_at','spike_label','run_id']].copy()
            for name,arr,fields in [('market',market,list(lgb.FEATURES)),('weather',augmented,list(lgb.FEATURES)+weather_fields)]:
                if name=='market' and market_reference is not None:
                    ref=pd.read_csv(market_reference/item/path.name,parse_dates=[DATE,'resolved_at'],float_precision='round_trip')
                    check=KEYS+['resolved_at','spike_label','run_id']
                    pd.testing.assert_frame_equal(ref[check].reset_index(drop=True),pred[check].reset_index(drop=True))
                    for model in ['fno_market','lightgbm_market']:
                        pred[model]=ref[model].to_numpy()
                    continue
                x,q=fno.normalized(arr,fit.feature_index,test.feature_index)
                pred['fno_'+name]=fno.fit(x,q,fit.y_current.to_numpy(),test.current_cut.to_numpy(),'quantile')
                pred['lightgbm_'+name]=base.fit_lgb(fit,test,fields)
            assert np.isfinite(pred[METHODS].to_numpy()).all()
            tmp=path.with_suffix('.tmp')
            pred.to_csv(tmp,index=False)
            tmp.replace(path)
        pieces.append(pred)
        if start.quarter==4:print(item,start.year,'scored',flush=True)
    scores=pd.concat(pieces,ignore_index=True)
    metrics=[];tests=[];thresholds=[]
    for year in range(2022,2027):
        cutoff=pd.Timestamp(year,1,1)
        hist=scores[(scores[DATE].dt.year==year-1)&scores.resolved_at.lt(cutoff)]
        block=scores[scores[DATE].dt.year==year].copy()
        cuts=model_cuts(hist,METHODS)
        for name in METHODS:
            limit=cuts[name][item]
            neg=hist.loc[hist.spike_label==0,name]
            assert neg.ge(limit).mean()<=0.100000001
            thresholds.append(dict(item=item,year=year,method=name,cutoff=limit,last_calibration_target=hist.resolved_at.max()))
            block['alert_'+name]=block[name]>=limit
            metrics.append(dict(item=item,year=year,**base.metric(block,name,block[name])))
        tests.append(block)
    total=pd.concat(tests,ignore_index=True)
    assert not total.duplicated(KEYS).any()
    total.to_csv(folder/'evaluation_predictions.csv',index=False)
    pd.DataFrame(thresholds).to_csv(folder/'thresholds.csv',index=False)
    pd.DataFrame(metrics).to_csv(folder/'annual_metrics.csv',index=False)
    return [dict(item=item,**base.metric(total,k,total[k])) for k in METHODS]

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    config=dict(source_sha256=sha(SOURCE),start='2018-01-01',last=str(LAST.date()),weather=WEATHER,models=METHODS,calibration='previous calendar year with known outcomes, 10% maximum negative-day false alert rate',target='exact 7 calendar days >=20%',fit='expanding quarterly',evaluation_years=list(range(2022,2027)))
    metadata=OUT/'protocol.json'
    if metadata.exists() and json.loads(metadata.read_text())!=config:raise ValueError('Conflicting prior run')
    metadata.write_text(json.dumps(config,indent=2,ensure_ascii=False))
    all_rows=pd.read_csv(SOURCE,parse_dates=[DATE],float_precision='round_trip')
    for crop in CROPS:
        folder=OUT/crop
        folder.mkdir(exist_ok=True)
        all_rows[(all_rows.item==crop)&all_rows[DATE].ge(config['start'])].to_csv(folder/'release.csv.gz',index=False)
    with ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('spawn')) as pool:
        records=[r for group in pool.map(compare,CROPS) for r in group]
    df=pd.DataFrame(records)
    df.to_csv(OUT/'comparison.csv',index=False)
    print(df.to_string(index=False),flush=True)
if __name__=='__main__':main()
