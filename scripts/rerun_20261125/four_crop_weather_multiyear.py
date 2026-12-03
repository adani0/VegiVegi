"""Apply the cabbage study's locked weather comparison separately to four vegetables."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from build_four_crop_kma import OUT as WEATHER, REGIONS
from cabbage_multiyear_paper_check import kma, base, lgb, fno, DATE, KEYS, model_cuts
from core import sha, writejson
from window_external_cohort import PRICE


METHODS=['fno_market','fno_weather','lightgbm_market','lightgbm_weather']
ARCHIVE=kma.ROOT/'model_results/cabbage_paper_multiyear_v01'
LAST=pd.Timestamp('2026-11-24')


def prepare(crop,fields):
    panel=pd.read_csv(fno.SOURCE,usecols=KEYS+[PRICE],parse_dates=[DATE],float_precision='round_trip')
    trades=panel[panel.item.eq(crop)].set_index(DATE)[PRICE].sort_index()
    official=pd.read_csv(base.OFFICIAL,usecols=KEYS+[PRICE],parse_dates=[DATE],float_precision='round_trip')
    official=official[official.item.eq(crop)].set_index(DATE)[PRICE].sort_index()
    prices=pd.concat([trades,official])
    prices=prices[~prices.index.duplicated(keep='last')]
    full,features=fno.dataset(fno.SOURCE,market=True)
    levels=lgb.dataset(fno.SOURCE)
    g=full[full.item.eq(crop)].merge(levels[KEYS+list(lgb.FEATURES)],on=KEYS,validate='one_to_one').sort_values(DATE)
    market=features[g.feature_index.to_numpy()]
    g['row_id']=np.arange(len(g))
    y=prices.reindex(g.resolved_at).to_numpy()
    valid=g.prior_high.notna()&np.isfinite(y)
    np.testing.assert_allclose(g.loc[valid,'origin_price'],prices.reindex(g.loc[valid,DATE]),atol=1.e-9,rtol=0)
    g['spike_label']=(y>=1.20*g.origin_price).astype(int)
    g['y_current']=np.log(y/g.origin_price)
    g['y_high']=np.log(y/g.prior_high)
    boundary=g.spike_label.ne(g.spike_label.shift())|g.feature_index.diff().ne(1)|~valid.shift(fill_value=False)
    g['run_id']=boundary.cumsum().where(valid&g.spike_label.eq(1),-1).astype(int)
    weather=pd.read_csv(WEATHER/'origin_weather.csv',parse_dates=[DATE,'kma_observation_date'],float_precision='round_trip')
    weather=weather[weather.item.eq(crop)].set_index(DATE)
    assert ((weather.index-weather.kma_observation_date).dt.days==1).all()
    positions=trades.index.get_indexer(g[DATE])
    assert (positions>=fno.WINDOW-1).all()
    ix=positions[:,None]+np.arange(1-fno.WINDOW,1)
    w=weather[fields].reindex(trades.index).to_numpy(dtype=np.float32)[ix]
    combined=np.concatenate([market,w],axis=-1)
    g[fields]=weather[fields].reindex(g[DATE]).to_numpy()
    return g[valid&g[DATE].le(LAST)].copy(),market,combined


@threadpool_limits.wrap(limits=2)
def compare(job):
    crop,out,fields=job
    directory=out/crop
    directory.mkdir()
    torch.set_num_threads(3)
    rows,market,combined=prepare(crop,fields)
    scores,fitlog=[],[]
    for start in pd.date_range('2021-01-01','2026-10-01',freq='QS'):
        train=rows[rows.resolved_at.lt(start)]
        test=rows[rows[DATE].ge(start)&rows[DATE].lt(start+pd.DateOffset(months=3))]
        assert not test.empty and train.resolved_at.max()<test[DATE].min()
        pred=test[KEYS+['spike_label','resolved_at','run_id']].copy()
        for suffix,array,cols in [('market',market,list(lgb.FEATURES)),('weather',combined,list(lgb.FEATURES)+fields)]:
            x,q=fno.normalized(array,train.row_id,test.row_id)
            pred['fno_'+suffix]=fno.fit(x,q,train.y_current.to_numpy(),test.current_cut.to_numpy(),'quantile')
            pred['lightgbm_'+suffix]=base.fit_lgb(train,test,cols)
        assert np.isfinite(pred[METHODS].to_numpy()).all()
        scores.append(pred)
        fitlog.append(dict(fold=start,n_train=len(train),last_train_target=train.resolved_at.max(),n_test=len(test)))
        if start.month==10:
            print(crop,start.year,'completed',flush=True)
    scored=pd.concat(scores,ignore_index=True)
    scored.to_csv(directory/'quarterly_scores.csv',index=False)
    pd.DataFrame(fitlog).to_csv(directory/'fit_audit.csv',index=False)
    metrics,cuts,frames=[],[],[]
    for year in range(2022,2027):
        cal=scored[scored[DATE].dt.year.eq(year-1)&scored.resolved_at.lt(pd.Timestamp(year,1,1))]
        test=scored[scored[DATE].dt.year.eq(year)].copy()
        thresholds=model_cuts(cal,METHODS)
        negatives=cal[cal.spike_label.eq(0)]
        for name in METHODS:
            cut=thresholds[name][crop]
            nfp=int(negatives[name].ge(cut).sum())
            assert nfp<=.10*len(negatives)
            cuts.append(dict(year=year,method=name,cal_days=len(cal),cal_negatives=len(negatives),
                             cal_false_alerts=nfp,cut=cut,last_cal_target=cal.resolved_at.max()))
            test['alert_'+name]=test[name].ge(cut)
            metrics.append(dict(item=crop,year=year,**base.metric(test,name,test[name])))
        frames.append(test)
    result=pd.concat(frames,ignore_index=True)
    assert not result.duplicated(KEYS).any()
    if crop=='배추':
        saved=pd.read_csv(ARCHIVE/'evaluation_predictions.csv',parse_dates=[DATE,'resolved_at'],float_precision='round_trip')
        keys=KEYS+['resolved_at','spike_label','run_id']
        matched=result.merge(saved,on=keys,validate='one_to_one',suffixes=('_new','_ref'))
        assert len(matched)==len(saved)==len(result)
        for model in METHODS:
            np.testing.assert_allclose(matched[model+'_new'],matched[model+'_ref'],rtol=1e-5,atol=1e-5)
            assert matched['alert_'+model+'_new'].equals(matched['alert_'+model+'_ref'])
    result.to_csv(directory/'evaluation_predictions.csv',index=False)
    pd.DataFrame(cuts).to_csv(directory/'thresholds.csv',index=False)
    pd.DataFrame(metrics).to_csv(directory/'annual_metrics.csv',index=False)
    totals=[]
    for name in METHODS:
        totals.append(dict(item=crop,**base.metric(result,name)))
    return totals


def run(out,workers):
    manifest=json.loads((WEATHER/'manifest.json').read_text())
    assert sha(WEATHER/'origin_weather.csv')==manifest['panel_sha']
    out.mkdir(parents=True,exist_ok=False)
    fields=manifest['fields']
    writejson(out/'protocol.json',dict(primary='배추',replication=list(REGIONS)[1:],fields=fields,
        stations=REGIONS,models=METHODS,reference_data_sha=sha(fno.SOURCE),weather_sha=manifest['panel_sha'],
        endpoint_price_sha=sha(base.OFFICIAL),last_origin=str(LAST.date()),train_start=2018,calibration_start=2021,
        evaluation_years=list(range(2022,2027)),target='exact 7 calendar days and >=20%',
        fit='quarterly expanding sample with labels strictly before quarter',cut='previous-year matured negative-day FPR <=10%, per crop and arm'))
    with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn')) as pool:
        total=pd.DataFrame([record for group in pool.map(compare,[(c,out,fields) for c in REGIONS]) for record in group])
    total=total.drop(columns=['ap'])
    total.to_csv(out/'four_crop_comparison.csv',index=False,encoding='utf-8-sig')
    print(total.to_string(index=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--workers',type=int,default=2)
    args=p.parse_args()
    run(args.out,args.workers)
