"""Quarterly, paired cabbage FNO study. All origin dates use past-only weights."""
import argparse,json
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
import compare_cabbage_kma_weather as kma
from add_kma_station_weather import summarize
from fetch_cabbage_origin_weight_history import ROOT,OUT as DATA,CITIES
from evaluate_window_external_fno_qwen import model_cuts
from cabbage_multiyear_paper_check import DATE,KEYS
from window_anomaly_fixed_fpr import cutoff

OUT=ROOT/'model_results/cabbage_four_origin_weighted_v01'
OLD=ROOT/'model_results/cabbage_paper_multiyear_v01'
NEW=['equal4','weighted4','weighted4_delay']
BASE=['fno_market','fno_weather']

def observations(fields):
    historical=pd.read_csv(ROOT/'data/at_daily_external_2018_2026_v03_four_crop_kma/station_daily.csv')
    historical=historical[historical.station_id.isin([212,261,100])]
    seosan=pd.read_csv(DATA/'seosan_daily.csv')
    station=pd.concat([historical,seosan],ignore_index=True)
    station['observation_date']=pd.to_datetime(station.observation_date)
    assert not station.duplicated(['station_id','observation_date']).any()
    assert set(station.station_id)=={212,261,100,129}
    single,_,_=summarize(station)
    matrices=[]
    for sid in [212,261,100,129]:
        one=single[single.station_id.eq(sid)].set_index('kma_observation_date')[fields].sort_index()
        one.index+=pd.Timedelta(days=1)
        matrices.append(one)
    return matrices

def weights(dates,delay):
    manifest=pd.read_csv(DATA/'manifest.csv')
    assert len(manifest)==3456 and manifest.groupby('start').market.nunique().eq(32).all()
    vol=pd.read_csv(DATA/'origin_daily.csv',parse_dates=['date']).set_index('date').sort_index()
    assert vol.index.equals(pd.date_range(vol.index.min(),vol.index.max()))
    ref=pd.read_csv(kma.fno.SOURCE,usecols=KEYS+['거래물량_kg'],parse_dates=[DATE]).query("item=='배추'").set_index(DATE)['거래물량_kg']
    unresolved=vol.all_kg.le(0)&ref.reindex(vol.index).gt(0)
    vol.loc[unresolved]=np.nan
    lagged=vol.rolling(7,min_periods=7).sum().shift(delay).reindex(dates)
    q=lagged[CITIES].clip(lower=0)
    share=q.div(q.sum(axis=1,min_count=4).replace(0,np.nan),axis=0)
    coverage=q.sum(axis=1,min_count=4).div(lagged.all_kg.where(lagged.all_kg>0))
    report=share.assign(coverage=coverage,last_included=dates-pd.Timedelta(days=delay))
    report.to_csv(OUT/f'weights_lag{delay}.csv',index_label='date')
    assert ((share.sum(axis=1,min_count=4).dropna()-1).abs()<1e-9).all()
    return share.to_numpy()

def inputs(arm, rows, matrix, fields):
    national=pd.read_csv(kma.fno.SOURCE,usecols=KEYS,parse_dates=[DATE])
    dates=pd.DatetimeIndex(national[national.item.eq('배추')][DATE].sort_values())
    indexed=dates.get_indexer(rows[DATE])
    assert (indexed>=27).all()
    seq=indexed[:,None]+np.arange(-27,1)
    weather=np.stack([table.reindex(dates).to_numpy() for table in observations(fields)],axis=1)
    old=np.mean(weather[:,:2,:],axis=1)
    np.testing.assert_allclose(old[seq],matrix[rows.row_id,:,-len(fields):],rtol=1e-6,atol=1e-6,equal_nan=True)
    w=(np.full((len(dates),4),.25) if arm=='equal4' else weights(dates,1 if arm=='weighted4' else 8))
    # Identical 4-station support for each weather field in the equal and weighted controls.
    vals=(weather*w[:,:,None]).sum(axis=1)
    if arm=='weighted4':
        frame=pd.DataFrame(vals,index=dates,columns=fields)
        frame.join(pd.read_csv(OUT/'weights_lag1.csv',parse_dates=['date']).set_index('date')).to_csv(OUT/'weighted_weather_input.csv',index_label='date')
    new=matrix.copy()
    new[rows.row_id,:,-len(fields):]=vals[seq]
    return new

def train(arm):
    OUT.mkdir(exist_ok=True)
    eligible,_,variants,fields=kma.prepare(kma.KMA,kma.BASE)
    matrix=inputs(arm,eligible,variants['long_kma'][0],fields)
    saved=pd.read_csv(OLD/'quarterly_scores.csv',parse_dates=[DATE,'resolved_at'],float_precision='round_trip')
    chunks=[]
    torch.set_num_threads(3)
    with threadpool_limits(limits=2):
        for start in pd.date_range('2021-01-01','2026-10-01',freq='QS'):
            fit=eligible[eligible.resolved_at.lt(start)]
            query=eligible[eligible[DATE].ge(start)&eligible[DATE].lt(start+pd.DateOffset(months=3))]
            assert fit.resolved_at.max()<query[DATE].min()
            x,z=kma.fno.normalized(matrix,fit.row_id,query.row_id)
            scores=kma.fno.fit(x,z,fit.y_current.to_numpy(),query.current_cut.to_numpy(),'quantile')
            assert np.isfinite(scores).all()
            chunks.append(query[KEYS+['resolved_at','spike_label','run_id']].assign(**{arm:scores}))
            if start.quarter==4: print(arm,start.year,'done',flush=True)
    result=pd.concat(chunks,ignore_index=True)
    assert result[KEYS+['resolved_at','spike_label','run_id']].equals(saved[KEYS+['resolved_at','spike_label','run_id']])
    result.to_csv(OUT/(arm+'_scores.csv'),index=False)

def compare():
    keys=KEYS+['resolved_at','spike_label','run_id']
    scores=pd.read_csv(OLD/'quarterly_scores.csv',parse_dates=[DATE,'resolved_at'],float_precision='round_trip')[keys+BASE]
    for name in NEW:
        more=pd.read_csv(OUT/(name+'_scores.csv'),parse_dates=[DATE,'resolved_at'],float_precision='round_trip')
        assert more[keys].equals(scores[keys])
        scores[name]=more[name]
    thresholds=[];metrics=[];days=[]
    for year in range(2022,2027):
        start=pd.Timestamp(year,1,1)
        cal=scores[scores[DATE].dt.year.eq(year-1)&scores.resolved_at.lt(start)]
        test=scores[scores[DATE].dt.year.eq(year)].copy()
        past_neg=cal[cal.spike_label.eq(0)]
        for model in BASE+NEW:
            limit=model_cuts(cal,[model])[model]['배추']
            test['alert_'+model]=test[model].ge(limit)
            thresholds.append(dict(year=year,model=model,limit=limit,prior_neg=len(past_neg),cal_fp=past_neg[model].ge(limit).sum()))
            metrics.append(dict(year=year,**kma.base.metric(test,model,test[model])))
        days.append(test)
    days=pd.concat(days); assert len(days)==1495
    baseline=pd.read_csv(OLD/'evaluation_predictions.csv',float_precision='round_trip')
    for model in BASE: assert np.array_equal(days['alert_'+model],baseline['alert_'+model])
    days.to_csv(OUT/'daily.csv',index=False);pd.DataFrame(thresholds).to_csv(OUT/'thresholds.csv',index=False)
    annual=pd.DataFrame(metrics);annual.to_csv(OUT/'annual.csv',index=False)
    total=annual.groupby('rule')[['episodes','tp','fp','total_alerts']].sum()
    total['mean_annual_ap']=annual.groupby('rule').ap.mean()
    total.to_csv(OUT/'total.csv')
    episodes=[]
    for rid,g in days[days.spike_label.eq(1)].groupby('run_id'):
        row=dict(run_id=rid,start=g[DATE].min(),end=g[DATE].max())
        for model in BASE+NEW: row[model]=g.loc[g['alert_'+model],DATE].min()
        episodes.append(row)
    ep=pd.DataFrame(episodes)
    assert len(ep)==116
    ep.to_csv(OUT/'episodes.csv',index=False)
    # Paired within-year block resampling, assigning an intact episode to its first origin.
    rng=np.random.default_rng(61)
    deltas=[]
    for ref in ['fno_weather','equal4','fno_market']:
        draws=np.zeros((9999,2))
        for year,grp in days.groupby(days[DATE].dt.year):
            first=grp[DATE].min()
            block=(grp[DATE]-first).dt.days//14
            units=np.zeros((block.max()+1,2))
            fp=(grp.alert_weighted4.astype(int)-grp['alert_'+ref].astype(int))*grp.spike_label.eq(0)
            np.add.at(units[:,1],block,fp)
            yr=ep[ep.start.dt.year.eq(year)]
            np.add.at(units[:,0],(yr.start-first).dt.days//14,yr.weighted4.notna().astype(int)-yr[ref].notna().astype(int))
            draws+=units[rng.integers(len(units),size=(len(draws),len(units)))].sum(axis=1)
        for j,name in enumerate(['episodes','fp']):
            low,high=np.quantile(draws[:,j],[.025,.975])
            deltas.append(dict(reference=ref,measure=name,delta=total.loc['weighted4',name]-total.loc[ref,name],low=low,high=high))
    pd.DataFrame(deltas).to_csv(OUT/'paired_ranges.csv',index=False)
    print(total.to_string());print(annual[annual.rule.isin(['fno_weather','weighted4'])].pivot(index='year',columns='rule',values=['episodes','fp']))
    print(ep.loc[ep.start.eq('2026-07-03')].to_string(index=False))
if __name__=='__main__':
    import sys
    if sys.argv[1]=='compare':compare()
    else:train(sys.argv[1])



