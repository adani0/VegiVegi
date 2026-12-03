"""Compare expanded cabbage training history and available weather on new yearly splits."""
import argparse
from dataclasses import asdict, dataclass
from itertools import product
import json
from math import ceil
from pathlib import Path

from lightgbm import LGBMRegressor
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
import torch

import compare_exact7_fno_high as fno
import compare_exact7_tail_models as lgb
from core import sha, writejson
from evaluate_window_external_fno_qwen import model_cuts, paired_ranges
from window_external_cohort import DATE, KEYS, PRICE, ROOT


WEATHER = ROOT/'data/at_daily_external_2018_2026_v01/national_daily_with_reports_weather.csv'
OFFICIAL = (ROOT/'model_results/window_cabbage65_cumulative_v01/run_20261202_085720_991846'
            /'official_outcome_prices.csv')
CROP = '배추'
START_SHORT = pd.Timestamp('2024-01-01')
START_CALIBRATION = pd.Timestamp('2025-01-01')
START_EVALUATION = pd.Timestamp('2026-01-01')
NONOVERLAP = pd.Timestamp('2026-11-24')
LAST_PRIOR_ORIGIN = pd.Timestamp('2026-11-16')
GAIN = .20


@dataclass(frozen=True)
class Variant:
    name: str
    start: pd.Timestamp | None
    era5: bool = False
    ifs_rows_only: bool = False
    ifs_inputs: bool = False
    matched_updates: bool = False


VARIANTS = (
    Variant('short_market',START_SHORT), Variant('long_market',None),
    Variant('short_era5',START_SHORT,era5=True), Variant('long_era5',None,era5=True),
    Variant('short_era5_equal_updates',START_SHORT,era5=True,matched_updates=True),
    Variant('ifs_matched_control',START_SHORT,era5=True,ifs_rows_only=True),
    Variant('ifs_matched_added',START_SHORT,era5=True,ifs_rows_only=True,ifs_inputs=True),
)


def load(national, weather, official):
    groups=json.loads(weather.with_name('manifest.json').read_text(encoding='utf-8'))['feature_groups']
    observed,ifs = groups['observed'],groups['forecast']
    aux = pd.read_csv(weather, usecols=KEYS+observed+ifs+['origin_observation_date','ifs_run_utc'],
                      parse_dates=[DATE,'origin_observation_date'],float_precision='round_trip')
    aux=aux.loc[aux.item.eq(CROP)].sort_values(DATE)
    ifs_clock=pd.to_datetime(aux.ifs_run_utc,utc=True)
    if not ifs_clock.dropna().dt.tz_convert(None).eq(aux.loc[ifs_clock.notna(),DATE]).all():
        raise ValueError('An IFS run did not resolve to the origin day at 00 UTC')
    if not aux.loc[aux.origin_observation_date.notna(),'origin_observation_date'].eq(
            aux.loc[aux.origin_observation_date.notna(),DATE]-pd.Timedelta(days=8)).all():
        raise ValueError('Historical weather availability changed')
    base_fno,seq=fno.dataset(national,market=True)
    base_lgb=lgb.dataset(national)
    core=base_fno.loc[base_fno.item.eq(CROP)].merge(
        base_lgb[KEYS+list(lgb.FEATURES)],on=KEYS,validate='one_to_one')
    core=core.merge(aux,on=KEYS,how='left',validate='one_to_one')
    older=pd.read_csv(national,usecols=KEYS+[PRICE],parse_dates=[DATE],float_precision='round_trip')
    snapshot=pd.read_csv(official,usecols=KEYS+[PRICE],parse_dates=[DATE],float_precision='round_trip')
    snapshot=snapshot.loc[snapshot.item.eq(CROP)]
    old=older.loc[older.item.eq(CROP)]
    price=pd.concat([old,snapshot]).drop_duplicates(KEYS,keep='last').set_index(DATE)[PRICE].sort_index()
    latest=price.index.max()
    revised=old.merge(snapshot,on=KEYS,suffixes=('_old','_new'))
    revised_mask=~np.isclose(revised[PRICE+'_old'],revised[PRICE+'_new'],rtol=0.,atol=1.e-9)
    revised_days=set(revised.loc[revised_mask,DATE])
    core['actual_future_price']=price.reindex(core.resolved_at).to_numpy()
    core['complete_weather']=core[observed].notna().all(axis=1)
    core['complete_ifs']=core[ifs].notna().all(axis=1)
    core['spike_label']=core.actual_future_price.ge((1.+GAIN)*core.origin_price).astype(int)
    core['y_current']=np.log(core.actual_future_price/core.origin_price)
    core['y_high']=np.log(core.actual_future_price/core.prior_high)
    core['ifs_support']=core.complete_ifs & core.complete_weather
    eligible=core.prior_high.notna()&core.actual_future_price.notna()
    if core.loc[eligible,DATE].isin(revised_days).any():
        affected=core.loc[eligible&core[DATE].isin(revised_days),DATE]
        raise ValueError(f'Evaluated origin price changed in newer official snapshot: {affected.tolist()}')
    if not core.loc[eligible,'complete_weather'].all():
        bad=core.loc[eligible&~core.complete_weather,DATE].tolist()
        raise ValueError(f'The ERA5 control would have different training rows: {bad}')
    np.testing.assert_allclose((core.y_high-core.high_cut)[eligible],
                               (core.y_current-core.current_cut)[eligible],atol=1.e-12)
    core['step'] = core.feature_index.diff()
    start=core.spike_label.ne(core.spike_label.shift())|core.step.ne(1)|~eligible.shift(fill_value=False)
    core['run_id']=start.cumsum().where(eligible&core.spike_label.eq(1),-1).astype(int)
    trading_dates=pd.DatetimeIndex(old[DATE].sort_values())
    matrix=aux.set_index(DATE)[observed].reindex(trading_dates).to_numpy(dtype=np.float32)
    indices=trading_dates.get_indexer(core[DATE])
    if (indices<fno.WINDOW-1).any():
        raise ValueError('An ERA5 window does not have its earlier trading dates')
    idx=indices[:,None]+np.arange(1-fno.WINDOW,1)
    price_seq=seq[core.feature_index.to_numpy()]
    observed_seq=np.concatenate([price_seq,matrix[idx]],axis=-1)
    ifs_now=core[ifs].to_numpy(dtype=np.float32)
    ifs_seq=np.concatenate([observed_seq,np.broadcast_to(
        ifs_now[:,None,:],(*observed_seq.shape[:2],len(ifs)))],axis=-1)
    core['row_id']=np.arange(len(core))
    design=dict(
        observed_columns=observed,ifs_columns=ifs,first_ifs=core.loc[core.complete_ifs,DATE].min(),
        latest_official_price=latest,market_snapshot_last=old[DATE].max(),weather_snapshot_last=aux[DATE].max(),
        latest_eligible_origin=core.loc[eligible,DATE].max(),revised_endpoint_dates=sorted(revised_days),
        new_nonoverlap_start=NONOVERLAP)
    return core,core[eligible].copy(),(price_seq,observed_seq,ifs_seq),design


def fit_lgb(training,query,columns,*,return_quantiles=False):
    estimates=[]
    for alpha in lgb.QUANTILES:
        model=LGBMRegressor(objective='quantile',alpha=alpha,**lgb.COMMON_LGB)
        model.fit(training[columns],training.y_high)
        estimates.append(model.predict(query[columns]))
    risk, quantiles = lgb.quantile_tail(np.column_stack(estimates),query.high_cut)
    return (risk, quantiles) if return_quantiles else risk


def choose_rows(frame, variant):
    use=pd.Series(True,index=frame.index)
    if variant.start is not None:
        use &= frame[DATE].ge(variant.start)
    if variant.ifs_rows_only:
        use &= frame.ifs_support
    return frame.loc[use]


def predict(eligible, arrays, query, cutoff, variants, design):
    known=eligible.loc[eligible.resolved_at.lt(cutoff)]
    if not known.resolved_at.max()<query[DATE].min():
        raise ValueError('A forecast trained on an unresolved outcome')
    results=query[KEYS+['spike_label','resolved_at','run_id','ifs_support','y_current']].copy()
    results['fold']=cutoff.strftime('%Y-%m-%d')
    evidence=[]
    for v in variants:
        training=choose_rows(known,v)
        query_supported=query.loc[query.ifs_support] if v.ifs_rows_only else query
        if len(query_supported)==0 or training.spike_label.nunique()!=2:
            raise ValueError(f'Insufficient matched observations for {v.name} in {cutoff}')
        variant_array=arrays[2 if v.ifs_inputs else 1 if v.era5 else 0]
        train_x,test_x=fno.normalized(variant_array,training.row_id,query_supported.row_id)
        updates=fno.EPOCHS*ceil(len(known)/128) if v.matched_updates else None
        results.loc[query_supported.index,'fno_'+v.name]=fno.fit(
            train_x,test_x,training.y_current.to_numpy(),query_supported.current_cut.to_numpy(),
            'quantile',updates=updates)
        if not v.matched_updates:
            columns=list(lgb.FEATURES)
            if v.era5:
                columns+=design['observed_columns']
            if v.ifs_inputs:
                columns+=design['ifs_columns']
            results.loc[query_supported.index,'lightgbm_'+v.name]=fit_lgb(training,query_supported,columns)
        evidence.append(dict(fold=cutoff.date(),variant=v.name,training_days=len(training),
                             training_positives=int(training.spike_label.sum()),first_origin=training[DATE].min(),
                             last_origin=training[DATE].max(),last_matured=training.resolved_at.max(),
                             fno_updates_per_seed=updates or fno.EPOCHS*ceil(len(training)/128),
                             evaluation_days=len(query_supported)))
        print(cutoff.date(),v.name,'fit on',len(training),'predicted',len(query_supported),flush=True)
    return results,pd.DataFrame(evidence)


def cut_table(past):
    scored=[c for c in past if c.startswith(('fno_','lightgbm_'))]
    return {c:model_cuts(past.dropna(subset=[c]),(c,))[c][CROP] for c in scored}


def metric(sample,rule,score=None):
    sent=sample['alert_'+rule]
    tp=int((sent&sample.spike_label.eq(1)).sum())
    fp=int((sent&sample.spike_label.eq(0)).sum())
    actual=sample.spike_label.eq(1)
    picked=sample[sent&actual]
    return dict(rule=rule,n=len(sample),actual_days=int(actual.sum()),actual_episodes=sample.loc[actual,'run_id'].nunique(),
                ap=average_precision_score(actual,score) if score is not None and actual.any() else np.nan,
                total_alerts=tp+fp,tp=tp,fp=fp,precision=tp/(tp+fp) if tp+fp else np.nan,
                recall=tp/int(actual.sum()) if actual.any() else np.nan,episodes=picked.run_id.nunique())


def evaluate(frame,cuts):
    for name,limit in cuts.items():
        frame['alert_'+name]=frame[name].ge(limit)
    unions = ('short_market','long_market','short_era5','long_era5',
              'ifs_matched_control','ifs_matched_added')
    for key in unions:
        frame['alert_union_'+key]=frame['alert_lightgbm_'+key]|frame['alert_fno_'+key]
    prefixes=[('all',frame),('H1',frame.loc[frame[DATE].dt.month.le(6)]),
              ('H2',frame.loc[frame[DATE].dt.month.ge(7)]),
              ('new_origins',frame.loc[frame[DATE].gt(LAST_PRIOR_ORIGIN)]),
              ('nonoverlap',frame.loc[frame[DATE].ge(NONOVERLAP)])]
    metrics=[]
    for span,group in prefixes:
        if group.empty:
            continue
        for name in cuts:
            subset=group.dropna(subset=[name])
            if len(subset):
                metrics.append(dict(span=span,**metric(subset,name,subset[name])))
        for name in unions:
            subset=group.dropna(subset=['fno_'+name,'lightgbm_'+name])
            if len(subset):
                metrics.append(dict(span=span,**metric(subset,'union_'+name)))
    return pd.DataFrame(metrics)


def paired(test):
    output=[]
    pairs=(('short_market','long_market'),('short_era5','long_era5'),
           ('short_market','short_era5'),('long_market','long_era5'),
           ('ifs_matched_control','ifs_matched_added'))
    for model in ('fno','lightgbm'):
        comparisons=(*pairs,('short_era5_equal_updates','long_era5')) if model=='fno' else pairs
        for before,after in comparisons:
            a,b=f'{model}_{before}',f'{model}_{after}'
            both=test.dropna(subset=[a,b])
            if not test[a].notna().eq(test[b].notna()).all():
                raise ValueError(f'Unmatched weather or lookback comparison: {a}, {b}')
            change,low,high=paired_ranges(both,a,b,np.random.default_rng(61))
            output.append(dict(before=a,after=b,n=len(both),delta_ap=change,low=low,high=high))
    return pd.DataFrame(output)


@threadpool_limits.wrap(limits=2)
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--national',type=Path,default=fno.SOURCE)
    parser.add_argument('--weather',type=Path,default=WEATHER)
    parser.add_argument('--official',type=Path,default=OFFICIAL)
    parser.add_argument('--threads',type=int,default=3)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(args.threads)
    core,eligible,arrays,design=load(args.national,args.weather,args.official)
    cohort=eligible.loc[eligible[DATE].ge(START_CALIBRATION)].copy()
    cohort['window']=np.where(cohort.resolved_at.lt(START_EVALUATION),'calibration',
                              np.where(cohort[DATE].ge(START_EVALUATION),'evaluation','gap_excluded'))
    cohort[KEYS+['spike_label','resolved_at','run_id','window','complete_weather','complete_ifs']].to_csv(
        args.out/'cohort.csv',index=False,encoding='utf-8-sig')
    writejson(args.out/'design.json',dict(
        **design,history_short_start=START_SHORT,calibration_year=2025,evaluation_year=2026,
        exact_endpoint_days=7,spike_increase=GAIN,weather_observation_gap_days=8,
        training_rule='exact label known before the quarter; newly trained at each quarter',
        variants=[asdict(v) for v in VARIANTS],fno_epochs=fno.EPOCHS,fno_seeds=fno.SEEDS,
        frozen_target_false_positive_rate=.10,national_sha=sha(args.national),weather_sha=sha(args.weather),
        latest_price_sha=sha(args.official),code_sha=sha(Path(__file__))))
    counts=cohort.groupby('window').spike_label.agg(['size','sum'])
    print('Rebuilt exact-day cohorts',counts.to_dict(orient='index'),flush=True)
    output={}
    training=[]
    cuts=None
    for layer,year in [('calibration',2025),('evaluation',2026)]:
        predictions=[]
        for start in pd.date_range(f'{year}-01-01',periods=4,freq='QS'):
            block=cohort.loc[cohort.window.eq(layer)&cohort[DATE].ge(start)
                             &cohort[DATE].lt(start+pd.DateOffset(months=3))]
            scored,log=predict(eligible,arrays,block,start,VARIANTS,design)
            predictions.append(scored)
            training.append(log)
        output[layer]=pd.concat(predictions,ignore_index=True)
        if layer=='calibration':
            cuts=cut_table(output[layer])
            writejson(args.out/'protocol_before_evaluation.json',dict(
                cutoffs=cuts,n=len(output[layer]),last_label=output[layer].resolved_at.max(),
                design_sha=sha(args.out/'design.json')))
            print('All alert cutoffs frozen on 2025 only',flush=True)
    reports=[]
    for layer,frame in output.items():
        result=evaluate(frame,cuts)
        reports.append(result.assign(split=layer))
        frame.to_csv(args.out/f'{layer}_predictions.csv',index=False,encoding='utf-8-sig')
    results=pd.concat(reports,ignore_index=True)
    results.to_csv(args.out/'metrics.csv',index=False,encoding='utf-8-sig')
    pd.concat(training,ignore_index=True).to_csv(args.out/'fit_cutoffs.csv',index=False,encoding='utf-8-sig')
    paired(output['evaluation']).to_csv(args.out/'paired_ap.csv',index=False,encoding='utf-8-sig')
    print(results.loc[results.split.eq('evaluation')&results.span.eq('all')].to_string(index=False),flush=True)


if __name__=='__main__':
    main()
