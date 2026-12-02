"""Evaluate the new KMA features on the exact dated 2025/2026 cabbage split."""
import argparse
from dataclasses import asdict, dataclass
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch

import compare_cabbage_history_weather as base
import compare_exact7_fno_high as fno
import compare_exact7_tail_models as lgb
from core import sha, writejson
from evaluate_window_external_fno_qwen import paired_ranges
from window_external_cohort import DATE, KEYS, ROOT


KMA = ROOT/'data/at_daily_external_2018_2026_v02_kma'
BASE = ROOT/'model_results/cabbage_exact7_history_weather_v01'


@dataclass(frozen=True)
class Arm:
    name: str
    short: bool
    era5: bool
    lag: int = 1
    ifs_rows_only: bool = False
    ifs: bool = False


ARMS=(
    Arm('short_kma',True,False),Arm('long_kma',False,False),
    Arm('long_kma_lag8',False,False,lag=8),
    Arm('short_era5_kma',True,True),Arm('long_era5_kma',False,True),
    Arm('ifs_matched_kma_control',True,True,ifs_rows_only=True),
    Arm('ifs_matched_kma_added',True,True,ifs_rows_only=True,ifs=True),
)


def prepare(folder,ref):
    weather=folder/'national_daily_with_reports_weather_and_kma.csv'
    daily,eligible,old_arrays,design=base.load(fno.SOURCE,weather,base.OFFICIAL)
    fields=json.loads((folder/'manifest.json').read_text(encoding='utf-8'))['feature_groups']['kma']
    weather_daily=pd.read_csv(folder/'cabbage_weather_features.csv',usecols=KEYS+fields+['kma_observation_date'],
                              parse_dates=[DATE,'kma_observation_date'],float_precision='round_trip').sort_values(DATE)
    if not (weather_daily[DATE]-weather_daily.kma_observation_date).eq(pd.Timedelta(days=1)).all():
        raise ValueError('Station features are not matched to the previous KST day')
    national=pd.read_csv(fno.SOURCE,usecols=KEYS,parse_dates=[DATE])
    dates=pd.DatetimeIndex(national.loc[national.item.eq(base.CROP),DATE].sort_values())
    pos=dates.get_indexer(daily[DATE])
    ix=pos[:,None]+np.arange(1-fno.WINDOW,1)
    if (ix<0).any():
        raise ValueError('KMA sequences do not match the source trading windows')
    groups={}
    for lag in (1,8):
        align=weather_daily.set_index(DATE)[fields].copy()
        align.index+=pd.Timedelta(days=lag-1)
        selected=align.reindex(dates).to_numpy(dtype=np.float32)[ix]
        renamed=[f'lag{lag}_{key}' for key in fields]
        groups[lag]=(selected,renamed)
        eligible[renamed]=align.reindex(eligible[DATE]).to_numpy()
    variants={}
    for a in ARMS:
        old=old_arrays[2 if a.ifs else 1 if a.era5 else 0]
        matrix,names=groups[a.lag]
        cols=list(lgb.FEATURES)+names
        if a.era5:
            cols+=design['observed_columns']
        if a.ifs:
            cols+=design['ifs_columns']
        variants[a.name]=(np.concatenate([old,matrix],axis=-1),cols)
    saved=pd.read_csv(ref/'cohort.csv',parse_dates=[DATE,'resolved_at'],float_precision='round_trip')
    fields_copy=KEYS+['spike_label','resolved_at','run_id']
    checked=saved[fields_copy].merge(eligible[fields_copy],on=KEYS,validate='one_to_one',suffixes=('_saved','_current'))
    if not len(saved)==len(checked) or any(
            not checked[c+'_saved'].eq(checked[c+'_current']).all() for c in fields_copy if c not in KEYS):
        raise ValueError('The reference weather-free evaluation dates or exact labels changed')
    cohort=saved[KEYS+['window']].merge(eligible,on=KEYS,validate='one_to_one')
    return eligible,cohort,variants,fields


def forecast(eligible,query,variants,cutoff):
    known=eligible.loc[eligible.resolved_at.lt(cutoff)]
    if not known.resolved_at.max()<query[DATE].min():
        raise ValueError('A weather model trained on an unresolved outcome')
    results=query[KEYS+['spike_label','resolved_at','run_id','ifs_support']].copy()
    results['fold']=cutoff.strftime('%Y-%m-%d')
    training_log=[]
    for a in ARMS:
        training=known[known[DATE].ge(base.START_SHORT)] if a.short else known
        samples=query
        if a.ifs_rows_only:
            training=training[training.ifs_support]
            samples=query[query.ifs_support]
        matrix,columns=variants[a.name]
        train_x,test_x=fno.normalized(matrix,training.row_id,samples.row_id)
        results.loc[samples.index,'fno_'+a.name]=fno.fit(train_x,test_x,training.y_current.to_numpy(),
                                                       samples.current_cut.to_numpy(),'quantile')
        results.loc[samples.index,'lightgbm_'+a.name]=base.fit_lgb(training,samples,columns)
        training_log.append(dict(variant=a.name,fold=cutoff,n_train=len(training),n_test=len(samples),
                                 last_train_label=training.resolved_at.max()))
        print(cutoff.date(),a.name,'trained on',len(training),'scored',len(samples),flush=True)
    return results,training_log


def summarize(frame,cuts,split):
    for key,limit in cuts.items():
        frame['alert_'+key]=frame[key].ge(limit)
    out=[]
    for span,rows in [('all',frame),('H1',frame[frame[DATE].dt.month.le(6)]),
                      ('H2',frame[frame[DATE].dt.month.ge(7)])]:
        for name in cuts:
            sub=rows.dropna(subset=[name])
            if len(sub):
                out.append(dict(split=split,span=span,**base.metric(sub,name,sub[name])))
    return pd.DataFrame(out)


def contrasts(frame,path):
    archive=pd.read_csv(path,date_format='%Y-%m-%d',parse_dates=[DATE,'resolved_at'],float_precision='round_trip')
    pairs=(('short_market','short_kma'),('long_market','long_kma'),
           ('short_kma','long_kma'),('short_era5','short_era5_kma'),('long_era5','long_era5_kma'),
           ('long_era5','long_kma_lag8'),('long_kma_lag8','long_kma'),
           ('ifs_matched_kma_control','ifs_matched_kma_added'))
    got=[c for c in archive if c.startswith(('fno_','lightgbm_'))]
    key_fields=KEYS+['run_id','spike_label','resolved_at']
    merged=frame.merge(archive[key_fields+got],on=key_fields,validate='one_to_one')
    if len(merged)!=len(frame):
        raise ValueError('KMA and reference dates changed')
    result=[]
    for model,(start,stop) in product(('fno','lightgbm'),pairs):
        a,b=f'{model}_{start}',f'{model}_{stop}'
        if not merged[a].notna().eq(merged[b].notna()).all():
            raise ValueError('KMA and reference input coverage differ')
        matches=merged.dropna(subset=[a,b])
        change,low,high=paired_ranges(matches,a,b,np.random.default_rng(61))
        result.append(dict(before=a,after=b,n=len(matches),delta_ap=change,low=low,high=high))
    return pd.DataFrame(result)


@threadpool_limits.wrap(limits=2)
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kma',type=Path,default=KMA)
    parser.add_argument('--reference',type=Path,default=BASE)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--threads',type=int,default=3)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(args.threads)
    eligible,cohort,variants,fields=prepare(args.kma,args.reference)
    writejson(args.out/'design.json',dict(
        arms=[asdict(a) for a in ARMS],same_split_as=sha(args.reference/'cohort.csv'),
        weather_source=sha(args.kma/'manifest.json'),fields=fields,
        target_days=7,target_gain=.20,threshold_calibration_year=2025,holdout_year=2026))
    predictions={}
    training=[]
    for layer,year in [('calibration',2025),('evaluation',2026)]:
        blocks=[]
        for start in pd.date_range(f'{year}-01-01',periods=4,freq='QS'):
            rows=cohort.loc[cohort.window.eq(layer)&cohort[DATE].ge(start)
                            &cohort[DATE].lt(start+pd.DateOffset(months=3))]
            scores,log=forecast(eligible,rows,variants,start)
            blocks.append(scores)
            training.extend(log)
        predictions[layer]=pd.concat(blocks,ignore_index=True)
        if layer=='calibration':
            history=predictions[layer]
            if not history.resolved_at.lt(base.START_EVALUATION).all():
                raise ValueError('The calibration set contains an outcome from the evaluation year')
            cuts=base.cut_table(history)
            writejson(args.out/'protocol_before_evaluation.json',dict(
                cuts=cuts,n=len(history),last_resolved=history.resolved_at.max(),
                design_sha=sha(args.out/'design.json')))
            print('2025 alert cutoffs saved',flush=True)
    metrics=[]
    for split,frame in predictions.items():
        metrics.append(summarize(frame,cuts,split))
        frame.to_csv(args.out/f'{split}_predictions.csv',index=False,encoding='utf-8-sig')
    metrics=pd.concat(metrics,ignore_index=True)
    paired=contrasts(predictions['evaluation'],args.reference/'evaluation_predictions.csv')
    metrics.to_csv(args.out/'metrics.csv',index=False,encoding='utf-8-sig')
    paired.to_csv(args.out/'paired_ap.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(training).to_csv(args.out/'fit_cutoffs.csv',index=False,encoding='utf-8-sig')
    print(metrics.query("split=='evaluation' and span=='all'").to_string(index=False),flush=True)


if __name__=='__main__':
    main()
