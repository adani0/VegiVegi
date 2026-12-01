"""Calibrate rebound rescue on past low-confidence alerts, without using the later outcomes."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import evaluate_exact7_rebound_rescue as rescue


base=rescue.base
DATE,KEYS,TEST_START=rescue.DATE,rescue.KEYS,rescue.TEST_START
GOAL=rescue.GOAL
FIRST=rescue.ROOT/'model_results/exact7_rebound_rescue_v01'
LINEAR=('dip_upside','above_typical','recent_gain','ret1','ret3','ret7','ret14','month_sin','month_cos',
        'dip_turn','weekly_mad','log_weekday_volume')


def mechanism(data):
    return data.assign(dip_upside=data.dip_28.clip(lower=0),above_typical=(-data.dip_28).clip(lower=0),
        recent_gain=data.ret1.clip(lower=0),dip_turn=data.dip_28.clip(lower=0)*data.ret1,
        daily_turn=data.ret1-data.ret3/3,median_can_cover=data.dip_28.ge(GOAL),
        normalized_dip=data.dip_28/np.maximum(.025,data.weekly_mad),
        rising_below_typical=data.ret1.clip(lower=0).where(data.dip_28.gt(0),0.))


def forecast(data,origins,cutoff):
    history=data[data.target_date.lt(cutoff)&data.local_departure.notna()]
    issue=origins.merge(data,on=KEYS,validate='one_to_one')
    if len(issue)!=len(origins) or history.target_date.max()>=issue[DATE].min():
        raise ValueError('A recovery model used a not yet resolved outcome or mismatched forecast key')
    output=[]
    for item,sample in issue.groupby('item'):
        t=history[history.item.eq(item)]
        pivot=cutoff-pd.Timedelta(days=365)
        early=t[t.target_date.lt(pivot)]
        calibration=t[t[DATE].ge(pivot)]
        cols=list(LINEAR)
        result=sample[KEYS].copy()
        scale=np.maximum(.04,sample.weekly_mad.fillna(.10))
        scale_c=np.maximum(.04,calibration.weekly_mad.fillna(.10))
        for name,estimator in [('ridge_recovery',Ridge(alpha=25.)),('huber_recovery',HuberRegressor(alpha=1.,max_iter=500))]:
            model=make_pipeline(SimpleImputer(strategy='median',add_indicator=True),StandardScaler(),estimator)
            residual=(calibration.local_departure-model.fit(early[cols],early.local_departure).predict(calibration[cols]))/scale_c
            center=model.fit(t[cols],t.local_departure).predict(sample[cols])
            threshold=(GOAL-sample.dip_28-center)/scale
            target=np.empty(len(sample))
            values=np.empty(len(sample))
            regime=sample.median_can_cover.to_numpy()
            trend=sample.ret1.gt(0).to_numpy()
            for deep, rising in product((False,True),repeat=2):
                selection=(regime==deep)&(trend==rising)
                if not selection.any():
                    continue
                history_group=calibration.median_can_cover.eq(deep)&calibration.ret1.gt(0).eq(rising)
                samples=np.sort(residual[history_group])
                if len(samples)<30:
                    samples=np.sort(residual)
                target[selection]=(len(samples)-np.searchsorted(samples,threshold.to_numpy()[selection],side='left')+1)/(len(samples)+2)
                values[selection]=np.expm1(sample.dip_28.to_numpy()[selection]+center[selection]+
                                           scale.to_numpy()[selection]*np.quantile(samples,.9))
            result[name]=target
            result[name+'_r90']=values
        output.append(result)
    return pd.concat(output,ignore_index=True)


def stress_mask(known,rows,rank):
    limits=known[known.anchor_84].groupby('item').tail_high.quantile(rank)
    return rows.anchor_84 & rows.tail_high.lt(rows.item.map(limits))


def fit_two_channels(known,fields,mode,depth_rank,momentum_rank):
    first,second=fields
    active=known[known.anchor_84].dropna(subset=list(fields))
    plan={}
    for label,part in base.partitions(active,mode):
        if len(part)<12 or part.spike_label.sum()<4:
            continue
        depth=part[first].quantile(depth_rank)
        momentum=part[second].quantile(momentum_rank)
        # Preserve prior true alerts lacking depth by lowering the momentum threshold to cover them.
        weak_hit=part.loc[part[first].lt(depth)&part.spike_label.eq(1),second]
        if not weak_hit.empty:
            momentum=min(momentum,weak_hit.min())
        plan[str(label)]={first:float(depth),second:float(momentum)}
    return plan


def choose(past):
    epochs=[('fit',past,past)]+[(fold,past[past.resolved_at.lt(pd.Timestamp(fold))],rows)
        for fold,rows in list(past.groupby('fold'))[1:]]
    families={
        'geometry':(('dip_28','ret1'),('dip_weekday','daily_turn'),('dip_28','recent_gain'),('dip_28','within_3')),
        'conditional_quantiles':(('scaled_28',),('scaled_weekday',),('split_rebound',),
                                  ('scaled_28','split_rebound'),('scaled_weekday','recent_gain')),
        'local_recovery':(('local_rebound',),('local_rebound','ret1')),
        'linear_recovery':(('ridge_recovery',),('huber_recovery',),('ridge_recovery','huber_recovery'),
                            ('ridge_recovery','ret1'),('huber_recovery','dip_28')),
        'combined_recovery':(('ridge_recovery','local_rebound'),('huber_recovery','split_rebound'),
                             ('local_rebound','split_rebound'),('ridge_recovery','dip_weekday','ret1'))}
    cases=[]
    for name,known,rows in epochs:
        challenge=stress_mask(known,rows,.60)
        cases.append(dict(fold=name,eligible=int(challenge.sum()),true=int((challenge&rows.spike_label.eq(1)).sum()),
                          false=int((challenge&rows.spike_label.eq(0)).sum())))
    result=[]
    selected=[]
    for family,signals in families.items():
        variants=[]
        for fields,mode,rank,training_scope in product(signals,('pooled','crop','regime'),(.15,.30,.45,.60),('all_80','low_score')):
            logs=[]
            for name,known,rows in epochs:
                group=known if training_scope=='all_80' else known.assign(anchor_84=stress_mask(known,known,.60))
                plan=base.fit_scalar(group,fields,mode,rank)
                eligible=rows.assign(anchor_84=stress_mask(known,rows,.60))
                flagged=base.scalar_sent(eligible,fields,mode,plan)
                fp,tp=base.losses(eligible,flagged)
                logs.append((fp,tp,plan))
            variants.append(dict(family=family,scope='rescue_66',spec=(fields,mode,rank),training_scope=training_scope,plan=logs[0][2],
                fit_fp=logs[0][0],fit_tp=logs[0][1],forward_fp=sum(x[0] for x in logs[1:]),forward_tp=sum(x[1] for x in logs[1:]),
                supporting_folds=sum(x[0]>0 and not x[1] for x in logs[1:])))
        result.extend(variants)
        eligible=[r for r in variants if r['fit_tp']==r['forward_tp']==0 and r['forward_fp']>0 and r['plan']]
        selected.append(max(eligible,key=lambda r:(r['supporting_folds'],r['forward_fp'],r['fit_fp'])) if eligible else
                        dict(family=family,scope='rescue_66',spec=None,plan={}))
    dual=[]
    channels=(('dip_28','rising_below_typical'),('dip_weekday','rising_below_typical'),
              ('normalized_dip','daily_turn'),('normalized_dip','ridge_recovery'))
    for fields,mode,a,b in product(channels,('pooled','crop'),(.35,.55,.70),(.25,.45,.65)):
        trials=[]
        for _,prior,rows in epochs:
            active=rows.assign(anchor_84=stress_mask(prior,rows,.60))
            plan=fit_two_channels(prior,fields,mode,a,b)
            trials.append((*base.losses(active,base.scalar_sent(active,fields,mode,plan)),plan))
        dual.append(dict(family='depth_or_momentum',scope='rescue_66',spec=(fields,mode,[a,b]),plan=trials[0][2],
            fit_fp=trials[0][0],fit_tp=trials[0][1],forward_fp=sum(x[0] for x in trials[1:]),
            forward_tp=sum(x[1] for x in trials[1:]),supporting_folds=sum(x[0]>0 and not x[1] for x in trials[1:])))
    result.extend(dual)
    viable=[r for r in dual if r['fit_tp']==r['forward_tp']==0 and r['forward_fp']>0 and r['plan']]
    selected.append(max(viable,key=lambda r:(r['supporting_folds'],r['forward_fp'],r['fit_fp'])) if viable else
                    dict(family='depth_or_momentum',scope='rescue_66',spec=None,plan={}))
    return selected,pd.DataFrame(result),pd.DataFrame(cases)


def read_split(name,data):
    frame=pd.read_csv(FIRST/f'{name}_predictions.csv',parse_dates=[DATE,'resolved_at'],float_precision='round_trip')
    features=('dip_28','dip_weekday','ret1','within_3','recent_gain','daily_turn','normalized_dip','rising_below_typical')
    return frame.merge(data[KEYS+[x for x in features if x not in frame]],on=KEYS,validate='one_to_one')


@threadpool_limits.wrap(limits=2)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('data','out'):
        p.add_argument('--'+key,required=True,type=Path)
    a=p.parse_args()
    if (a.out/'comparison.csv').exists():
        raise FileExistsError('Use a new results folder')
    a.out.mkdir(parents=True,exist_ok=True)
    raw=mechanism(rescue.dataset(a.data))
    old=read_split('past',raw)
    if len(old)!=811 or not old.resolved_at.lt(TEST_START).all():
        raise ValueError('Historical date limit failed')
    prior=pd.concat([frame.merge(forecast(raw,frame[KEYS],pd.Timestamp(fold)),on=KEYS,validate='one_to_one')
                    for fold,frame in old.groupby('fold')],ignore_index=True)
    chosen,records,pools=choose(prior)
    valid=[r for r in chosen if r['spec']]
    primary=max(valid,key=lambda r:(r['supporting_folds'],r['forward_fp'],r['fit_fp']))['family'] if valid else None
    rescue.audit.baseline.warning.c.writejson(a.out/'protocol_before_test.json',dict(
        history_through=prior.resolved_at.max(),primary=primary,chosen=chosen,target='exactly 7 calendar days and >=20%',
        earlier_challenge='bottom 60% of the high-model probabilities among historical alerts by crop, from strictly earlier folds',
        original_results_source=str(FIRST.name),source_sha=rescue.audit.baseline.warning.c.sha(a.data)))
    test=read_split('test',raw)
    test=test.merge(forecast(raw,test[KEYS],TEST_START),on=KEYS,validate='one_to_one')
    score,status,first=rescue.compare(test,chosen)
    choices=test.loc[test.anchor_84&~test.anchor_66,KEYS+['spike_label','ridge_recovery','huber_recovery',
        'ridge_recovery_r90','huber_recovery_r90']].merge(status.pivot(index=KEYS,columns='method',values='sent').reset_index(),
        on=KEYS,validate='one_to_one')
    if score.iloc[:2][['fp','tp','detected','first_dates_kept']].to_numpy().tolist()!=[[80,37,27,27],[66,34,24,24]]:
        raise ValueError('Archived 80/66 alert counts changed')
    for name,table in dict(comparison=score,case_predictions=choices,past_candidates=records,past_challenge=pools,first_alert_dates=first).items():
        table.to_csv(a.out/f'{name}.csv',index=False,encoding='utf-8-sig')
    print('Primary from historical stress challenge:',primary,flush=True)
    print(pools.to_string(index=False),flush=True)
    print(score[['method','fp','tp','detected','first_dates_kept','rescued_tp','rescued_fp']].to_string(index=False),flush=True)


if __name__=='__main__':
    main()
