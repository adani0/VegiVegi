"""Forecast seven-day recovery separately and replay safeguards for the 66-FP rule."""
import argparse
from itertools import product
import json
from pathlib import Path

from lightgbm import LGBMClassifier, LGBMRegressor
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import RobustScaler
from threadpoolctl import threadpool_limits

import evaluate_exact7_tail_alert_filters as base
from window_external_cohort import DATE, KEYS, PRICE, ROOT, TEST_START


models=base.models
audit=base.audit
GOAL=audit.LOG_TARGET
SCORES=('scaled_28','scaled_weekday','split_rebound','local_rebound')
COLS=(*models.FEATURES,'dip_28','dip_weekday','recent_bounce','low_volume_price_move')
LGB={**models.COMMON_LGB,'n_estimators':200}
OLD=ROOT/'model_results/exact7_tail_alert_filter_v01'


def dataset(path):
    data=models.dataset(path)
    raw=pd.read_csv(path,parse_dates=[DATE]).sort_values(KEYS)
    fields=[]
    for _,rows in raw.groupby('item'):
        p=np.log(rows[PRICE])
        reference=p.groupby(rows[DATE].dt.dayofweek).transform(lambda x:x.shift(1).rolling(8,min_periods=4).median())
        recent_low=p.shift(1).rolling(7,min_periods=4).min()
        fields.append(rows[KEYS].assign(dip_weekday=reference-p,recent_bounce=p-recent_low))
    rows=data.merge(pd.concat(fields),on=KEYS,validate='one_to_one')
    rows['dip_28']=-rows.price_above_median
    rows['local_departure']=rows.ret7_realized-rows.dip_28
    rows['end_above_typical']=rows.local_departure.ge(0)
    rows['low_volume_price_move']=rows.ret1*rows.log_weekday_volume.clip(upper=0)
    for tag in ('28','weekday'):
        fitted=rows[['dip_'+tag,'weekly_mad']].assign(floor=.025).max(axis=1)
        rows['capacity_'+tag]=fitted
        rows['scaled_return_'+tag]=rows.ret7_realized/fitted
        rows['scaled_target_'+tag]=GOAL/fitted
    valid=rows.local_departure.notna()&rows.target_from_median.notna()
    np.testing.assert_allclose((rows.local_departure-rows.target_from_median)[valid],
                               (rows.ret7_realized-GOAL)[valid],atol=1e-13)
    return rows


def quantiles(train,x,target,fields):
    return np.column_stack([LGBMRegressor(objective='quantile',alpha=a,**LGB).fit(train[fields],train[target])
                            .predict(x[fields]) for a in models.QUANTILES])


def local_scores(train,query):
    fields=['dip_28','dip_weekday','ret1','ret3','ret7','ret14','weekly_mad','log_weekday_volume',
            'recent_bounce','month_sin','month_cos']
    parts=[]
    for item,group in query.groupby('item'):
        known=train[train.item.eq(item)]
        scaler=RobustScaler().fit(known[fields])
        a=scaler.transform(known[fields])
        b=scaler.transform(group[fields])
        a=np.nan_to_num(a,nan=0).clip(-5,5)
        b=np.nan_to_num(b,nan=0).clip(-5,5)
        distances,inds=NearestNeighbors(n_neighbors=80).fit(a).kneighbors(b)
        departure=known.local_departure.to_numpy()[inds]
        weight=np.exp(-np.square(distances/np.maximum(.25,distances[:,-1,None])))
        above=departure>=group.target_from_median.to_numpy()[:,None]
        risk=((weight*above).sum(axis=1)+4*known.spike20.mean())/(weight.sum(axis=1)+4)
        midpoint=np.median(departure,axis=1)+group.dip_28.to_numpy()
        parts.append(group[KEYS].assign(local_rebound=risk,local_return50=np.expm1(midpoint)))
    return pd.concat(parts,ignore_index=True)


def predict(data,origin,cutoff):
    train=data[data.target_date.lt(cutoff)&data.spike20.notna()&data.local_departure.notna()]
    query=origin.merge(data,on=KEYS,validate='one_to_one')
    if len(query)!=len(origin) or not query.spike_label.eq(query.spike20).all() or not query.resolved_at.eq(query.target_date).all():
        raise ValueError('Dates or outcome labels differ from the fixed exact-seven cohort')
    if train.target_date.max()>=query[DATE].min():
        raise ValueError('A new model saw an unavailable price outcome')
    fields=list(COLS)
    result=query[KEYS].copy()
    for tag in ('28','weekday'):
        raw=quantiles(train,query,'scaled_return_'+tag,fields)
        probability,level=models.quantile_tail(raw,query['scaled_target_'+tag])
        result['scaled_'+tag]=probability
        result['scaled_return90_'+tag]=np.expm1(query['capacity_'+tag]*level[:,8])
        result['scaled_return50_'+tag]=np.expm1(query['capacity_'+tag]*level[:,5])
    median_model=LGBMClassifier(**LGB).fit(train[fields],train.end_above_typical.astype(int))
    recovery=median_model.predict_proba(query[fields])[:,1]
    result['recover_to_median']=recovery
    result['split_rebound']=np.nan
    target=query.target_from_median
    for restored in (True,False):
        # With a positive target above the median, only the recovered branch may hit.
        # A target below the median accepts the entire recovered branch and part of the other branch.
        active=target.ge(0) if restored else target.lt(0)
        if active.any():
            levels=quantiles(train[train.end_above_typical.eq(restored)],query[active],'local_departure',fields)
            tail,_=models.quantile_tail(levels,target[active])
            if restored:
                result.loc[active,'split_rebound']=recovery[active]*np.where(target[active].eq(0),1.,tail)
            else:
                result.loc[active,'split_rebound']=recovery[active]+(1-recovery[active])*tail
    result=result.merge(local_scores(train,query),on=KEYS,validate='one_to_one')
    if not np.isfinite(result[list(SCORES)]).all().all() or not result[list(SCORES)].apply(lambda x:x.between(0,1)).all().all():
        raise ValueError('Missing predictions or invalid probabilities')
    print(f'{cutoff.date()} {len(train)} historical outcomes; {len(query)} forecasts',flush=True)
    return result


def annotate_66(past,rule):
    cols,mode,rank=rule['spec']
    frames=[]
    for fold,group in past.groupby('fold'):
        earlier=past[past.resolved_at.lt(pd.Timestamp(fold))]
        plan=base.fit_scalar(earlier,cols,mode,rank)
        frames.append(group.assign(anchor_66=base.scalar_sent(group,cols,mode,plan)))
    return pd.concat(frames,ignore_index=True)


def action(rows,cols,mode,plan,scope):
    gate=base.scalar_sent(rows,cols,mode,plan)
    return (rows.anchor_66|gate) if scope=='rescue_66' else gate


def choose(past,old66):
    cols,mode,_=old66['spec']
    full=past.assign(anchor_66=base.scalar_sent(past,cols,mode,old66['plan']))
    regimes=[('fit',past,full)]+[(fold,past[past.resolved_at.lt(pd.Timestamp(fold))],valid)
                              for fold,valid in list(past.groupby('fold'))[1:]]
    families={
        'baseline_rescue':('rescue_66',(('dip_28','ret1'),('fno_price',),('r90_pred',))),
        'scaled_rescue':('rescue_66',(('scaled_28',),('scaled_weekday',),('scaled_28','scaled_weekday'))),
        'split_rescue':('rescue_66',(('split_rebound',),('split_rebound','ret1'),('split_rebound','fno_price'))),
        'local_rescue':('rescue_66',(('local_rebound',),('local_rebound','split_rebound'))),
        'new_veto':('filter_80',((*[(name,) for name in SCORES],('scaled_28','split_rebound'),
                               ('split_rebound','tail_high'),('local_rebound','tail_high'))))}
    chosen,records=[],[]
    for family,(scope,designs) in families.items():
        options=[]
        for fields,mode,quantile in product(designs,('pooled','crop','regime'),(.15,.30,.45,.6)):
            plans=[base.fit_scalar(known,fields,mode,quantile) for _,known,_ in regimes]
            decisions=[action(target,fields,mode,plan,scope) for (_,_,target),plan in zip(regimes,plans,strict=True)]
            losses=[base.losses(target,sent) for (_,_,target),sent in zip(regimes,decisions,strict=True)]
            safe=[base.losses(target,base.scalar_sent(target,fields,mode,plan))
                        for (_,_,target),plan in zip(regimes,plans,strict=True)]
            options.append(dict(family=family,scope=scope,spec=(fields,mode,quantile),plan=plans[0],
                fit_fp=losses[0][0],fit_tp=losses[0][1],forward_fp=sum(x[0] for x in losses[1:]),
                forward_tp=sum(x[1] for x in losses[1:]),solo_forward_safe_fp=sum(fp for fp,tp in safe[1:] if tp==0),
                fold_losses={key:dict(fp=fp,tp=tp) for (key,_,_),(fp,tp) in zip(regimes,losses,strict=True)}))
        records.extend(options)
        eligible=[r for r in options if r['fit_tp']==r['forward_tp']==0 and r['forward_fp']>0 and r['plan']]
        chosen.append(max(eligible,key=lambda r:(r['forward_fp'],r['solo_forward_safe_fp'],r['fit_fp'])) if eligible else
                      dict(family=family,scope=scope,spec=None,plan={}))
    return chosen,pd.DataFrame(records)


def compare(rows,selected):
    case=rows.anchor_84 & ~rows.anchor_66
    hits=rows.anchor_84 & rows.spike_label.eq(1)
    ref=rows.assign(anchor_70=rows.anchor_84)
    score,changes,first=[],[],[]
    for method,plan in [('reference_80',None),('reference_66',None),*((a['family'],a) for a in selected)]:
        if plan and plan['spec']:
            cols,mode,_=plan['spec']
            sent=action(rows,cols,mode,plan['plan'],plan['scope'])
        else:
            sent=rows.anchor_66 if method=='reference_66' else rows.anchor_84
        if (sent&~rows.anchor_84).any():
            raise ValueError('A rescue added a date outside the fixed 80 alarms')
        stat,times=base.METRIC(ref,sent)
        old=times.old_first.notna()
        score.append(dict(method=method,active=(plan is not None and plan['spec'] is not None),
            rescued_tp=int((case&sent&hits).sum()),rescued_fp=int((case&sent&~hits).sum()),
            same_true_dates=bool(hits.eq(sent&rows.spike_label.eq(1)).all()),
            first_dates_kept=int(times.loc[old,'old_first'].eq(times.loc[old,'new_first']).sum()),**stat))
        changes.append(rows.loc[case,KEYS].assign(method=method,sent=sent[case]))
        first.append(times.assign(method=method))
    return pd.DataFrame(score),pd.concat(changes),pd.concat(first)


def diagnostics(rows,changes):
    flags=rows.anchor_84 & ~rows.anchor_66
    cases=rows.loc[flags,KEYS+['spike_label','resolved_at','return7','peak_return','ret1','ret3','ret14','required_from_high',
        'log_weekday_volume','dip_28','dip_weekday','local_departure','recent_bounce','breadth_3','within_3',*SCORES,
        'recover_to_median','scaled_return50_28','scaled_return90_28','scaled_return90_weekday','local_return50']].copy()
    for name,v in [('prior_median_gap',-cases.dip_28),('recent_trade_change',cases.ret1),
                   ('price_target_vs_high',cases.required_from_high),('endpoint_vs_median',cases.local_departure)]:
        cases[name]=np.expm1(v)
    cases['volume_vs_weekday']=np.exp(cases.log_weekday_volume)
    cases=cases.merge(changes.pivot(index=KEYS,columns='method',values='sent').reset_index(),on=KEYS,validate='one_to_one')
    if len(cases)!=17 or cases.spike_label.sum()!=3:
        raise ValueError('The original 66-FP exclusions changed')
    return cases


@threadpool_limits.wrap(limits=2)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    if (a.out/'comparison.csv').exists():
        raise FileExistsError('Use a different directory for a completed run')
    a.out.mkdir(exist_ok=True,parents=True)
    old=json.loads((OLD/'protocol_before_test.json').read_text(encoding='utf-8'))
    ref80=old['prior_80']
    ref66=next(r for r in old['selected'] if r['family']=='probability')
    raw=dataset(a.data)
    q=pd.read_csv(base.SOURCE/'quantile_predictions.csv',parse_dates=[DATE],float_precision='round_trip')
    q=q[q.model.eq('tail_high')]
    before=base.rolling_reference(base.read_split('past',q[q.split.ne('test')]),ref80)
    if len(before)!=811 or not before.resolved_at.lt(TEST_START).all():
        raise ValueError('The original past cohort changed')
    past=pd.concat([valid.merge(predict(raw,valid[KEYS+['spike_label','resolved_at']],pd.Timestamp(fold)),
                                on=KEYS,validate='one_to_one') for fold,valid in before.groupby('fold')],ignore_index=True)
    past=annotate_66(past,ref66)
    # Known-at-origin price geometry for the data-only control.
    past=past.merge(raw[KEYS+['dip_28','ret1']],on=KEYS,validate='one_to_one')
    selected,records=choose(past,ref66)
    active=[r for r in selected if r['spec']]
    preferred=max(active,key=lambda r:(r['forward_fp'],r['solo_forward_safe_fp'],r['fit_fp']))['family'] if active else None
    audit.baseline.warning.c.writejson(a.out/'protocol_before_test.json',dict(label=dict(days=7,rise=.20),
        known_through=past.resolved_at.max(),prior80=ref80,prior66=ref66,primary=preferred,selected=selected,
        source_sha=audit.baseline.warning.c.sha(a.data)))

    test=base.read_split('test',q[q.split.eq('test')])
    test=test.assign(anchor_84=base.reference_eighty(test,ref80))
    fields,mode,_=ref66['spec']
    test['anchor_66']=base.scalar_sent(test,fields,mode,ref66['plan'])
    score=predict(raw,test[KEYS+['spike_label','resolved_at']],TEST_START)
    fields=['dip_28','dip_weekday','ret1','ret3','ret14','return7','peak_return','required_from_high','log_weekday_volume',
            'local_departure','recent_bounce','breadth_3','within_3']
    test=test.merge(score,on=KEYS,validate='one_to_one').merge(raw[KEYS+fields],on=KEYS,validate='one_to_one')
    summary,changes,first=compare(test,selected)
    controls=summary.iloc[:2][['fp','tp','detected','first_dates_kept']].to_numpy().tolist()
    if controls!=[[80,37,27,27],[66,34,24,24]]:
        raise ValueError('Existing 80/66 alert comparisons did not reproduce')
    cases=diagnostics(test,changes)
    ap=[]
    for split,rows in [('past',past),('test',test)]:
        for model in ('tail_high','fno_price',*SCORES):
            ap.append(dict(split=split,model=model,ap=average_precision_score(rows.spike_label,rows[model])))
    for name,table in dict(comparison=summary,case_diagnostics=cases,selected_alerts=changes,first_alert_dates=first,
        past_candidates=records,past_predictions=past,test_predictions=test,model_ap=pd.DataFrame(ap)).items():
        table.to_csv(a.out/f'{name}.csv',index=False,encoding='utf-8-sig')
    print('Primary:',preferred,flush=True)
    print(summary[['method','active','fp','tp','detected','first_dates_kept','rescued_tp','rescued_fp']].to_string(index=False),flush=True)


if __name__=='__main__':
    main()
