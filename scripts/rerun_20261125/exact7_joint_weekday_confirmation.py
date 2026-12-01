"""Weekday-adjusted EWMA rescue and additional filtering of frozen 87-FP alerts."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd

import exact7_ewma_weekday_sensitivity as weekday
import window_exact7_ewma_protection as old
from window_external_cohort import DATE, KEYS, TEST_START, read_panel


RAW='laplace_28_m6'
STL='stl_7'
SCORES=('both_low','both_high','joint_balance','ewma')
warning=old.warning


def rows(path,factors):
    a=old.prev.prior.read_predictions(path)
    a[list(old.SCORES)]=a[list(old.SCORES)].astype('float32')
    b=a.merge(factors,on=KEYS,validate='one_to_one')
    if len(a)!=len(b) or b[['adjusted_jump','adjusted_level']].isna().any().any():
        raise ValueError('Some archived dates lost their weekday features')
    b['both_low']=b[[RAW,STL]].max(axis=1)
    b['both_high']=b[[RAW,STL]].min(axis=1)
    b['joint_balance']=np.sqrt(b[RAW]*b[STL])
    return b


def attach_baseline(past, spec, ewma):
    parts=[]
    for fold,b in past.groupby('fold'):
        earlier=past[past.resolved_at.lt(pd.Timestamp(fold))]
        fitted=old.calibrate(earlier,spec,ewma)
        parts.append(b.assign(anchor_87=old.apply(b,fitted)))
    return pd.concat(parts,ignore_index=True)


def base_adjusted(past, ewma):
    adjusted=past.assign(volume1=past.adjusted_jump,volume7_relative=past.adjusted_level)
    return old.calibrate(adjusted,dict(protect=('volume_above_typical','price1',.65),
                                       threshold='frozen_ewma',margin=0.),ewma)


def fit_rescue(past,spec,ewma):
    window,mode,quantile=spec
    raw=base_adjusted(past,ewma)
    anchors=past[past.anchor_90]
    if window=='veto':
        same=old.prev.apply_second(anchors,anchors.anchor_90,raw['cut'])
        calibration=anchors.loc[~same]
    else:
        calibration=anchors[anchors.ewma.le(anchors.ewma.quantile(1/3))]
    if len(calibration)<12:
        calibration=anchors[anchors.ewma.le(anchors.ewma.quantile(1/3))]
    fields=[RAW,STL] if mode=='separate' else [mode]
    limits={f:float(calibration[f].quantile(quantile)) for f in fields} if len(calibration)>=12 else {}
    return dict(adjusted=raw,limits=limits,window=window,mode=mode,quantile=quantile,
                n_calibration=len(calibration))


def send_rescue(data,rule):
    corrected=data.assign(volume1=data.adjusted_jump,volume7_relative=data.adjusted_level)
    proposed=old.apply(corrected,rule['adjusted'])
    limits=rule['limits']
    if not limits:
        return proposed
    safe=pd.concat([data[col].ge(cut) for col,cut in limits.items()],axis=1).all(axis=1)
    return proposed | (data.anchor_90 & safe)


def counts(rows,base,send):
    declined=rows[base & ~send]
    return int(declined.spike_label.eq(0).sum()),int(declined.spike_label.eq(1).sum())


def temporal_splits(past):
    for fold,b in list(past.groupby('fold'))[1:]:
        yield past[past.resolved_at.lt(pd.Timestamp(fold))],b


def learn_rescues(past,ewma):
    results=[]
    for spec in product(('veto','low_third'),('separate','both_high','joint_balance'),(.25,.5,.65,.8)):
        rule=fit_rescue(past,spec,ewma)
        # Evaluate replacing the 87-stage decision while suppressing any new alert dates.
        f,t=counts(past,past.anchor_87,send_rescue(past,rule))
        trials=[counts(test,test.anchor_87,send_rescue(test,fit_rescue(train,spec,ewma)))
                for train,test in temporal_splits(past)]
        # Prior false-alert value is measured against the preceding 90-FP stage.
        f90,t90=counts(past,past.anchor_90,send_rescue(past,rule))
        results.append(dict(spec=spec,rule=rule,fit_fp=f,fit_tp=t,fit_fp_vs90=f90,fit_tp_vs90=t90,
                            forward_fp=sum(r[0] for r in trials),forward_tp=sum(r[1] for r in trials)))
    short=[r for r in results if r['fit_tp']==0 and r['forward_tp']==0]
    pick=max(short,key=lambda r:(r['forward_fp'],r['fit_fp'],r['fit_fp_vs90'])) if short else None
    # Fixed median strategy is assessed as a predeclared robustness comparison.
    median=next(r for r in results if r['spec']==('veto','separate',.5))
    return dict(rescue_prior_selected=pick,rescue_conditional_median=median),results


def fit_veto(data,spec):
    score,group,margin,gate=spec
    eligible=data.anchor_87 & can_filter(data,gate)
    threshold=warning.learn_rule(data.assign(anchor_70=eligible),(score,margin,group,'all',None))
    return dict(threshold=threshold,gate=gate)


def can_filter(data,gate):
    if gate=='all':
        return pd.Series(True,index=data.index)
    if gate=='either_weak':
        return data.adjusted_jump.lt(0)|data.adjusted_level.lt(0)
    if gate=='both_weak':
        return data.adjusted_jump.lt(0)&data.adjusted_level.lt(0)
    return data.adjusted_jump.lt(0)


def send_veto(data,rule):
    if rule is None:
        return data.anchor_87.copy()
    applies=data.anchor_87 & can_filter(data,rule['gate'])
    muted=applies & ~old.prev.apply_second(data,applies,rule['threshold'])
    return data.anchor_87 & ~muted


def learn_vetoes(past):
    choices=[]
    for spec in product(SCORES,('pooled','crop'),(0.,.025,.075),
                        ('all','either_weak','both_weak','transition_weak')):
        rule=fit_veto(past,spec)
        f,t=counts(past,past.anchor_87,send_veto(past,rule))
        pieces=[counts(test,test.anchor_87,send_veto(test,fit_veto(train,spec)))
                for train,test in temporal_splits(past)]
        choices.append(dict(spec=spec,rule=rule,fit_fp=f,fit_tp=t,
            forward_fp=sum(r[0] for r in pieces),forward_tp=sum(r[1] for r in pieces)))
    baseline=dict(spec=None,rule=None,fit_fp=0,fit_tp=0,forward_fp=0,forward_tp=0)
    pool=[b for b in choices if b['fit_tp']==0]
    proof=[b for b in pool if b['forward_tp']==0 and b['forward_fp']>0]
    return dict(veto_prior_sequential=max([baseline,*proof],key=lambda r:(r['forward_fp'],r['fit_fp'])),
                veto_prior_fit=max([baseline,*pool],key=lambda r:(r['fit_fp'],-r['forward_tp'],r['forward_fp']))),choices


def evaluate(test, plans):
    ref=test.assign(anchor_70=test.anchor_87)
    original=test.anchor_87 & test.spike_label.eq(1)
    target=test.item.eq('양파')&test[DATE].eq('2026-07-13')
    if int(target.sum())!=1 or not original[target].all():
        raise ValueError('The archived July 13 warning changed')
    actions={'reference_87':test.anchor_87,
             'weekday_without_models':test.anchor_87 & send_rescue(test,dict(
                 adjusted=plans['adjusted'],limits={}))}
    restores={}
    for name,row in plans['rescue'].items():
        if row is None:
            continue
        restores[name]=send_rescue(test,row['rule'])
        actions[name]=test.anchor_87 & restores[name]
    for name,row in plans['veto'].items():
        veto=send_veto(test,row['rule'])
        actions[name]=veto
        for rescue in restores:
            actions[rescue+'+'+name]=actions[rescue] & veto
    results=[]
    timing=[]
    drops=[]
    for method,mask in actions.items():
        if (mask & ~test.anchor_87).any():
            raise ValueError('An additional screen added an alert date')
        test['sent_'+method]=mask
        metric,dates=warning.metric(ref,mask)
        same=original.eq(mask & test.spike_label.eq(1)).all()
        first=dates[dates.old_first.notna()]
        preserved=first.old_first.eq(first.new_first).all() and len(first)==27
        results.append(dict(method=method,kept_july13=bool(mask[target].item()),
                            identical_true=same,identical_first=preserved,**metric))
        timing.append(dates.assign(method=method))
        drops.append(test.loc[test.anchor_87 & ~mask,KEYS+['spike_label','spike_window']].assign(method=method))
    return pd.DataFrame(results),pd.concat(timing,ignore_index=True),pd.concat(drops,ignore_index=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('data','earlier','out'):
        p.add_argument('--'+arg,type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    earlier=json.loads((a.earlier/'protocol_before_test.json').read_text(encoding='utf-8'))
    ewma=earlier['legacy_ewma']
    fixed=earlier['selected']['volume_prior_selected']
    weekday_data=weekday.weekday_factors(read_panel(a.data))
    past=rows(a.earlier/'past_predictions.csv',weekday_data)
    if len(past)!=811 or not past.resolved_at.lt(TEST_START).all():
        raise ValueError('The prior-quarter dates changed')
    past=attach_baseline(past,fixed['spec'],ewma)
    rescues,r_trials=learn_rescues(past,ewma)
    vetoes,v_trials=learn_vetoes(past)
    plans=dict(rescue=rescues,veto=vetoes,adjusted=base_adjusted(past,ewma))
    warning.c.writejson(a.out/'protocol_before_test.json',dict(horizon=7,spike_increase=.20,
        fixed_87=fixed['rule'],plans=plans,earlier_labels_through=past.resolved_at.max(),
        data_sha=warning.c.sha(a.data),past_sha=warning.c.sha(a.earlier/'past_predictions.csv')))
    pd.DataFrame(r_trials).to_csv(a.out/'prior_rescue_candidates.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(v_trials).to_csv(a.out/'prior_veto_candidates.csv',index=False,encoding='utf-8-sig')
    print('Prior selections:',{k:(r['spec'],r['fit_fp'],r['forward_fp'],r['forward_tp'])
           for k,r in {**rescues,**vetoes}.items() if r is not None},flush=True)
    test=rows(a.earlier/'test_predictions.csv',weekday_data)
    active=old.apply(test,fixed['rule'])
    if not active.eq(test.sent_volume_prior_selected).all():
        raise ValueError('The frozen 87-FP reference changed')
    test['anchor_87']=active
    reference,_=warning.metric(test.assign(anchor_70=active),active)
    if [reference[k] for k in ('n','fp','tp','detected','early_kept')]!=[464,87,37,27,2]:
        raise ValueError('The archived reference counts changed')
    result,dates,drops=evaluate(test,plans)
    for name,frame in [('results',result),('test_predictions',test),('first_alert_dates',dates),
                       ('removed_dates',drops),('past_predictions',past)]:
        frame.to_csv(a.out/f'{name}.csv',index=False,encoding='utf-8-sig')
    print(result[['method','kept_july13','identical_true','identical_first','fp','tp']].to_string(index=False),
          flush=True)


if __name__=='__main__':
    main()

