"""Test conditional warning models and score combinations only on the existing 80-FP alert set."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

import evaluate_exact7_tail_alert_filters as base


DATE,KEYS,SOURCE=base.DATE,base.KEYS,base.SOURCE
SCORE_GROUPS={
    'tail_and_classifiers':('tail_high','extra_trees','catboost','fno_price'),
    'two_price_anchors':('tail_high','tail_return','tail_median','tail_high_no_market'),
    'interval_and_regime':('tail_high','normalized_headroom','extreme_headroom','required_log'),
    'preceding_scores':('tail_high','extra_trees','fno_price','change_tail_high','change_extra_trees','change_fno_price'),
}
COMBINE_GROUPS={k:v for k,v in SCORE_GROUPS.items() if k in ('tail_and_classifiers','two_price_anchors')}
COMBINE_GROUPS['tail_and_margins']=('tail_high','upper_headroom','extreme_headroom','extra_trees')
COMBINE_GROUPS['persistent_risk']=('tail_high','fno_price','recent_tail_high','recent_fno_price')


def completed_scores(rows):
    data=rows.sort_values(KEYS).copy()
    crop=data.groupby('item',sort=False)
    immediate=crop[DATE].diff().dt.days.between(1,3)
    for name in ('tail_high','extra_trees','fno_price'):
        previous=crop[name].shift(1).where(immediate)
        data['change_'+name]=data[name]-previous
        data['recent_'+name]=previous
    return data


def percentiles(known,rows,fields):
    ranks=pd.DataFrame(np.nan,index=rows.index,columns=list(fields))
    for item, group in rows.groupby('item'):
        anchor=known[known.item.eq(item)]
        for column in fields:
            sample=np.sort(anchor[column].dropna())
            now=group[column].dropna()
            if len(sample)>=30:
                ranks.loc[now.index,column]=(.5/len(sample))*(np.searchsorted(sample,now,side='left')+np.searchsorted(sample,now,side='right'))
    return ranks


def learned(train,score,columns,kind):
    fit_train=train.loc[train.anchor_84 & train[list(columns)].notna().all(axis=1)]
    outcome=fit_train.spike_label.to_numpy()
    active=score[score[list(columns)].notna().all(axis=1)]
    out=pd.Series(np.nan,index=score.index)
    if len(active)==0 or outcome.sum()<4 or (outcome==0).sum()<8:
        return out
    x=active[list(columns)].to_numpy()
    features=fit_train[list(columns)].to_numpy()
    if kind=='logit':
        model=LogisticRegression(C=2.,max_iter=500).fit(features,outcome)
        out.loc[active.index]=model.predict_proba(x)[:,1]
    else:
        scale=.30
        distance=np.square(x[:,None,:]-features[None,:,:]).mean(axis=2)
        weights=np.exp(-distance/(2*scale**2))
        out.loc[active.index]=(weights@outcome+4*outcome.mean())/(weights.sum(axis=1)+4)
    return out


def values(known,issue):
    columns=tuple(sorted({v for names in (*SCORE_GROUPS.values(),*COMBINE_GROUPS.values()) for v in names}))
    # Reset indexes so joined, overlapping date slices still have distinct positions.
    a=known.reset_index(drop=True)
    b=issue.reset_index(drop=True)
    x=pd.concat([a,b],ignore_index=True)
    ranked=percentiles(a,x,columns)
    rank_train=ranked.iloc[:len(a)].assign(anchor_84=a.anchor_84,spike_label=a.spike_label)
    for name,fields in SCORE_GROUPS.items():
        for kind in ('logit','kernel'):
            x[f'{kind}_{name}']=learned(rank_train,ranked,fields,kind)
    for group,fields in COMBINE_GROUPS.items():
        frame=ranked[list(fields)].dropna()
        x[f'max_{group}']=frame.max(axis=1)
        x[f'upper_agreement_{group}']=frame.mean(axis=1)+.5*frame.std(axis=1,ddof=0)
    return x.iloc[:len(a)].reset_index(drop=True),x.iloc[len(a):].reset_index(drop=True)


def decide_choices(fit_data,folds):
    families={'conditional_logistic':[f'logit_{n}' for n in SCORE_GROUPS],
              'conditional_kernel':[f'kernel_{n}' for n in SCORE_GROUPS],
              'upper_consensus':[f'{prefix}_{n}' for n in COMBINE_GROUPS for prefix in ('max','upper_agreement')]}
    chosen=[]
    candidates=[]
    for family,signals in families.items():
        options=[]
        for signal,mode,q in product(signals,('pooled','crop','regime'),(.12,.25,.40,.55)):
            columns=[signal]
            def evaluate(a,b):
                return base.losses(b,base.scalar_sent(b,columns,mode,base.fit_scalar(a,columns,mode,q)))
            fit=evaluate(fit_data,fit_data)
            replay={name:evaluate(a,b) for name,a,b in folds}
            options.append(dict(family=family,spec=(columns,mode,q),plan=base.fit_scalar(fit_data,columns,mode,q),
                fit_fp=fit[0],fit_tp=fit[1],forward_fp=sum(k[0] for k in replay.values()),
                forward_tp=sum(k[1] for k in replay.values()),supporting_folds=sum(k[0]>0 and k[1]==0 for k in replay.values()),
                past_folds=replay))
        candidates.extend(options)
        eligible=[r for r in options if r['fit_tp']==r['forward_tp']==0 and r['forward_fp']>0]
        chosen.append(max(eligible,key=lambda r:(r['supporting_folds'],r['forward_fp'],r['fit_fp'])) if eligible else
                      dict(family=family,spec=None,plan=None))
    return chosen,pd.DataFrame(candidates)


@threadpool_limits.wrap(limits=2)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',required=True,type=Path)
    a=p.parse_args()
    if (a.out/'comparison.csv').exists():
        raise FileExistsError('Use a new results path')
    a.out.mkdir(exist_ok=True,parents=True)
    protocol=json.loads((SOURCE/'protocol_before_test.json').read_text(encoding='utf-8'))
    old=next(r for r in protocol['guard'] if (r['anchor'],r['family'])==('reference_84','both'))
    q=pd.read_csv(SOURCE/'quantile_predictions.csv',parse_dates=[DATE],float_precision='round_trip')
    q=q[q.model.eq('tail_high')]
    past0=base.rolling_reference(base.read_split('past',q[q.split.ne('test')]),old)
    past=completed_scores(past0)
    if len(past)!=811 or not past.resolved_at.lt(base.TEST_START).all():
        raise ValueError('A historical outcome was unavailable on July 1')
    folds=[]
    for fold,valid in list(past.groupby('fold'))[1:]:
        known=past[past.resolved_at.lt(pd.Timestamp(fold))]
        t,v=values(known,valid)
        folds.append((fold,t,v))
    fit,_=values(past,past.iloc[:0])
    choices,table=decide_choices(fit,folds)
    available=[r for r in choices if r['spec']]
    primary=max(available,key=lambda r:(r['supporting_folds'],r['forward_fp'],r['fit_fp']))['family'] if available else None
    audit=base.audit
    audit.baseline.warning.c.writejson(a.out/'protocol_before_test.json',dict(known_through=past.resolved_at.max(),prior_80=old,
        primary=primary,selected=choices,specification='All scores and thresholds determined using earlier resolved outcomes only'))
    test=base.read_split('test',q[q.split.eq('test')])
    test=completed_scores(test.assign(anchor_84=base.reference_eighty(test,old)))
    _,scored=values(past,test)
    metrics,first,removed=base.evaluate(fit,scored,choices)
    for name,x in dict(calibration=table,comparison=metrics,first_alert_dates=first,removed_alerts=removed).items():
        x.to_csv(a.out/f'{name}.csv',index=False,encoding='utf-8-sig')
    print('Primary based on earlier folds:',primary,flush=True)
    print(metrics[['method','active','fp','tp','same_true_dates','detected','first_dates_kept','early_kept']].to_string(index=False),flush=True)


if __name__=='__main__':
    main()
