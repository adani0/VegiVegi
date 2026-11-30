"""Test announced holiday timing as independent price-spike evidence."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

import window_weather_incremental_warning as base


c, DATE, KEYS, veto = base.c, base.DATE, base.KEYS, base.veto
MAJOR={'seollal':('2024-02-10','2025-01-29','2026-02-17'),
       'chuseok':('2024-09-17','2025-10-06','2026-09-25')}
FLOW=tuple(f'{event}_{position}' for event in MAJOR for position in ('before','after','in_window'))
REFERENCE=tuple(f'fake_{name}' for name in FLOW)
MODELS={name:(kind,cols) for kind in ('lr','hgb') for name,cols in [(f'price_{kind}',base.PRICE),
    (f'holiday_{kind}',base.PRICE+FLOW),(f'placebo_{kind}',base.PRICE+REFERENCE)]}


def signals(dates,offset):
    for key,values in MAJOR.items():
        target=pd.to_datetime(values).to_numpy(dtype='datetime64[D]')+np.timedelta64(offset,'D')
        spans=(target[None,:]-dates.to_numpy(dtype='datetime64[D]')[:,None]).astype(int)
        yield f'{key}_before',np.where((spans>=0)&(spans<=14),np.exp(-np.maximum(spans,0)/7),0).max(axis=1)
        yield f'{key}_after',np.where((spans<0)&(spans>=-7),np.exp(np.minimum(spans,0)/4),0).max(axis=1)
        yield f'{key}_in_window',((spans>=4)&(spans<=10)).any(axis=1).astype(float)


def frame(price):
    observed=base.trend.known_windows(price)
    return observed.assign(**dict(signals(observed[DATE],0)),**{'fake_'+k:v for k,v in signals(observed[DATE],14)})


def score(history,data,origins,cutoff):
    candidates=origins[KEYS].merge(data,on=KEYS,validate='one_to_one')
    train=history[history.end_of_window.lt(cutoff)&history.observed_future_return.notna()]
    if train.end_of_window.max()>=candidates[DATE].min() or len(candidates)!=len(origins):
        raise ValueError('The holiday comparison used the wrong time boundary')
    blocks=[]
    for item,rows in candidates.groupby('item'):
        prev=train[train.item.eq(item)]
        response=prev.observed_future_return.ge(np.log(1.20))
        record=rows[KEYS].copy()
        for model,(tag,cols) in MODELS.items():
            fit=base.learner(tag).fit(prev[list(cols)],response)
            record[model]=fit.predict_proba(rows[list(cols)])[:,1]
        blocks.append(record)
    return origins.merge(pd.concat(blocks,ignore_index=True),on=KEYS,validate='one_to_one')


def policies(scored):
    folds=sorted(scored.fold.unique())[1:]
    records=[]
    options=[None,*[(col,m,mode,scope,None) for col,m,mode,scope in product(
        ('holiday_lr','holiday_hgb'),(.0,.025,.075),('pooled','crop'),('all','additional'))]]
    for index,opt in enumerate(options):
        candidate=base.learn_rule(scored,opt)
        fp,tp=base.removals(scored,candidate)
        replay=[base.removals(scored[scored.fold.eq(f)],base.learn_rule(scored[scored.future_date.lt(f)],opt)) for f in folds]
        if tp:
            raise ValueError('An earlier true warning was removed in calibration')
        records.append(dict(index=index,rule=candidate,fit_fp=fp,replay_fp=sum(x[0] for x in replay),replay_tp=sum(x[1] for x in replay)))
    return dict(past_fit=max(records,key=lambda r:(r['fit_fp'],-r['replay_tp'],-r['index'])),
        forward=max([r for r in records if not r['replay_tp']],key=lambda r:(r['replay_fp'],r['fit_fp'],-r['index'])))


@threadpool_limits.wrap(limits=2)
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('data','archive','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    a=parser.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    raw=base.tail.read(a.data)
    prior=frame(raw[raw[DATE].lt(veto.START)])
    historical=base.base_70(base.tail.read(a.archive/'past_predictions.csv',('future_date',)),a.archive,'past')
    if not historical.future_date.lt(veto.START).all():
        raise ValueError('The calibration used a test outcome')
    past=pd.concat([score(prior,prior,grp,pd.Timestamp(f)) for f,grp in historical.groupby('fold')],ignore_index=True)
    rules=policies(past)
    cuts={m:base.budget.cutoff(past.loc[past.spike_label.eq(0),m].to_numpy(),.10)[0] for m in MODELS}
    c.writejson(a.out/'protocol_before_test.json',dict(holiday=MAJOR,placebo_shift=14,rule=rules,cuts=cuts,
                latest_calibration_outcome=past.future_date.max(),window=[5,9],rise=.20,code=c.sha(Path(__file__))))
    test=base.base_70(base.tail.read(a.archive/'test_predictions.csv'),a.archive,'test')
    predicted=score(prior,frame(raw[raw[DATE].le(test[DATE].max())]),test,veto.START)
    forecast=[]
    y=predicted.spike_label.eq(1)
    for m,cut in cuts.items():
        signal=predicted[m].ge(cut)
        forecast.append(dict(model=m,past_ap=average_precision_score(past.spike_label,past[m]),
             test_ap=average_precision_score(y,predicted[m]),tp=int((y&signal).sum()),fp=int((~y&signal).sum())))
    comparisons=pd.DataFrame(forecast)
    comparisons.to_csv(a.out/'test_forecasters.csv',index=False)
    old=base.metric(predicted,predicted.anchor_70)[0]
    if [old[k] for k in ('tp','fp','detected','early')]!=[72,70,36,6]:
        raise ValueError('The existing alert policy changed')
    alarms=[dict(method='reference',**old)]
    for name,r in rules.items():
        fires=base.decide(predicted,r['rule'])
        alarms.append(dict(method=name,earlier_fit_fp=r['fit_fp'],earlier_forward_tp=r['replay_tp'],**base.metric(predicted,fires)[0]))
        predicted[f'alert_{name}']=fires
    result=pd.DataFrame(alarms)
    result.to_csv(a.out/'test_alert_filter.csv',index=False)
    predicted.to_csv(a.out/'test_predictions.csv',index=False)
    print(comparisons.to_string(index=False),flush=True)
    print(result.to_string(index=False),flush=True)


if __name__=='__main__':
    main()
