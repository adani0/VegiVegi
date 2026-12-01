"""Protect strong price recoveries from the existing 84-FP dapa screen."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import exact7_pinned_joint_veto as prior
from window_external_cohort import DATE, KEYS, PRICE, TEST_START, read_panel


warning=prior.warning
OPTIONS={
    'positive_day': ('positive', ('day_gain',), None),
    'day_rebound_median': ('all', ('day_gain',), .5),
    'scaled_rebound_median': ('all', ('day_gain_scaled',), .5),
    'near_week_high_median': ('all', ('near_week_high',), .5),
    'rebound_and_high_median': ('all', ('day_gain','near_week_high'), .5),
    'rebound_or_high_median': ('any', ('day_gain','near_week_high'), .5),
    'rebound_and_high_lower_quartile': ('all', ('day_gain','near_week_high'), .25),
    'rebound_and_high_upper_quartile': ('all', ('day_gain','near_week_high'), .75),
    'short_reversal_and_high': ('all', ('signed_turn','near_week_high'), .5),
    'steady_week_and_rebound': ('all', ('week_return','day_gain'), .5),
    'positive_history_day_median': ('all', ('day_gain',), (.5,'any_crop')),
    'positive_history_day_upper_quartile': ('all', ('day_gain',), (.75,'any_crop')),
    'positive_history_day_upper_tenth': ('all', ('day_gain',), (.9,'any_crop')),
    'positive_history_dapa_upper_quartile': ('all', ('day_gain',), (.75,'대파')),
    'positive_history_dapa_rebound_and_high': ('all', ('day_gain','near_week_high'), (.5,'대파')),
    'positive_history_scaled_and_high': ('all', ('day_gain_scaled','near_week_high'), (.5,'any_crop')),
}


def signals(panel):
    blocks=[]
    for _,g in panel.groupby('item'):
        price=g[PRICE]
        p=np.log(price)
        ret=p.diff()
        scale=ret.shift(1).rolling(28,min_periods=14).apply(
            lambda x:np.median(np.abs(x-np.median(x))),raw=True).mul(1.4826).clip(lower=.01)
        blocks.append(g[KEYS].assign(day_gain=price.pct_change(),day_gain_scaled=ret/scale,
            near_week_high=price/price.shift(1).rolling(7).max()-1,
            signed_turn=ret-ret.shift(1),week_return=price.pct_change(7)))
    return pd.concat(blocks,ignore_index=True)


def load(folder, suffix, features):
    data=prior.load(folder,suffix)
    joined=data.merge(features,on=KEYS,validate='one_to_one')
    if len(data)!=len(joined) or joined[['day_gain','near_week_high']].isna().any().any():
        raise ValueError('Price history is not aligned to the archived alert')
    return joined


def fit(data, spec, base_spec, ewma):
    base=prior.fit(data,base_spec,ewma)
    denied=data.anchor_87 & ~prior.decide(data,base)
    sample=data[denied]
    mode,cols,q=spec
    if isinstance(q,tuple):
        q,scope=q
        reference=data.anchor_87 & data.day_gain.gt(0)
        if scope!='any_crop':
            reference &= data.item.eq(scope)
        sample=data[reference]
    if q is None:
        limits={c:0. for c in cols}
    else:
        limits={c:float(sample[c].quantile(q)) for c in cols} if len(sample)>=12 else {}
    return dict(base=base,mode=mode,limits=limits,n_history=len(sample))


def apply(data, model):
    current=prior.decide(data,model['base'])
    limit=model['limits']
    if not limit:
        return current
    support=pd.concat([data[c].gt(minimum) for c,minimum in limit.items()],axis=1)
    rescued=support.any(axis=1) if model['mode']=='any' else support.all(axis=1)
    return current | (data.anchor_87 & rescued)


def score(rows, sent):
    return prior.base.counts(rows,rows.anchor_87,sent)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('data','previous','history','legacy','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    a=parser.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    baseline=json.loads((a.previous/'protocol_before_test.json').read_text(encoding='utf-8'))['selected']['score_selected']
    ewma=json.loads((a.legacy/'protocol_before_test.json').read_text(encoding='utf-8'))['legacy_ewma']
    features=signals(read_panel(a.data))
    past=load(a.history,'past',features)
    if len(past)!=811 or not past.resolved_at.lt(TEST_START).all():
        raise ValueError('Past outcomes include an invalid date')
    hist=list(prior.base.temporal_splits(past))
    frozen={}
    calibration=[]
    for name,spec in OPTIONS.items():
        model=fit(past,spec,baseline['spec'],ewma)
        discarded=score(past,apply(past,model))
        replay=[score(valid,apply(valid,fit(known,spec,baseline['spec'],ewma))) for known,valid in hist]
        frozen[name]=model
        calibration.append(dict(method=name,n_calibration=model['n_history'],
            fit_fp=discarded[0],fit_tp=discarded[1],forward_fp=sum(v[0] for v in replay),
            forward_tp=sum(v[1] for v in replay)))
    warning.c.writejson(a.out/'protocol_before_test.json',dict(
        label=dict(days=7,rise=.20),baseline=baseline['rule'],rules=frozen,
        candidates=list(OPTIONS),history_latest_resolved=past.resolved_at.max(),
        data_sha=warning.c.sha(a.data),hypothesis='The previously analyzed November 16 case motivated rebound and high proximity. All numerical thresholds are earlier-quarter quantiles.'))
    pd.DataFrame(calibration).to_csv(a.out/'past_results.csv',index=False,encoding='utf-8-sig')
    test=load(a.previous,'test',features)
    old=prior.decide(test,baseline['rule'])
    if not old.eq(test.sent_pinned_score_selected).all():
        raise ValueError('The original 84-FP screen did not reproduce')
    actual=test.spike_label.eq(1)
    original=test.anchor_87 & actual
    ref=test.assign(anchor_70=test.anchor_87)
    july=test.item.eq('양파')&test[DATE].eq('2026-07-13')
    november=test.item.eq('대파')&test[DATE].eq('2026-11-16')
    summary=[]
    timing=[]
    removed=[]
    for name,sent in [('reference_87',test.anchor_87),('old_veto_84',old),
                      *((name,apply(test,rule)) for name,rule in frozen.items())]:
        test['sent_dapa_'+name]=sent
        if (sent & ~test.anchor_87).any():
            raise ValueError('The policy created a new alert')
        stats,first=warning.metric(ref,sent)
        started=first[first.old_first.notna()]
        summary.append(dict(method=name,kept_july13=sent[july].item(),kept_nov16=sent[november].item(),
            same_hits=original.eq(sent&actual).all(),same_first=len(started)==27 and started.old_first.eq(started.new_first).all(),
            **stats))
        timing.append(first.assign(method=name))
        removed.append(test.loc[test.anchor_87&~sent,KEYS+['spike_label','spike_window']].assign(method=name))
    diagnostic=test.loc[test.anchor_87&~old,KEYS+['spike_label','origin_price','endpoint_price','day_gain',
        'day_gain_scaled','near_week_high','signed_turn','week_return','adjusted_level','adjusted_jump']].copy()
    diagnostic['observed_return']=diagnostic.endpoint_price/diagnostic.origin_price-1
    result=pd.DataFrame(summary)
    for name,table in [('results',result),('test_predictions',test),('case_diagnostic',diagnostic),
                       ('first_alert_dates',pd.concat(timing,ignore_index=True)),
                       ('removed_alert_dates',pd.concat(removed,ignore_index=True))]:
        table.to_csv(a.out/f'{name}.csv',index=False,encoding='utf-8-sig')
    print(pd.DataFrame(calibration).to_string(index=False),flush=True)
    print(result[['method','kept_nov16','kept_july13','same_hits','same_first','fp','tp']].to_string(index=False),flush=True)


if __name__=='__main__':
    main()


