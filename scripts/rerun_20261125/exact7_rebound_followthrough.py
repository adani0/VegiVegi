"""Test whether a weak weekly price recovery can be removed from the fixed 85 alerts."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd

import exact7_dapa_recovery_guard as base
from window_external_cohort import DATE, KEYS, PRICE, TEST_START, read_panel


warning=base.warning
CURRENT=('all',('day_gain',),(.5,'any_crop'))
FEATURES=('calendar_week_gain','recovered_share','near_week_high','gap_recovered_today',
          'over_week_high_needed','two_day_turn')


def recovery(panel):
    history=[]
    for _,g in panel.groupby('item'):
        date=pd.DatetimeIndex(g[DATE])
        p=g[PRICE]
        high=p.shift(1).rolling(7).max()
        low=p.shift(1).rolling(7).min()
        p_earlier=pd.Series(p.to_numpy(),index=date).reindex(date-pd.Timedelta(days=7)).to_numpy()
        interval=(high-low).replace(0,np.nan)
        weekly=p/p_earlier-1
        history.append(g[KEYS].assign(
            weekly_high=high,weekly_low=low,calendar_week_gain=weekly,
            recovered_share=(p-low)/interval,gap_recovered_today=(p-p.shift(1))/(high-p.shift(1)).replace(0,np.nan),
            over_week_high_needed=1.2*p/high-1,two_day_turn=(p/p.shift(1)-1)-(p.shift(1)/p.shift(2)-1)))
    return pd.concat(history,ignore_index=True)


def attach(data,new):
    expanded=data.merge(new,on=KEYS,validate='one_to_one')
    if len(expanded)!=len(data):
        raise ValueError('A historical alert date unexpectedly moved')
    return expanded


def historical_85(rows,old_spec,ewma):
    rebuilt=[]
    for fold,valid in rows.groupby('fold'):
        cutoff=pd.Timestamp(fold)
        earlier=rows[rows.resolved_at.lt(cutoff)]
        fitted=base.fit(earlier,CURRENT,old_spec,ewma)
        rebuilt.append(valid.assign(anchor_85=base.apply(valid,fitted),
                                   before_rebound=base.prior.decide(valid,fitted['base'])))
    result=pd.concat(rebuilt,ignore_index=True)
    if (result.before_rebound&~result.anchor_85).any():
        raise ValueError('The 85-FP stage did not preserve upstream alerts')
    return result


def fit(rows,spec):
    features,rank,scope=spec
    reference=rows.anchor_87 & rows.day_gain.gt(0)
    if scope=='dapa':
        reference &= rows.item.eq('대파')
    source=rows.loc[reference,list(features)].replace([np.inf,-np.inf],np.nan).dropna()
    return dict(cuts={c:float(source[c].quantile(rank)) for c in features} if len(source)>=12 else {},
                n=len(source))


def apply(data,rule):
    if not rule['cuts']:
        return data.anchor_85.copy()
    columns=list(rule['cuts'])
    complete=np.isfinite(data[columns]).all(axis=1)
    good=pd.concat([data[c].ge(t) for c,t in rule['cuts'].items()],axis=1).all(axis=1)
    return data.anchor_85 & (data.before_rebound|good|~complete)


def compare(rows,sent):
    blocked=rows.loc[rows.anchor_85&~sent,'spike_label']
    return int(blocked.eq(0).sum()),int(blocked.eq(1).sum())


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('data','history','previous','pinned','legacy','out'):
        parser.add_argument('--'+key,type=Path,required=True)
    a=parser.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    panel=read_panel(a.data)
    features=base.signals(panel)
    add=recovery(panel)
    fixed=json.loads((a.previous/'protocol_before_test.json').read_text(encoding='utf-8'))['rules']['positive_history_day_median']
    base_spec=json.loads((a.pinned/'protocol_before_test.json').read_text(encoding='utf-8'))['selected']['score_selected']['spec']
    ewma=json.loads((a.legacy/'protocol_before_test.json').read_text(encoding='utf-8'))['legacy_ewma']
    daily=attach(base.load(a.history,'past',features),add)
    if len(daily)!=811 or not daily.resolved_at.lt(TEST_START).all():
        raise ValueError('Past dates changed')
    past=historical_85(daily,base_spec,ewma)
    history=list(base.prior.base.temporal_splits(past))
    combos=[(f,) for f in FEATURES]
    combos.extend([('calendar_week_gain','near_week_high'),('calendar_week_gain','recovered_share')])
    configs=[(col,q,scope) for col,q,scope in product(combos,(.5,.65,.75),('pooled','dapa'))]
    plans={f"{'+'.join(cols)}_q{int(q*100)}_{scope}":(cols,q,scope) for cols,q,scope in configs}
    records=[]
    for name,spec in plans.items():
        rule=fit(past,spec)
        earlier=compare(past,apply(past,rule))
        replay=[compare(test,apply(test,fit(train,spec))) for train,test in history]
        records.append(dict(method=name,rule=rule,fit_fp=earlier[0],fit_tp=earlier[1],
                            forward_fp=sum(k[0] for k in replay),forward_tp=sum(k[1] for k in replay)))
    primary=['calendar_week_gain_q50_pooled','recovered_share_q50_pooled','near_week_high_q75_pooled']
    safe=[r for r in records if r['fit_tp']==r['forward_tp']==0 and r['forward_fp']>0]
    selected=max(safe,key=lambda r:(r['forward_fp'],r['fit_fp']))['method'] if safe else None
    frozen={r['method']:r['rule'] for r in records}
    warning.c.writejson(a.out/'protocol_before_test.json',dict(
        target='exactly seven calendar days plus twenty percent',baseline=fixed,primary=primary,
        preferred_sequential=selected,thresholds=frozen,past_labels_through=past.resolved_at.max(),
        past_scores_sha=warning.c.sha(a.history/'past_predictions.csv'),data_sha=warning.c.sha(a.data)))
    pd.DataFrame(records).to_csv(a.out/'past_results.csv',index=False,encoding='utf-8-sig')

    test=attach(base.load(a.pinned,'test',features),add)
    expected=base.apply(test,fixed)
    archived=pd.read_csv(a.previous/'test_predictions.csv',parse_dates=[DATE])
    archived_flags=test[KEYS].merge(archived[KEYS+['sent_dapa_positive_history_day_median']],
                                   on=KEYS,validate='one_to_one').sent_dapa_positive_history_day_median
    if not expected.eq(archived_flags).all():
        raise ValueError('The archived 85-FP dates changed')
    test['anchor_85']=expected
    test['before_rebound']=base.prior.decide(test,fixed['base'])
    ref=test.assign(anchor_70=expected)
    origin,_=warning.metric(ref,expected)
    if [origin[k] for k in ('n','fp','tp','detected','early_kept')]!=[464,85,37,27,2]:
        raise ValueError('The original counts changed')
    actual=test.spike_label.eq(1)
    positive=expected&actual
    july=test.item.eq('양파')&test[DATE].eq('2026-07-13')
    nov=test.item.eq('대파')&test[DATE].eq('2026-11-16')
    result=[]
    traces=[]
    firsts=[]
    for name,rule in [('reference_85',dict(cuts={},n=0)),*frozen.items()]:
        sent=apply(test,rule)
        if (sent&~expected).any():
            raise ValueError('An extra alert slipped into the evaluation')
        stat,dates=warning.metric(ref,sent)
        hit_dates=dates[dates.old_first.notna()]
        result.append(dict(method=name,n_calibration=rule['n'],kept_nov16=sent[nov].item(),kept_july13=sent[july].item(),
            same_hits=positive.eq(sent&actual).all(),same_first=len(hit_dates)==27 and hit_dates.new_first.eq(hit_dates.old_first).all(),
            **stat))
        dropped=test.loc[expected&~sent,KEYS+['spike_label','spike_window']]
        traces.append(dropped.assign(method=name))
        firsts.append(dates.assign(method=name))
    diagnoses=test.loc[expected&~test.before_rebound,KEYS+['origin_price','weekly_low','weekly_high',
        'day_gain','spike_label','endpoint_price',*FEATURES]]
    ranked=pd.DataFrame(result)
    for name,frame in [('results',ranked),('case_diagnostic',diagnoses),('removed_alerts',pd.concat(traces,ignore_index=True)),
                       ('first_alert_dates',pd.concat(firsts,ignore_index=True))]:
        frame.to_csv(a.out/f'{name}.csv',index=False,encoding='utf-8-sig')
    print('Selected with prior sequential gains:',selected,flush=True)
    print(diagnoses.to_string(index=False),flush=True)
    print(ranked[['method','n_calibration','kept_nov16','same_hits','same_first','fp','tp']].to_string(index=False),
          flush=True)


if __name__=='__main__':
    main()

