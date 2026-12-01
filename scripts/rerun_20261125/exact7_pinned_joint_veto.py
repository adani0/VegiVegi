"""Protect joint-model rescues while screening other existing alerts."""
import argparse
from itertools import product
import json
from pathlib import Path

import pandas as pd

import exact7_joint_weekday_confirmation as base
from window_external_cohort import DATE, KEYS, TEST_START


RESCUE=('veto','separate',.5)
PAIR=(base.RAW,base.STL)
warning=base.warning


def rescue(frame,reserve):
    adjusted=base.send_rescue(frame,dict(adjusted=reserve['adjusted'],limits={}))
    combined=base.send_rescue(frame,reserve)
    pinned=frame.anchor_87 & ~adjusted & combined
    return frame.anchor_87 & combined,pinned


def available(data,gate):
    return base.can_filter(data,gate) & data.available_for_veto


def fit(data,spec,ewma):
    reserve=base.fit_rescue(data,RESCUE,ewma)
    active,pinned=rescue(data,reserve)
    options=data.assign(available_for_veto=active & ~pinned)
    family,kind,gate=spec
    eligible=available(options,gate)
    if family=='score':
        score,scope,margin=kind
        rule=warning.learn_rule(options.assign(anchor_70=eligible),(score,margin,scope,'all',None))
        return dict(reserve=reserve,gate=gate,rule=rule,box={})
    if eligible.sum()<20:
        return dict(reserve=reserve,gate=gate,rule=None,box={})
    box={col:float(data.loc[eligible,col].quantile(q)) for col,q in zip(PAIR,kind,strict=True)}
    would_remove=eligible & data[PAIR[0]].lt(box[PAIR[0]]) & data[PAIR[1]].lt(box[PAIR[1]])
    if (would_remove&data.spike_label.eq(1)).any():
        box={}
    return dict(reserve=reserve,gate=gate,rule=None,box=box)


def decide(frame,plan):
    active,pinned=rescue(frame,plan['reserve'])
    eligible=available(frame.assign(available_for_veto=active & ~pinned),plan['gate'])
    if plan['box']:
        blocked=eligible
        for col,cut in plan['box'].items():
            blocked=blocked & frame[col].lt(cut)
    else:
        kept=base.old.prev.apply_second(frame,eligible,plan['rule'])
        blocked=eligible & ~kept
    if (pinned&blocked).any():
        raise ValueError('The additional filter overrode a protected alert')
    return active & ~blocked


def review(past,ewma):
    options=[('score',spec,gate) for spec,gate in product(
        product(('both_low','both_high','joint_balance'),('pooled','crop'),(0.,.025,.075)),
        ('all','either_weak','both_weak','transition_weak'))]
    options.extend(('separate_scores',qs,gate) for qs,gate in product(
        product((.15,.25,.35,.45),repeat=2),('all','either_weak','both_weak')))
    history=list(base.temporal_splits(past))
    rows=[]
    for spec in options:
        rule=fit(past,spec,ewma)
        s=base.counts(past,past.anchor_87,decide(past,rule))
        validation=[base.counts(b,b.anchor_87,decide(b,fit(a,spec,ewma))) for a,b in history]
        rows.append(dict(spec=spec,rule=rule,fit_fp=s[0],fit_tp=s[1],
                         forward_fp=sum(x[0] for x in validation),forward_tp=sum(x[1] for x in validation)))
    hold=base.fit_rescue(past,RESCUE,ewma)
    control=dict(reserve=hold,gate='all',rule=None,box={})
    historical=base.counts(past,past.anchor_87,decide(past,control))
    replay=[base.counts(b,b.anchor_87,decide(b,dict(
        control,reserve=base.fit_rescue(a,RESCUE,ewma)))) for a,b in history]
    original=dict(spec=None,rule=control,fit_fp=historical[0],fit_tp=historical[1],
                  forward_fp=sum(x[0] for x in replay),forward_tp=sum(x[1] for x in replay))
    choices={}
    for family in ('score','separate_scores'):
        usable=[r for r in rows if r['fit_tp']==r['forward_tp']==0 and r['spec'][0]==family]
        choices[family+'_selected']=max([original,*usable],key=lambda r:(r['forward_fp'],r['fit_fp']))
    return {'rescue_only':original,**choices},rows


def load(base_path,suffix):
    a=base.old.prev.prior.read_predictions(base_path/f'{suffix}_predictions.csv')
    a[list(base.old.SCORES)]=a[list(base.old.SCORES)].astype('float32')
    if a.anchor_87.sum()==0:
        raise ValueError('Frozen reference is empty')
    return a


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('source','legacy','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    a=parser.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    ewma=json.loads((a.legacy/'protocol_before_test.json').read_text(encoding='utf-8'))['legacy_ewma']
    past=load(a.source,'past')
    if not past.resolved_at.lt(TEST_START).all():
        raise ValueError('A calibration response used an evaluation label')
    selected,comparison=review(past,ewma)
    warning.c.writejson(a.out/'protocol_before_test.json',dict(
        goal='Exact 7 calendar days, 20 percent actual price increase; no new alerts under fixed 87',
        fit_labels_through=past.resolved_at.max(),fixed_rescue=RESCUE,selected=selected,
        prior_predictions_sha=warning.c.sha(a.source/'past_predictions.csv')))
    pd.DataFrame(comparison).to_csv(a.out/'past_candidates.csv',index=False,encoding='utf-8-sig')
    print('Past-only candidates:',{k:(v['spec'],v['fit_fp'],v['forward_fp']) for k,v in selected.items()},flush=True)

    test=load(a.source,'test')
    reference=test.assign(anchor_70=test.anchor_87)
    original=test.anchor_87 & test.spike_label.eq(1)
    july13=test.item.eq('양파')&test[DATE].eq('2026-07-13')
    expected,_=warning.metric(reference,test.anchor_87)
    if [expected[x] for x in ('n','tp','fp','detected','early_kept')]!=[464,37,87,27,2]:
        raise ValueError('The 87-FP reference changed')
    result=[]
    dates=[]
    removed=[]
    for method,option in selected.items():
        sent=decide(test,option['rule'])
        if (sent & ~test.anchor_87).any():
            raise ValueError('The policy added alerts outside the fixed baseline')
        summary,first=warning.metric(reference,sent)
        firsts=first[first.old_first.notna()]
        test['sent_pinned_'+method]=sent
        result.append(dict(method=method,kept_july13=sent[july13].item(),
                           identical_true=original.eq(sent & test.spike_label.eq(1)).all(),
                           identical_first=len(firsts)==27 and firsts.old_first.eq(firsts.new_first).all(),
                           **summary))
        dates.append(first.assign(method=method))
        dropped=test.loc[test.anchor_87 & ~sent,KEYS+['spike_label','spike_window']]
        removed.append(dropped.assign(method=method))
    summary=pd.DataFrame(result)
    for name,frame in [('results',summary),('test_predictions',test),
                       ('first_alert_dates',pd.concat(dates,ignore_index=True)),
                       ('removed_dates',pd.concat(removed,ignore_index=True))]:
        frame.to_csv(a.out/f'{name}.csv',index=False,encoding='utf-8-sig')
    print(summary[['method','kept_july13','identical_true','identical_first','fp','tp']].to_string(index=False),flush=True)


if __name__=='__main__':
    main()


