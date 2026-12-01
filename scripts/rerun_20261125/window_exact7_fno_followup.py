"""Evaluate added price-volume FNO filters for a frozen exact-seven-day alert rule."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import window_external_fno as fno
import window_weather_incremental_warning as warning
from window_external_cohort import DATE, KEYS, TEST_START, add_endpoint, read_panel


ARM = fno.previous.Arm
VARIANTS = {
    'laplace_14_m3': (14, ARM(modes=3), False),
    'laplace_14_m6': (14, ARM(modes=6), False),
    'laplace_28_m6': (28, ARM(modes=6), False),
    'laplace_28_m3_local': (28, ARM(modes=3, local=True), False),
    'binary_14_m3': (14, ARM(modes=3), True),
    'binary_28_m3': (28, ARM(modes=3), True),
}
SCORES = ['fno_price', *VARIANTS, 'laplace_mean', 'binary_mean', 'both_families']


def read_predictions(path):
    return pd.read_csv(path, parse_dates=[DATE,'resolved_at'], float_precision='round_trip')


def window_features(panel):
    labels, values = fno.previous.ref.sample(panel)
    labels = add_endpoint(labels,panel,7)
    labels['target_return'] = np.log(labels.endpoint_price/labels.origin_price)
    labels['resolved_at'] = labels[DATE] + pd.Timedelta(days=7)
    return labels, values.astype('float32')


def predict(rows, cutoff, labels, price):
    usable = labels.endpoint_price.notna() & labels.resolved_at.lt(cutoff)
    known = labels.loc[usable]
    current = rows[KEYS+['spike_label']].merge(labels,on=KEYS,validate='one_to_one')
    if len(rows)!=len(current) or not current.endpoint_spike.eq(current.spike_label).all():
        raise ValueError('The exact-7-day cohort or recorded target changed')
    if known.resolved_at.max()>=current[DATE].min():
        raise ValueError('A 7-day outcome was not known before training')
    names = current.feature_index.to_numpy()
    historical = known.feature_index.to_numpy()
    added = rows.copy()
    print(cutoff.date(),len(known),'resolved training rows,',len(current),'forecast rows',flush=True)
    for name,(width,arm,binary) in VARIANTS.items():
        y = known.endpoint_spike if binary else known.target_return
        added[name] = fno.fit(price[:,-width:],historical,names,y.to_numpy(),arm=arm,binary=binary)
        print(cutoff.date(),name,'scored',flush=True)
    added['laplace_mean'] = added[[col for col in VARIANTS if col.startswith('laplace')]].mean(axis=1)
    added['binary_mean'] = added[['binary_14_m3','binary_28_m3']].mean(axis=1)
    added['both_families'] = added[['laplace_mean','binary_mean','fno_price']].max(axis=1)
    return added


def original_fixed(previous):
    stored = json.loads((previous/'thresholds_from_past.json').read_text(encoding='utf-8'))
    rule = stored['gate']['selected'][-1]['rule']
    if rule['score']!='fno_price' or rule['mode']!='pooled' or rule['margin']!=.025 or stored['horizon']!=7:
        raise ValueError('The frozen 95-FP baseline selection changed')
    return rule


def learn_base(known, rule):
    option=(rule['score'],rule['margin'],rule['mode'],rule['scope'],None)
    return warning.learn_rule(known,option)


def historical_base(rows, rule):
    reference=[]
    for fold, current in rows.groupby('fold'):
        cutoff = pd.Timestamp(fold)
        known = rows[rows.resolved_at.lt(cutoff)]
        reference.append(current.assign(anchor_95=warning.decide(current,learn_base(known,rule))))
    return pd.concat(reference,ignore_index=True)


def record_loss(rows, rule):
    return warning.removals(rows.assign(anchor_70=rows.anchor_95),rule)


def selection(past):
    trials=[]
    folds=[pd.Timestamp(fold) for fold in sorted(past.fold.unique())[1:]]
    spans=[(past[past.resolved_at.lt(cut)],past[past.fold.eq(str(cut.date()))]) for cut in folds]
    pool=past.assign(anchor_70=past.anchor_95)
    for score, mode, margin in product(SCORES,('pooled','crop'),(.0,.025,.075)):
        spec=(score,margin,mode,'all',None)
        rule=warning.learn_rule(pool,spec)
        fp,tp=record_loss(past,rule)
        if tp:
            raise ValueError('Fitted second-stage filter removed a known success')
        fold_counts=[]
        for known,current in spans:
            earlier=warning.learn_rule(known.assign(anchor_70=known.anchor_95),spec)
            fold_counts.append(record_loss(current,earlier))
        trials.append(dict(score=score,mode=mode,margin=margin,rule=rule,fit_fp=fp,
                           forward_fp=sum(x[0] for x in fold_counts),forward_tp=sum(x[1] for x in fold_counts),
                           folds=fold_counts))
    baseline = dict(score='reference',rule=None,fit_fp=0,forward_fp=0,forward_tp=0)
    strict=max([baseline,*(r for r in trials if r['forward_tp']==0 and r['forward_fp']>0)],
               key=lambda r:(r['forward_fp'],r['fit_fp']))
    exploratory=max([baseline,*trials],key=lambda r:(r['fit_fp'],-r['forward_tp'],r['forward_fp']))
    families = {
        'price_fno_short': lambda s: '14' in s,
        'price_fno_long': lambda s: '28' in s or s=='fno_price',
        'price_fno_ensemble': lambda s: s in ('laplace_mean','binary_mean','both_families'),
    }
    selected=dict(sequential=strict,historical_fit=exploratory)
    for family, belongs in families.items():
        candidates=[r for r in trials if belongs(r['score']) and r['forward_tp']==0 and r['forward_fp']>0]
        selected[family]=max([baseline,*candidates],key=lambda r:(r['forward_fp'],r['fit_fp']))
    return selected,trials


def apply_and_measure(test, frozen):
    summary = []
    dates = []
    removed = []
    ref = test.assign(anchor_70=test.anchor_95)
    for name,choice in [('reference_95',dict(rule=None)),*frozen.items()]:
        action=warning.decide(ref,choice['rule'])
        measures,first=warning.metric(ref,action)
        summary.append(dict(method=name,score=choice.get('score','reference'),**measures))
        dates.append(first.assign(method=name))
        dropped=test.loc[test.anchor_95 & ~action,KEYS+['spike_label','spike_window','run_id']]
        removed.append(dropped.assign(method=name))
        test['alert_'+name]=action
    return pd.DataFrame(summary),pd.concat(dates,ignore_index=True),pd.concat(removed,ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('data','previous','out'):
        parser.add_argument('--'+arg,type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(2)
    base_rule=original_fixed(args.previous)
    raw=read_panel(args.data)
    past0=read_predictions(args.previous/'past_predictions.csv')
    past0=historical_base(past0,base_rule)
    if len(past0)!=811 or not past0.resolved_at.lt(TEST_START).all():
        raise ValueError('Historical calibration origins changed')
    if learn_base(past0,base_rule)!=base_rule:
        raise ValueError('The 95-FP baseline cutoff did not reproduce from past data')
    labels,values=window_features(raw)
    past=pd.concat([predict(g,pd.Timestamp(fold),labels,values) for fold,g in past0.groupby('fold')],ignore_index=True)
    chosen,trials=selection(past)
    past.to_csv(args.out/'past_predictions.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(trials).to_csv(args.out/'past_candidate_rules.csv',index=False,encoding='utf-8-sig')
    warning.c.writejson(args.out/'protocol_before_test.json',dict(
        endpoint_days=7,threshold_return=.20,input_source_sha=warning.c.sha(args.data),
        earlier_scores_sha=warning.c.sha(args.previous/'past_predictions.csv'),fixed_baseline=base_rule,
        selected=chosen,max_resolved_calibration=past.resolved_at.max(),
        arms={name:dict(length=length,modes=arm.modes,local=arm.local,binary=binary)
              for name,(length,arm,binary) in VARIANTS.items()}))
    print('Past-only policies frozen:',{k:(v['score'],v['fit_fp'],v['forward_fp'],v['forward_tp']) for k,v in chosen.items()},flush=True)

    original=read_predictions(args.previous/'test_predictions.csv')
    base=warning.decide(original,base_rule)
    if not base.eq(original.alert_forward_protected).all():
        raise ValueError('The archived 95-warning mask did not reproduce')
    old,_=warning.metric(original.assign(anchor_70=base),base)
    if [old[key] for key in ('n','fp','tp','detected','early_kept')]!=[464,95,37,27,2]:
        raise ValueError('The archived test benchmark changed')
    test=predict(original.assign(anchor_95=base),TEST_START,labels,values)
    summary,dates,removed=apply_and_measure(test,chosen)
    for name,rows in [('test_results',summary),('test_first_alerts',dates),('test_removed_alerts',removed),
                      ('test_predictions',test)]:
        rows.to_csv(args.out/f'{name}.csv',index=False,encoding='utf-8-sig')
    print(summary.to_string(index=False),flush=True)


if __name__=='__main__':
    main()
