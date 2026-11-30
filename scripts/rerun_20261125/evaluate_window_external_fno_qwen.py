"""Evaluate matched FNO/Qwen reruns without choosing thresholds on the test period."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

import window_weather_incremental_warning as warning
from window_external_cohort import DATE, KEYS, TEST_START


PAIRS = [
    ('full', 'FNO 월보·날씨', 'fno_price', 'fno_reports_weather'),
    ('full', 'Qwen 월보·날씨', 'qwen_price', 'qwen_reports_weather'),
    ('ifs_overlap', 'FNO IFS', 'fno_overlap_control', 'fno_overlap_ifs'),
    ('ifs_overlap', 'Qwen IFS', 'qwen_reports_weather', 'qwen_reports_weather_ifs'),
]


def qwen_predictions(folder):
    origins = pd.read_csv(folder/'origins.csv',parse_dates=[DATE],index_col='id')
    job_manifest = json.loads((folder/'qwen_run.json').read_text(encoding='utf-8'))
    scores = pd.read_json(folder/'qwen_predictions.jsonl',lines=True)
    if len(scores)!=job_manifest['jobs'] or scores.duplicated(['id','model']).any():
        raise ValueError('Qwen inference is incomplete or duplicated')
    mass = scores.merge(origins[['split','item']],left_on='id',right_index=True)
    mass.groupby(['split','model']).mass.agg(n='size',median='median',minimum='min').to_csv(folder/'token_mass.csv')
    return origins.join(scores.pivot(index='id',columns='model',values='score'),how='left',validate='one_to_one')


def merge_scores(out, archive):
    fno = pd.read_csv(out/'fno/fno_predictions.csv',parse_dates=[DATE,'resolved_at'],float_precision='round_trip')
    qwen = qwen_predictions(out/'qwen')
    models = sorted(c for c in qwen if c.startswith('qwen_'))
    book = fno.merge(qwen[KEYS+models],on=KEYS,validate='one_to_one')
    if len(book)!=len(fno) or len(book)!=len(qwen):
        raise ValueError('FNO and Qwen origins differ')
    for split in ('past','test'):
        frozen = warning.base_70(warning.tail.read(archive/f'{split}_predictions.csv', ('future_date',)),archive,split)
        scores = book[book.split.eq(split)].drop(columns=['fold','split'])
        keys = KEYS + ['spike_label']
        result = frozen.merge(scores,on=keys,validate='one_to_one')
        if len(result)!=len(frozen):
            raise ValueError(f'Score keys or labels differ from the previous {split} replay')
        yield result


def model_cuts(past, names):
    return {name:{item:float(warning.budget.cutoff(crop[name].dropna().to_numpy(),.10)[0])
                  for item,crop in past[past.spike_label.eq(0)].groupby('item')}
            for name in names}


def scores_at(past, test, names, cohort):
    cuts = model_cuts(past,names)
    rows=[]
    for name in names:
        for key,g in [('ALL',test),*test.groupby('item')]:
            y=g.spike_label.eq(1)
            calibration=past if key=='ALL' else past[past.item.eq(key)]
            score=g[name]
            if score.isna().any():
                raise ValueError('Missing score in the matched evaluation cohort')
            alert=score.ge(g.item.map(cuts[name]))
            records = dict(cohort=cohort,model=name,item=key,n=len(g),positives=int(y.sum()),
                           ap=average_precision_score(y,score),tp=int((y&alert).sum()),fp=int((~y&alert).sum()),
                           past_ap=average_precision_score(calibration.spike_label,calibration[name]))
            records['recall'] = records['tp']/records['positives']
            records['precision'] = records['tp']/max(records['tp']+records['fp'],1)
            rows.append(records)
    return rows,cuts


def paired_ranges(test, first, second, rng):
    origin = test[DATE]
    days = ((origin-origin.min()).dt.days//14).to_numpy()
    blocks = [np.flatnonzero(days==i) for i in np.unique(days)]
    y,a,b = (test[k].to_numpy() for k in ('spike_label',first,second))
    ref = average_precision_score(y,b)-average_precision_score(y,a)
    draws=[]
    for _ in range(499):
        index=np.concatenate([blocks[i] for i in rng.integers(len(blocks),size=len(blocks))])
        if np.unique(y[index]).size>1:
            draws.append(average_precision_score(y[index],b[index])-average_precision_score(y[index],a[index]))
    low,high=np.quantile(draws,[.025,.975])
    return ref,low,high


def policies(past, names):
    options=[]
    protected=sorted(past.fold.unique())[1:]
    for name in names:
        for grouping in ('crop','pooled'):
            opt=(name,.025,grouping,'all',None)
            rule=warning.learn_rule(past,opt)
            fp,tp=warning.removals(past,rule)
            if tp:
                raise ValueError('Calibration removed a true warning')
            outcomes=[warning.removals(past[past.fold.eq(fold)],
                      warning.learn_rule(past[past.resolved_at.lt(pd.Timestamp(fold))],opt)) for fold in protected]
            options.append(dict(model=name,grouping=grouping,rule=rule,fp=fp,
                                forward_fp=sum(p[0] for p in outcomes),forward_tp=sum(p[1] for p in outcomes)))
    null=dict(model='reference',grouping='',rule=None,fp=0,forward_fp=0,forward_tp=0)
    strict=max([null,*(r for r in options if r['forward_tp']==0 and r['forward_fp']>0)],
               key=lambda r:(r['forward_fp'],r['fp']))
    full=[*[max((r for r in options if r['model']==name),key=lambda r:(r['fp'],-r['forward_tp']))
            for name in names],strict]
    return full,options


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('out','archive'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    past,test=merge_scores(args.out,args.archive)
    if not past.resolved_at.lt(TEST_START).all():
        raise ValueError('A calibration observation depends on the test period')
    initial,_ = warning.metric(test,test.anchor_70)
    if [initial[k] for k in ('n','detected','early_kept','tp','fp')] != [476,36,6,72,70]:
        raise ValueError('The frozen reference did not reproduce')
    predictions=['fno_price','fno_reports_weather','fno_overlap_control','fno_overlap_ifs',
                 'qwen_price','qwen_reports_weather','qwen_reports_weather_ifs']
    arms,candidates=policies(past,predictions)
    standalone=[]
    ranges=[]
    levels={}
    rng=np.random.default_rng(20261130)
    for cohort in ('full','ifs_overlap'):
        ptr=past if cohort=='full' else past[past.ifs_available.eq(1)]
        pte=test if cohort=='full' else test[test.ifs_available.eq(1)]
        names=list(dict.fromkeys(model for block,_,a,b in PAIRS if block==cohort for model in (a,b)))
        metrics,cuts=scores_at(ptr,pte,names,cohort)
        standalone.extend(metrics)
        levels[cohort]=cuts
        for block,label,base,extra in PAIRS:
            if cohort==block:
                point,lo,hi=paired_ranges(pte,base,extra,rng)
                ranges.append(dict(cohort=cohort,comparison=label,ap_change=point,ap_low=lo,ap_high=hi))
    warning.c.writejson(args.out/'past_operating_points.json', dict(
        false_alarm_calibration_rate=.10,thresholds=levels,gate_candidates=candidates,gate_selected=arms))
    gates=[dict(method='reference',**initial)]
    dates=[]
    for i,spec in enumerate(arms):
        name='forward_protected' if i==len(arms)-1 else spec['model']
        active=warning.decide(test,spec['rule'])
        summary,first=warning.metric(test,active)
        gates.append(dict(method=name,past_fp_removed=spec['fp'],past_forward_tp_removed=spec['forward_tp'],**summary))
        dates.append(first.assign(method=name))
        test['alert_'+name]=active
    standalone=pd.DataFrame(standalone)
    gates=pd.DataFrame(gates)
    pd.DataFrame(ranges).to_csv(args.out/'paired_ap_14d.csv',index=False,encoding='utf-8-sig')
    pd.concat(dates,ignore_index=True).to_csv(args.out/'test_first_alerts.csv',index=False,encoding='utf-8-sig')
    past.to_csv(args.out/'past_predictions.csv',index=False,encoding='utf-8-sig')
    test.to_csv(args.out/'test_predictions.csv',index=False,encoding='utf-8-sig')
    standalone.to_csv(args.out/'standalone_metrics.csv',index=False,encoding='utf-8-sig')
    gates.to_csv(args.out/'frozen_alert_gates.csv',index=False,encoding='utf-8-sig')
    print(standalone[standalone.item.eq('ALL')].to_string(index=False),flush=True)
    print(gates.to_string(index=False),flush=True)
    print(pd.DataFrame(ranges).to_string(index=False),flush=True)


if __name__=='__main__':
    main()

