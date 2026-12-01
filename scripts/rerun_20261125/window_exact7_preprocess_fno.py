"""Compare causal decompositions using the same price-volume 28-input, 6-mode FNO."""
import argparse
from itertools import product
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score
import torch

import exact7_preprocess_features as inputs
import window_exact7_fno_followup as prior
from window_external_cohort import DATE, KEYS, TEST_START, read_panel


warning=prior.warning
fno=prior.fno
ARM=fno.previous.Arm(modes=6)
RAW='laplace_28_m6'


def fixed_rule(folder):
    rule=json.loads((folder/'protocol_before_test.json').read_text(encoding='utf-8'))['selected']['historical_fit']['rule']
    if rule['score']!=RAW or rule['mode']!='pooled' or rule['margin']!=0:
        raise ValueError('The archived 91-FP rule changed')
    return rule


def apply_second(frame, first_mask, rule):
    return warning.decide(frame.assign(anchor_70=first_mask),rule)


def fold_anchors(past, base):
    rebuilt=[]
    for fold, current in past.groupby('fold'):
        cut=pd.Timestamp(fold)
        before=past[past.resolved_at.lt(cut)]
        known=before.assign(anchor_70=before.anchor_95)
        rule=prior.learn_base(known,base)
        rebuilt.append(current.assign(anchor_91=apply_second(current,current.anchor_95,rule)))
    return pd.concat(rebuilt,ignore_index=True)


def make_scores(rows, cutoff, labels, matrices):
    training=labels[labels.endpoint_price.notna() & labels.resolved_at.lt(cutoff)]
    test=rows[KEYS+['spike_label']].merge(labels,on=KEYS,validate='one_to_one')
    if len(test)!=len(rows) or not test.spike_label.eq(test.endpoint_spike).all():
        raise ValueError('The exact-seven-day benchmark dates and spike labels must match')
    if training.resolved_at.max()>=test[DATE].min():
        raise ValueError('A training label resolves after test origins begin')
    y=training.target_return.to_numpy()
    tr=training.feature_index.to_numpy()
    te=test.feature_index.to_numpy()
    result=rows.copy()
    print(cutoff.date(),len(tr),'training samples;',len(te),'evaluation dates',flush=True)
    for name,x in matrices.items():
        result[name]=fno.fit(x,tr,te,y,arm=ARM)
        print(cutoff.date(),name,'scored',flush=True)
    stl_scores=result[['stl_7','stl_365','stl_combined','stl_replace']]
    other_scores=result[['haar','ewma','lag_projection','robust_gap','dynamic_shock','calendar_normal']]
    result['stl_consensus']=stl_scores.median(axis=1)
    result['other_consensus']=other_scores.median(axis=1)
    result['raw_and_stl']=result[[RAW,'stl_consensus']].max(axis=1)
    return result


def drops(rows, rule):
    return warning.removals(rows.assign(anchor_70=rows.anchor_91),rule)


def select(past, names):
    trials=[]
    folds=[pd.Timestamp(fold) for fold in sorted(past.fold.unique())[1:]]
    replay=[(past[past.resolved_at.lt(d)],past[past.fold.eq(str(d.date()))]) for d in folds]
    def fit(frame, option):
        return warning.learn_rule(frame.assign(anchor_70=frame.anchor_91),option)
    for name,group,margin in product(names,('pooled','crop'),(.0,.025,.075)):
        option=(name,margin,group,'all',None)
        rule=fit(past,option)
        fp,tp=drops(past,rule)
        if tp:
            raise ValueError('The applied fit removed a historical confirmed warning')
        earlier=[drops(test,fit(train,option)) for train,test in replay]
        trials.append(dict(score=name,mode=group,margin=margin,fit_fp=fp,rule=rule,
                           forward_fp=sum(r[0] for r in earlier),forward_tp=sum(r[1] for r in earlier),
                           folds=earlier))
    baseline=dict(score='reference',rule=None,fit_fp=0,forward_fp=0,forward_tp=0)
    winners={}
    categories={'raw':lambda n:n==RAW,'stl':lambda n:'stl' in n,
                'other':lambda n:n!=RAW and 'stl' not in n}
    for group,belongs in categories.items():
        subset=[t for t in trials if belongs(t['score'])]
        winners[group+'_historical_fit']=max([baseline,*subset],
            key=lambda t:(t['fit_fp'],-t['forward_tp'],t['forward_fp']))
        winners[group+'_sequential']=max([baseline,*(t for t in subset if t['forward_tp']==0 and t['forward_fp']>0)],
            key=lambda t:(t['forward_fp'],t['fit_fp']))
    return winners,trials


def measure(test, selected):
    results=[]
    timings=[]
    dropped=[]
    base=test.assign(anchor_70=test.anchor_91)
    for case,item in [('reference_91',dict(rule=None,score='reference')),*selected.items()]:
        actions=warning.decide(base,item['rule'])
        measures,first=warning.metric(base,actions)
        test['sent_'+case]=actions
        results.append(dict(method=case,score=item['score'],**measures))
        timings.append(first.assign(method=case))
        removed=test.loc[test.anchor_91 & ~actions,KEYS+['spike_label','spike_window','run_id']]
        dropped.append(removed.assign(method=case))
    return pd.DataFrame(results),pd.concat(timings,ignore_index=True),pd.concat(dropped,ignore_index=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('data','stl','previous','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    a=parser.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    panel=read_panel(a.data)
    stl=pd.read_csv(a.stl,parse_dates=[DATE])
    audited=json.loads((a.stl.parent/'stl_preprocess.json').read_text(encoding='utf-8'))
    if audited['source_sha']!=warning.c.sha(a.data) or len(stl)!=len(panel):
        raise ValueError('STL preprocessing must use the same price panel')
    labels,raw=prior.window_features(panel)
    matrices=inputs.feature_windows(panel,labels,raw,stl)
    names=[RAW,*matrices,'stl_consensus','other_consensus','raw_and_stl']
    base=fixed_rule(a.previous)
    past0=prior.read_predictions(a.previous/'past_predictions.csv')
    past0[RAW]=past0[RAW].astype('float32')
    check=prior.learn_base(past0.assign(anchor_70=past0.anchor_95),base)
    if check!=base or len(past0)!=811 or not past0.resolved_at.lt(TEST_START).all():
        raise ValueError('The archived 91-FP rule or prior-quarter outcomes did not reproduce')
    past0=fold_anchors(past0,base)
    past=pd.concat([make_scores(g,pd.Timestamp(fold),labels,matrices) for fold,g in past0.groupby('fold')],
                   ignore_index=True)
    chosen,trials=select(past,names)
    warning.c.writejson(a.out/'protocol_before_test.json',dict(horizon_days=7,spike_increase=.20,
        input_observations=28,modes=6,epochs=fno.EPOCHS,training_seeds=fno.SEEDS,
        inputs=list(matrices),fixed_91=base,candidates=len(trials),selected=chosen,
        max_resolved_calibration=past.resolved_at.max(),main_inputs_sha=warning.c.sha(a.data),
        stl_inputs_sha=warning.c.sha(a.stl)))
    past.to_csv(a.out/'past_predictions.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(trials).to_csv(a.out/'past_candidate_rules.csv',index=False,encoding='utf-8-sig')
    print('Prior-only scores:',{k:(v['score'],v['fit_fp'],v['forward_fp'],v['forward_tp']) for k,v in chosen.items()},flush=True)

    ref=prior.read_predictions(a.previous/'test_predictions.csv')
    ref[RAW]=ref[RAW].astype('float32')
    anchor=apply_second(ref,ref.anchor_95,base)
    if not anchor.eq(ref.alert_historical_fit).all():
        raise ValueError('The archived alert flags no longer match the 91-FP reference')
    metrics,_=warning.metric(ref.assign(anchor_70=anchor),anchor)
    if [metrics[k] for k in ('n','fp','tp','detected','early_kept')]!=[464,91,37,27,2]:
        raise ValueError('The late-year benchmark changed')
    test=make_scores(ref.assign(anchor_91=anchor),TEST_START,labels,matrices)
    result,dates,dropped=measure(test,chosen)
    ranks=pd.DataFrame([dict(score=name,past_ap=average_precision_score(past.spike_label,past[name]),
                             test_ap=average_precision_score(test.spike_label,test[name])) for name in names])
    for name,frame in [('test_results',result),('test_first_alerts',dates),('test_removed_alerts',dropped),
                       ('test_predictions',test),('ranking_ap',ranks)]:
        frame.to_csv(a.out/f'{name}.csv',index=False,encoding='utf-8-sig')
    print(ranks.to_string(index=False),flush=True)
    print(result.to_string(index=False),flush=True)


if __name__=='__main__':
    main()

