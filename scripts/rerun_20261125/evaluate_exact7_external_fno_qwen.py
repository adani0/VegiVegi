"""Compare exact +7 calendar days with the prior 5–9 day spike condition."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import evaluate_window_external_fno_qwen as old
import window_episode_alerts as events
from window_external_cohort import DATE, KEYS, TEST_START


NAMES = ('fno_price', 'fno_reports_weather', 'fno_overlap_control', 'fno_overlap_ifs',
         'qwen_price', 'qwen_reports_weather', 'qwen_reports_weather_ifs')


def aligned_predictions(path, previous):
    fno = pd.read_csv(path/'fno/fno_predictions.csv',parse_dates=[DATE,'resolved_at'],float_precision='round_trip')
    qwen = old.qwen_predictions(path/'qwen')
    reference_cols = ['anchor_70', old.warning.veto.BASE, 'observation_index', 'spike_label', *NAMES]
    exact = fno.merge(qwen[KEYS+['spike_label',*[m for m in NAMES if m.startswith('qwen_')]]],
                      on=KEYS+['spike_label'],validate='one_to_one')
    if len(exact)!=len(fno) or len(exact)!=len(qwen):
        raise ValueError('Exact-day origin keys or outcomes differ between FNO and Qwen')
    for split in ('past','test'):
        control = pd.read_csv(previous/f'{split}_predictions.csv',parse_dates=[DATE],float_precision='round_trip')
        control = control[KEYS+reference_cols].rename(columns={col:'window_'+col for col in ['spike_label',*NAMES]})
        data = exact[exact.split.eq(split)].merge(control,on=KEYS,validate='one_to_one')
        if len(data)!=exact.split.eq(split).sum() or not data.spike_window.eq(data.window_spike_label).all():
            raise ValueError('Exact 7-day origins do not align with the old 5–9 day labels')
        if not (data.spike_label<=data.spike_window).all():
            raise ValueError('An exact +7 day positive must also be positive in the 5–9 day window')
        data = data.sort_values(KEYS).reset_index(drop=True)
        data['run_id'] = -1
        for _, rows in data.groupby('item'):
            data.loc[rows.index,'run_id'] = events.episodes(rows)
        yield data


def prevalence(past, test):
    summary=[]
    for split, data in [('past',past),('test',test)]:
        for item, rows in [('ALL',data),*data.groupby('item')]:
            summary.append(dict(split=split,item=item,n=len(rows),window=int(rows.spike_window.sum()),
                                exact7=int(rows.spike_label.sum())))
    return pd.DataFrame(summary)


def matched_models(past,test):
    candidates=[]
    thresholds={}
    sensitivity=[]
    rng=np.random.default_rng(20261130)
    for cohort in ('full','ifs_overlap'):
        a=past if cohort=='full' else past[past.ifs_available.eq(1)]
        b=test if cohort=='full' else test[test.ifs_available.eq(1)]
        names=list(dict.fromkeys(model for part,_,x,y in old.PAIRS if part==cohort for model in (x,y)))
        other=['window_'+name for name in names]
        for case, truth, scores in [('native_5to9','spike_window',other),('old_score_on_exact7','spike_label',other),
                                    ('new_score_on_exact7','spike_label',names)]:
            rows, cuts=old.scores_at(a.assign(spike_label=a[truth]),b.assign(spike_label=b[truth]),scores,cohort)
            candidates.extend(dict(target_and_model=case,**row) for row in rows)
            thresholds[cohort+'_'+case]=cuts
        for name in names:
            point,low,high=old.paired_ranges(b,'window_'+name,name,rng)
            sensitivity.append(dict(cohort=cohort,model=name,ap_change=point,ap_low=low,ap_high=high))
    return pd.DataFrame(candidates),thresholds,pd.DataFrame(sensitivity)


def gate_comparison(past, test):
    reference, _=old.warning.metric(test,test.anchor_70)
    report=[dict(method='relabeled_window_reference',**reference)]
    firsts=[]
    choices, scan=old.policies(past,NAMES)
    for i, option in enumerate(choices):
        name='forward_protected' if i==len(choices)-1 else option['model']
        alarm=old.warning.decide(test,option['rule'])
        measures, first=old.warning.metric(test,alarm)
        report.append(dict(method=name,past_forward_tp_removed=option['forward_tp'],**measures))
        firsts.append(first.assign(method=name))
        test['alert_'+name]=alarm
    return pd.DataFrame(report),pd.concat(firsts,ignore_index=True),dict(selected=choices,candidates=scan)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for arg in ('out','previous'):
        parser.add_argument('--'+arg,type=Path,required=True)
    args=parser.parse_args()
    past,test=aligned_predictions(args.out,args.previous)
    if not past.resolved_at.lt(TEST_START).all():
        raise ValueError('A calibration label was determined during testing')
    stat=prevalence(past,test)
    metrics,thresholds,ap_range=matched_models(past,test)
    policy,timing,gates=gate_comparison(past,test)
    old.warning.c.writejson(args.out/'thresholds_from_past.json',dict(horizon=7,rate=.10,thresholds=thresholds,gate=gates))
    for name, frame in [('label_counts',stat),('matched_metrics',metrics),('paired_exact7_ap_14d',ap_range),
                        ('frozen_alert_gates',policy),('test_first_alerts',timing),('past_predictions',past),
                        ('test_predictions',test)]:
        frame.to_csv(args.out/f'{name}.csv',index=False,encoding='utf-8-sig')
    print(stat.to_string(index=False),flush=True)
    print(metrics.loc[metrics.item.eq('ALL'),['target_and_model','cohort','model','ap','past_ap','tp','fp']].to_string(index=False),
          flush=True)
    print(policy.to_string(index=False),flush=True)


if __name__=='__main__':
    main()
