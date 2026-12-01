"""Protect recoveries and breakouts separately under the frozen 66-FP alert rule."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import evaluate_exact7_rebound_rescue as rebound
import evaluate_exact7_rebound_stress as stress


base=rebound.base
models=rebound.models
audit=rebound.audit
DATE,KEYS,TEST_START=rebound.DATE,rebound.KEYS,rebound.TEST_START
SOURCE=stress.FIRST
EXTREMES=('rebound','breakout')
FIELDS=(*rebound.COLS,'turn_in_volume','mean_return3')
TARGETS={'rebound':('local_departure','median_gap'),'breakout':('endpoint_above_prior_high','required_from_high')}


def regime_data(path):
    rows=rebound.dataset(path)
    middle=rows.target_from_median
    high=rows.required_from_high
    comparable=middle.notna()&high.notna()
    if (high[comparable]>middle[comparable]+1e-12).any():
        raise ValueError('The historical high is lower than the historical median')
    return rows.assign(median_gap=middle,regime=np.select(
        [~comparable,middle.le(0),high.gt(0)],['unavailable','rebound','breakout'],default='middle'),
        mean_return3=rows.ret3/3,
        turn_in_volume=rows.ret1.clip(lower=0)*np.exp(rows.log_weekday_volume.clip(upper=0)))


def forecast(data,origins,cutoff):
    train=data[data.target_date.lt(cutoff)&data.spike20.notna()]
    query=origins.merge(data,on=KEYS,validate='one_to_one')
    if len(query)!=len(origins) or train.target_date.max()>=query[DATE].min():
        raise ValueError('Invalid training or prediction chronology')
    parts=[]
    for name,(value,gap) in TARGETS.items():
        here=query[query.regime.eq(name)]
        if here.empty:
            continue
        past=train[train.regime.eq(name)&train[value].notna()]
        raw=rebound.quantiles(past,here,value,list(FIELDS))
        tail,levels=models.quantile_tail(raw,here[gap])
        parts.append(here[KEYS].assign(regime_probability=tail,
              regime_upper_margin=levels[:,8]-here[gap],
              regime_return90=np.expm1(rebound.GOAL+levels[:,8]-here[gap])))
        print(f'{cutoff.date()} {name}: fit {len(past)}, evaluate {len(here)}',flush=True)
    return origins.merge(pd.concat(parts,ignore_index=True),on=KEYS,how='left',validate='one_to_one')


def attach(frame,data,cutoff):
    keep=['median_gap','regime','ret1','ret3','dip_28','dip_weekday','turn_in_volume','mean_return3','weekly_mad',
          'log_weekday_volume','local_departure']
    amended=frame.merge(data[KEYS+[col for col in keep if col not in frame]],on=KEYS,validate='one_to_one')
    return amended.merge(forecast(data,frame[KEYS],cutoff),on=KEYS,validate='one_to_one')


def historical_precedence(rows):
    relevant=rows[rows.anchor_84]
    comparison=[]
    for fold,g in relevant.groupby('fold'):
        for condition,h in g.groupby('regime'):
            affected=h[~h.anchor_66]
            comparison.append(dict(fold=fold,regime=condition,reference_alerts=len(h),reference_tp=int(h.spike_label.sum()),
                    excluded=len(affected),excluded_tp=int(affected.spike_label.sum())))
    return pd.DataFrame(comparison)


def partitions(rows,mode):
    return [('all',rows)] if mode=='pooled' else rows.groupby('item')


def learn(known,cols,mode,rank):
    plan={}
    for key,g in partitions(known.dropna(subset=cols),mode):
        hits=g[g.spike_label.eq(1)]
        if hits.empty:
            continue
        cut=g[list(cols)].quantile(rank)
        if len(cols)>1:
            # Keep any true case that fails the first test by guarding its remaining coordinate.
            latter=hits[hits[cols[0]].lt(cut[cols[0]])]
            if len(latter):
                cut[cols[1]]=min(cut[cols[1]],latter[cols[1]].min())
        else:
            cut[cols[0]]=min(cut[cols[0]],hits[cols[0]].min())
        plan[str(key)]={name:float(value) for name,value in cut.items()}
    return plan


def screen(rows,cols,mode,plan):
    down=pd.Series(False,index=rows.index)
    for key,part in partitions(rows,mode):
        cut=plan.get(str(key))
        if cut:
            down.loc[part.index]=part[list(cols)].lt(pd.Series(cut)).all(axis=1)
    return down


def recipes(past):
    designs={
        'rebound':(('regime_probability',),('regime_probability','dip_28'),('scaled_28','dip_28'),
                   ('regime_upper_margin','dip_weekday'),('local_rebound','dip_28')),
        'breakout':(('regime_probability',),('regime_probability','ret1'),('regime_probability','ret3'),
                    ('ret1','ret3'),('turn_in_volume','ret3'),('regime_upper_margin','mean_return3')),
    }
    periods=[('fit',past,past)]+[
        (fold,past[past.resolved_at.lt(pd.Timestamp(fold))],query) for fold,query in list(past.groupby('fold'))[1:]]
    chosen,records={},[]
    for pool in ('all_origins','existing_alerts'):
        chosen[pool]={}
        for regime in EXTREMES:
            hypotheses=[]
            for cols,mode,rank in product(designs[regime],('pooled','crop'),(.15,.30,.45,.60)):
                episodes=[]
                for name,known,query in periods:
                    reference=known[known.regime.eq(regime)&(True if pool=='all_origins' else known.anchor_84)]
                    support=learn(reference,cols,mode,rank)
                    # Score both the actual gate and the broader earlier low-score challenge.
                    broad=stress.stress_mask(known,query,.60)
                    rejected=query.anchor_84&~query.anchor_66
                    check=query[query.regime.eq(regime)&(broad|rejected)]
                    remove=screen(check,cols,mode,support)
                    y=check.spike_label.eq(1)
                    episodes.append((name,int((remove&~y).sum()),int((remove&y).sum()),support))
                fit,*future=episodes
                hypotheses.append(dict(pool=pool,regime=regime,signals=cols,mode=mode,quantile=rank,cutoffs=fit[-1],
                    past_fit_fp=fit[1],past_fit_tp=fit[2],forward_fp=sum(x[1] for x in future),forward_tp=sum(x[2] for x in future),
                    forward_folds={x[0]:dict(fp=x[1],tp=x[2]) for x in future}))
            records.extend(hypotheses)
            valid=[r for r in hypotheses if r['past_fit_tp']==r['forward_tp']==0 and r['forward_fp']>0 and r['cutoffs']]
            chosen[pool][regime]=max(valid,key=lambda x:(x['forward_fp'],x['past_fit_fp'])) if valid else None
    return chosen,pd.DataFrame(records)


def compare(rows,choices):
    ref=rows.assign(anchor_70=rows.anchor_84)
    unprotected=rows.anchor_84 & ~rows.anchor_66
    y=rows.spike_label.eq(1)
    original=rows.anchor_84&y
    fixed=rows.anchor_66 | (unprotected & rows.regime.isin(EXTREMES))
    methods={'reference_80':rows.anchor_84,'reference_66':rows.anchor_66,
             'rebound_only':rows.anchor_66 | (unprotected&rows.regime.eq('rebound')),
             'breakout_only':rows.anchor_66 | (unprotected&rows.regime.eq('breakout')),
             'protect_both_regimes':fixed}
    for method,rules in choices.items():
        flag=fixed.copy()
        for regime,spec in rules.items():
            if spec is None:
                continue
            selected=rows.loc[unprotected&rows.regime.eq(regime)]
            gate=screen(selected,spec['signals'],spec['mode'],spec['cutoffs'])
            flag.loc[selected.index]=~gate
        methods['specialists_'+method]=flag
    details,matches,counts=[],[],[]
    for name,flag in methods.items():
        if (flag&~rows.anchor_84).any():
            raise ValueError('The rescue introduced an alert date outside the original 80 rule')
        stats,first=base.METRIC(ref,flag)
        old=first.old_first.notna()
        counts.append(dict(method=name,same_true_dates=bool(original.eq(flag&y).all()),
            first_dates_kept=int(first.loc[old,'old_first'].eq(first.loc[old,'new_first']).sum()),
            restored_tp=int((unprotected&flag&y).sum()),restored_fp=int((unprotected&flag&~y).sum()),**stats))
        matches.append(first.assign(method=name))
        details.append(rows.loc[unprotected,KEYS].assign(method=name,sent=flag[unprotected]))
    cases=rows.loc[unprotected,KEYS+['regime','spike_label','resolved_at','actual_return','g_percent',
        'median_gap','ret1','ret3','log_weekday_volume','regime_probability','regime_return90']].copy()
    by=cases.groupby('regime').spike_label.agg(total='size',actual_spikes='sum').reset_index()
    by['false_alarms']=by.total-by.actual_spikes
    status=pd.concat(details)
    cases=cases.merge(status.pivot(index=KEYS,columns='method',values='sent').reset_index(),on=KEYS,validate='one_to_one')
    return pd.DataFrame(counts),pd.concat(matches),cases,by


@threadpool_limits.wrap(limits=2)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('data','out'):
        p.add_argument('--'+key,type=Path,required=True)
    args=p.parse_args()
    if (args.out/'comparison.csv').exists():
        raise FileExistsError('Use another path for a completed analysis')
    args.out.mkdir(parents=True,exist_ok=True)
    data=regime_data(args.data)
    raw=pd.read_csv(SOURCE/'past_predictions.csv',parse_dates=[DATE,'resolved_at'],float_precision='round_trip')
    if len(raw)!=811 or not raw.resolved_at.lt(TEST_START).all():
        raise ValueError('Calibration contains a late label')
    past=pd.concat([attach(g,data,pd.Timestamp(fold)) for fold,g in raw.groupby('fold')],ignore_index=True)
    historical=historical_precedence(past)
    rules,table=recipes(past)
    audit.baseline.warning.c.writejson(args.out/'protocol_before_test.json',dict(
        outcomes_known_through=past.resolved_at.max(),target='7 calendar days and at least 20%',
        structural_policy='restore if target <= lagged median or target > lagged high; otherwise keep 66 decision',
        specialists=rules,model_cutoff='first day of each historical fold, then July 1',
        source_sha=audit.baseline.warning.c.sha(args.data)))
    actual=pd.read_csv(SOURCE/'test_predictions.csv',parse_dates=[DATE,'resolved_at'],float_precision='round_trip')
    test=attach(actual,data,TEST_START)
    result,first,cases,by=compare(test,rules)
    if result.iloc[:2][['fp','tp','detected','first_dates_kept']].to_numpy().tolist()!=[[80,37,27,27],[66,34,24,24]]:
        raise ValueError('The frozen baseline did not reproduce')
    if len(cases)!=17 or int(cases.spike_label.sum())!=3:
        raise ValueError('The 66-case dates changed')
    for name,out in dict(comparison=result,first_alert_dates=first,cases=cases,by_regime=by,
        past_replay_by_regime=historical,past_candidates=table).items():
        out.to_csv(args.out/f'{name}.csv',index=False,encoding='utf-8-sig')
    print(by.to_string(index=False),flush=True)
    print(result[['method','fp','tp','detected','first_dates_kept','restored_tp','restored_fp']].to_string(index=False),flush=True)


if __name__=='__main__':
    main()
