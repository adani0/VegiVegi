"""Compare the high-anchor forecast with existing episodes and calibrate additional filters."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd

import compare_exact7_tail_models as models
from window_external_cohort import DATE, KEYS, ROOT, TEST_START


SOURCE = ROOT/'model_results/exact7_tail_models_v01'
audit = models.audit
METRIC = audit.baseline.warning.metric
GEOMETRY = ('upper_headroom','normalized_headroom','extreme_headroom')
PROBABILITIES = ('tail_high','tail_high_no_market','tail_return','tail_median','extra_trees','catboost','lightgbm','fno_price')
FRONTIERS = (('tail_high','extra_trees'),('tail_high','catboost'),('tail_high','fno_price'),
             ('tail_high','tail_high_no_market'),('upper_headroom','fno_price'),('normalized_headroom','extra_trees'),
             ('tail_high','tail_return','fno_price'),('normalized_headroom','catboost','fno_price'))


def features(rows,curve):
    q=curve[KEYS+['threshold','q0.1','q0.5','q0.9','q0.95']].rename(columns={'threshold':'required_log'})
    x=rows.merge(q,on=KEYS,validate='one_to_one')
    if len(x)!=len(rows):
        raise ValueError('Missing saved forecast distribution')
    spread=(x['q0.9']-x['q0.1']).clip(lower=.02)
    return x.assign(upper_headroom=x['q0.9']-x.required_log,
        normalized_headroom=(x['q0.9']-x.required_log)/spread,
        extreme_headroom=x['q0.95']-x.required_log,needs_new_high=x.required_log.gt(0),
        actual_return=x.endpoint_price/x.origin_price-1,
        g_percent=np.expm1(x.required_log),r90_pred=np.expm1(audit.LOG_TARGET+x['q0.9']-x.required_log))


def read_split(name,curve):
    rows=pd.read_csv(SOURCE/f'{name}_predictions.csv',parse_dates=[DATE,'resolved_at'],float_precision='round_trip')
    return features(rows,curve)


def reference_eighty(rows, rule):
    return audit.send(rows.assign(anchor_84=rows.reference_84),rule['spec'],rule['plan'])


def rolling_reference(past, prior_rule):
    series=[]
    for fold,valid in past.groupby('fold'):
        earlier=past[past.resolved_at.lt(pd.Timestamp(fold))]
        base=earlier.assign(anchor_84=earlier.reference_84)
        rule=dict(spec=prior_rule['spec'],plan=audit.fit(base,prior_rule['spec']))
        series.append(valid.assign(anchor_84=reference_eighty(valid,rule)))
    return pd.concat(series,ignore_index=True)


def losses(rows,flag):
    return audit.losses(rows,flag)


def rank_matrix(frame,sorted_columns):
    if frame.shape[1]!=len(sorted_columns):
        raise ValueError('Unexpected diagnostic columns')
    return np.column_stack([(.5/len(col))*(np.searchsorted(col,frame[:,i],side='left')+
        np.searchsorted(col,frame[:,i],side='right')) for i,col in enumerate(sorted_columns)])


def partitions(rows,mode):
    if mode=='pooled':
        return [('all',rows)]
    if mode=='crop':
        return rows.groupby('item')
    return rows.groupby('needs_new_high')


def evidence(known,target,cols,mode):
    """Distance below the Pareto frontier of prior hits and proximity to prior false alarms."""
    pool=known[known.anchor_84].dropna(subset=list(cols))
    probe=target[target.anchor_84].dropna(subset=list(cols))
    pools={key:group for key,group in partitions(pool,mode)}
    lower=pd.Series(np.nan,index=target.index)
    nearest=pd.Series(np.nan,index=target.index)
    for group,sub in partitions(probe,mode):
        ref=pools.get(group)
        if ref is None or ref.spike_label.sum()<4 or ref.spike_label.eq(0).sum()<5 or sub.empty:
            continue
        sorted_columns=[np.sort(ref[col]) for col in cols]
        x=rank_matrix(sub[list(cols)].to_numpy(),sorted_columns)
        y=rank_matrix(ref[list(cols)].to_numpy(),sorted_columns)
        yhit=y[ref.spike_label.eq(1)]
        yfalse=y[ref.spike_label.eq(0)]
        # A large positive margin means every earlier hit outranked this alert on at least one coordinate.
        lower.loc[sub.index]=(yhit[None,:,:]-x[:,None,:]).max(axis=2).min(axis=1)
        distances=np.abs(yfalse[None,:,:]-x[:,None,:]).max(axis=2)
        neg=ref[ref.spike_label.eq(0)]
        same=(sub.item.to_numpy()[:,None]==neg.item.to_numpy()[None,:])&(sub[DATE].to_numpy()[:,None]==neg[DATE].to_numpy()[None,:])
        distances[same]=np.inf
        nearest.loc[sub.index]=distances.min(axis=1)
    return lower,nearest


def frontier_sent(rows,metrics,buffer,require_near):
    margin,proximity=metrics
    veto=margin.gt(buffer)
    if require_near is not None:
        veto &= proximity.le(require_near)
    return rows.anchor_84 & ~veto


def fit_scalar(known,cols,mode,ranking):
    active=known[known.anchor_84].dropna(subset=list(cols))
    plan={}
    for key,x in partitions(active,mode):
        tp=x[x.spike_label.eq(1)]
        if len(tp)<4 or len(x)<12:
            continue
        cutoff=x[list(cols)].quantile(ranking)
        # Translate the rectangle until no calibration hit occupies its interior.
        relax=max(0.,float((cutoff-tp[list(cols)]).min(axis=1).max()))
        plan[str(key)]={k:float(v-relax) for k,v in cutoff.items()}
    return plan


def scalar_sent(rows,cols,mode,plan):
    veto=pd.Series(False,index=rows.index)
    for name,group in partitions(rows[rows.anchor_84],mode):
        cut=plan.get(str(name))
        if cut:
            veto.loc[group.index]=group[list(cols)].lt(pd.Series(cut)).all(axis=1)
    return rows.anchor_84 & ~veto


def choose(past):
    epochs=[('fit',past,past)]+[(fold,past[past.resolved_at.lt(pd.Timestamp(fold))],valid)
                                for fold,valid in list(past.groupby('fold'))[1:]]
    groups={'probability':tuple((x,) for x in PROBABILITIES),
            'geometry':tuple((x,) for x in GEOMETRY)+(('upper_headroom','extra_trees'),('normalized_headroom','fno_price')),
            'two_probabilities':FRONTIERS[:4]}
    all_candidates=[]

    def record(family,spec,hist,numerical):
        base,*future=hist
        clean=sum(fp>0 and tp==0 for fp,tp in future)
        return dict(family=family,spec=spec,plan=numerical,fit_fp=base[0],fit_tp=base[1],
                    forward_fp=sum(x[0] for x in future),forward_tp=sum(x[1] for x in future),
                    supporting_folds=clean,fold_losses={name:dict(fp=loss[0],tp=loss[1]) for (name,_,_),loss in zip(epochs,hist,strict=True)})

    for name,pairs in groups.items():
        for cols,mode,q in product(pairs,('pooled','crop','regime'),(.12,.25,.4,.55)):
            numbers=[fit_scalar(known,cols,mode,q) for _,known,_ in epochs]
            passed=[losses(valid,scalar_sent(valid,cols,mode,cut)) for (_,_,valid),cut in zip(epochs,numbers,strict=True)]
            all_candidates.append(record(name,(cols,mode,q),passed,numbers[0]))
    for cols,mode in product(FRONTIERS,('pooled','crop','regime')):
        measures=[evidence(known,valid,cols,mode) for _,known,valid in epochs]
        for buffer,near in product((0.,.05,.10,.20),(None,.10,.20)):
            result=[losses(valid,frontier_sent(valid,margin,buffer,near)) for (_,_,valid),margin in zip(epochs,measures,strict=True)]
            all_candidates.append(record('frontier',(cols,mode,buffer,near),result,None))
    selected=[]
    fallback=dict(spec=None,plan=None)
    for name in (*groups,'frontier'):
        viable=[r for r in all_candidates if r['family']==name and r['fit_tp']==r['forward_tp']==0 and r['forward_fp']>0]
        if viable:
            selected.append(max(viable,key=lambda r:(r['supporting_folds'],r['forward_fp'],r['fit_fp'])))
        else:
            selected.append(dict(family=name,**fallback))
    return selected,pd.DataFrame(all_candidates)


def evaluate(past,test,selected):
    ref=test.assign(anchor_70=test.anchor_84)
    original=test.anchor_84 & test.spike_label.eq(1)
    comparison=[]
    dates=[]
    removed=[]
    for r in [dict(family='reference_80',spec=None),*selected]:
        spec=r['spec']
        if spec is None:
            sent=test.anchor_84.copy()
        elif r['family']=='frontier':
            cols,mode,buffer,near=spec
            sent=frontier_sent(test,evidence(past,test,cols,mode),buffer,near)
        else:
            cols,mode,_=spec
            sent=scalar_sent(test,cols,mode,r['plan'])
        if (sent&~test.anchor_84).any():
            raise ValueError('A filter created a new alarm')
        stat,timing=METRIC(ref,sent)
        first=timing.old_first.notna()
        comparison.append(dict(method=r['family'],active=spec is not None,same_true_dates=bool(original.eq(sent&test.spike_label.eq(1)).all()),
            first_dates_kept=int(timing.loc[first,'old_first'].eq(timing.loc[first,'new_first']).sum()),**stat))
        dates.append(timing.assign(method=r['family']))
        removed.append(test.loc[test.anchor_84&~sent,KEYS+['spike_label','resolved_at','actual_return','required_log',
            'r90_pred','extra_trees','tail_high','fno_price']].assign(method=r['family']))
    return pd.DataFrame(comparison),pd.concat(dates),pd.concat(removed)


def standalone(rows,cuts):
    scored=rows.assign(native_cut=rows.item.map(cuts),native_alert=rows.tail_high.ge(rows.item.map(cuts)))
    stat,f=METRIC(scored.assign(anchor_70=rows.anchor_84),scored.native_alert)
    f['status']=np.select([f.old_first.isna()&f.new_first.notna(),f.old_first.notna()&f.new_first.isna(),
        f.new_first.gt(f.old_first),f.new_first.lt(f.old_first),f.old_first.notna()&f.new_first.eq(f.old_first)],
        ['new_only','lost','later','earlier','same'],default='neither')
    f['days_vs_baseline']=(f.new_first-f.old_first).dt.days
    f=f.rename(columns={'old_first':'first_80','new_first':'first_tail_high'})
    f=f.merge(scored[KEYS+['tail_high','native_cut','actual_return','g_percent','r90_pred','q0.95']].rename(columns={DATE:'first_80'}),
              on=['item','first_80'],how='left',validate='many_to_one')
    misses=scored.loc[scored.anchor_84 & scored.spike_label.eq(1)&~scored.native_alert,KEYS+['run_id','resolved_at',
        'actual_return','g_percent','r90_pred','tail_high','native_cut']].merge(f[['item','run_id','status']],on=['item','run_id'],validate='many_to_one')
    if [stat[k] for k in ('fp','tp','detected','lost','later','removed_tp')]!=[61,45,24,7,3,10]:
        raise ValueError('The archived 61-FP standalone result changed')
    return pd.DataFrame([dict(**stat,**{f'status_{k}':int(v) for k,v in f.status.value_counts().items()})]),f,misses


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args()
    if (args.out/'comparison.csv').exists():
        raise FileExistsError('Use a fresh directory for a completed experiment')
    args.out.mkdir(parents=True,exist_ok=True)
    prior=json.loads((SOURCE/'protocol_before_test.json').read_text(encoding='utf-8'))
    prior_guard=next(r for r in prior['guard'] if (r['anchor'],r['family'])==('reference_84','both'))
    quantiles=pd.read_csv(SOURCE/'quantile_predictions.csv',parse_dates=[DATE],float_precision='round_trip')
    high=quantiles[quantiles.model.eq('tail_high')]
    verify_past=read_split('past',high[high.split.ne('test')])
    past=rolling_reference(verify_past,prior_guard)
    if len(past)!=811 or not past.resolved_at.lt(TEST_START).all():
        raise ValueError('Historical dates changed')
    selected,candidates=choose(past)
    eligible=[r for r in selected if r['spec']]
    primary=max(eligible,key=lambda r:(r['supporting_folds'],r['forward_fp'],r['fit_fp']))['family'] if eligible else None
    audit.baseline.warning.c.writejson(args.out/'protocol_before_test.json',dict(
        source_sha=audit.baseline.warning.c.sha(SOURCE/'past_predictions.csv'),
        prior_80=prior_guard,past_through=past.resolved_at.max(),
        selection='earlier quarter fits only; zero hit losses; most supporting folds then most false alerts removed',
        primary=primary,selected=selected))
    new=read_split('test',high[high.split.eq('test')])
    test=new.assign(anchor_84=reference_eighty(new,prior_guard))
    exact,dates,misses=standalone(test,prior['cutoffs']['tail_high'])
    summary,first,removed=evaluate(past,test,selected)
    original=summary.iloc[0]
    if [original[k] for k in ('n','fp','tp','detected','first_dates_kept','early_kept')]!=[464,80,37,27,27,2]:
        raise ValueError('Existing 80-FP rule did not reproduce')
    for name,table in dict(standalone_summary=exact,standalone_episodes=dates,standalone_missed_dates=misses,
        past_candidates=candidates,comparison=summary,first_alert_dates=first,removed_alerts=removed).items():
        table.to_csv(args.out/f'{name}.csv',index=False,encoding='utf-8-sig')
    print('Past-only primary:',primary,flush=True)
    print(exact.to_string(index=False),flush=True)
    print(summary[['method','fp','tp','same_true_dates','detected','first_dates_kept','early_kept']].to_string(index=False),flush=True)


if __name__=='__main__':
    main()
