"""Compare direct classifiers with forecasts of seven-day price distributions."""
import argparse
from itertools import product
import json
from pathlib import Path

from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier, LGBMRegressor
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

import analyze_exact7_shared_errors as audit
from window_external_cohort import DATE, KEYS, PRICE, TEST_START, VOLUME


BASE_MODELS = audit.SCORES
DIRECT = ('catboost', 'lightgbm', 'extra_trees')
QUANTILES = np.array([.025,.05,.10,.20,.35,.50,.65,.80,.90,.95,.975])
QUANTILE_FEATURES = {'tail_return': ('ret7_realized','target_return'),
                     'tail_median': ('endpoint_above_prior_median','target_from_median'),
                     'tail_high': ('endpoint_above_prior_high','required_from_high'),
                     'tail_high_no_market': ('endpoint_above_prior_high','required_from_high')}
MARKET = ('breadth_3','within_3','mix_3','fraction_up_five_pct_1','fraction_up_five_pct_7d',
          'median_return_3','within_market_price_7d','mix_7d')
PRICE_FIELDS = ('ret1','ret3','ret7','ret14','weekly_mad','price_acceleration','price_above_median',
               'required_from_high','required_in_weekly_mad','price_jump_on_thin_volume',
               'log_weekday_volume','log_volume_change','log_volume_28','recent_range',
               'month_sin','month_cos','dow_sin','dow_cos','days_since_trade','crop_cabbage','crop_radish','crop_onion','crop_green_onion')
FEATURES = (*PRICE_FIELDS,*MARKET)
MODELS = (*DIRECT,*QUANTILE_FEATURES)
COMMON_LGB = dict(n_estimators=260,learning_rate=.04,num_leaves=13,min_child_samples=50,
                  reg_lambda=1.0,n_jobs=2,random_state=61,verbosity=-1,deterministic=True,force_col_wise=True)


def dataset(path):
    base, outcomes = audit.build_features(path)
    raw = pd.read_csv(path,parse_dates=[DATE]).sort_values(KEYS)
    windows=[]
    for _,g in raw.groupby('item'):
        price=np.log(g[PRICE])
        q=np.log(g[VOLUME])
        angle=g[DATE].dt.dayofweek*(2*np.pi/7)
        hi=price.shift(1).rolling(28,min_periods=14).max()
        lo=price.shift(1).rolling(28,min_periods=14).min()
        windows.append(g[KEYS+[name for name in MARKET if name not in base]].assign(
            ret3=price.diff(3),ret14=price.diff(14),log_volume_change=q.diff(),
            log_volume_28=np.log(g.volume_vs_past28),recent_range=hi-lo,
            dow_sin=np.sin(angle),dow_cos=np.cos(angle),days_since_trade=g[DATE].diff().dt.days))
    features=base.merge(pd.concat(windows),on=KEYS,validate='one_to_one')
    for key,item in [('cabbage','배추'),('radish','무'),('onion','양파'),('green_onion','대파')]:
        features['crop_'+key]=features.item.eq(item).astype(int)
    x=features.merge(outcomes,on=KEYS,validate='one_to_one')
    x['ret7_realized']=np.log1p(x.return7)
    x['target_return']=audit.LOG_TARGET
    x['target_from_median']=audit.LOG_TARGET+x.price_above_median
    x['endpoint_above_prior_high']=x.ret7_realized+x.required_from_high-audit.LOG_TARGET
    x[list(FEATURES)]=x[list(FEATURES)].replace([np.inf,-np.inf],np.nan)
    support=x.required_from_high.notna() & x.return7.notna()
    for value,threshold in QUANTILE_FEATURES.values():
        np.testing.assert_allclose((x[value]-x[threshold])[support],(x.ret7_realized-audit.LOG_TARGET)[support],atol=1e-13)
    return x


def quantile_tail(raw, threshold):
    """Invert the sorted quantiles with continuous log-odds tails at each edge."""
    sorted_levels=np.sort(raw,axis=1)
    alphas=logit(QUANTILES)
    output=[]
    for q,cut in zip(sorted_levels,threshold,strict=True):
        unique,first,count=np.unique(q,return_index=True,return_counts=True)
        z=np.array([alphas[i:i+n].mean() for i,n in zip(first,count,strict=True)])
        margin=np.interp(cut,unique,z)
        if len(unique)>1 and cut<unique[0]:
            margin=z[0]+(cut-unique[0])*(z[1]-z[0])/max(.025,unique[1]-unique[0])
        elif len(unique)>1 and cut>unique[-1]:
            margin=z[-1]+(cut-unique[-1])*(z[-1]-z[-2])/max(.025,unique[-1]-unique[-2])
        elif len(unique)==1:
            margin=z[0]+(cut-unique[0])/.05
        output.append(expit(-margin))
    # Extrapolation cannot dominate by reaching numerical endpoints of 0 or 1.
    return np.clip(output,1e-6,1-1e-6),sorted_levels


def predictions(data, origins, cutoff):
    train=data[data.target_date.lt(cutoff)&data.spike20.notna()&data.required_from_high.notna()]
    query=origins.merge(data,on=KEYS,validate='one_to_one')
    if len(query)!=len(origins) or not query.target_date.eq(query.resolved_at).all() or not query.spike20.eq(query.spike_label).all():
        raise ValueError('Forecast dates or official exact-day outcomes changed')
    if train.target_date.max()>=query[DATE].min() or query.required_from_high.isna().any():
        raise ValueError('Invalid chronological fit or missing past high')
    fields=list(FEATURES)
    classifiers={'catboost':CatBoostClassifier(iterations=300,depth=5,learning_rate=.05,l2_leaf_reg=5,
                    thread_count=2,random_seed=61,allow_writing_files=False,verbose=False),
                 'lightgbm':LGBMClassifier(**COMMON_LGB),
                 'extra_trees':make_pipeline(SimpleImputer(strategy='median',add_indicator=True),
                    ExtraTreesClassifier(n_estimators=350,min_samples_leaf=25,max_features=.8,n_jobs=2,random_state=61))}
    scored=query[KEYS].copy()
    for name,model in classifiers.items():
        model.fit(train[fields],train.spike20.astype(int))
        scored[name]=model.predict_proba(query[fields])[:,1]
    details=[]
    for model,(value,threshold) in QUANTILE_FEATURES.items():
        selected=list(PRICE_FIELDS) if model.endswith('_no_market') else fields
        quantiles=[]
        for alpha in QUANTILES:
            fit=LGBMRegressor(objective='quantile',alpha=alpha,**COMMON_LGB).fit(train[selected],train[value])
            quantiles.append(fit.predict(query[selected]))
        raw=np.column_stack(quantiles)
        scores,levels=quantile_tail(raw,query[threshold])
        scored[model]=scores
        scores_frame=query[KEYS+['spike_label',value,threshold]].rename(columns={value:'realized',threshold:'threshold'})
        scores_frame['raw_crossing']=np.any(np.diff(raw,axis=1)<0,axis=1)
        scores_frame['tail_probability']=scores
        for idx,alpha in enumerate(QUANTILES):
            scores_frame[f'q{alpha:g}']=levels[:,idx]
        details.append(scores_frame.assign(model=model))
    for row in scored[list(MODELS)].to_numpy():
        if not np.isfinite(row).all():
            raise ValueError('Nonfinite risk score')
    print(f'{cutoff.date()} · {len(train)} training outcomes · {len(query)} matched forecasts',flush=True)
    return scored,pd.concat(details,ignore_index=True),dict(cutoff=str(cutoff.date()),n=len(train),last_target=str(train.target_date.max().date()))


def references(past):
    past=past.merge(audit.historical_anchors(),on=KEYS,validate='one_to_one')
    return past.rename(columns={'anchor_84':'reference_84'})


def anchor_options(known, rows, frozen_qwen=None):
    cuts=audit.model_cuts(known,BASE_MODELS)
    ranked=audit.rank_scores(known,rows)
    ranked['reference_fno']=rows.fno_price.ge(rows.item.map(cuts['fno_price']))
    qwen_known=audit.native_anchor(audit.rank_scores(known,known),'qwen_price',cuts['qwen_price'])
    qwen=audit.native_anchor(ranked,'qwen_price',cuts['qwen_price'])
    spec=(('fno_price_rank',1),),.4,'pooled'
    rule=audit.fit(qwen_known,spec) if frozen_qwen is None else frozen_qwen
    ranked['reference_qwen_fno']=audit.send(qwen,spec,rule)
    return ranked


def prepare_guards(past):
    raw=past.copy()
    folds=[]
    for fold,valid in list(raw.groupby('fold'))[1:]:
        train=raw[raw.resolved_at.lt(pd.Timestamp(fold))]
        folds.append((anchor_options(train,train),anchor_options(train,valid)))
    frozen=json.loads((audit.ARCHIVE/'exact7_shared_error_audit_v02/protocol_before_test.json').read_text(encoding='utf-8'))
    frozen_qwen=frozen['native_rules']['qwen_price']['other_model']['plan']
    full=anchor_options(raw,raw,frozen_qwen)
    candidates,selected=[],[]
    for anchor in ('reference_84','reference_fno','reference_qwen_fno'):
        family_specs={'direct':[((m,1),) for m in DIRECT],
                      'distribution':[((m,1),) for m in QUANTILE_FEATURES],
                      'both':[((a,1),(b,1)) for a,b in product(DIRECT,('tail_high','tail_median'))]}
        known=full.assign(anchor_84=full[anchor])
        earlier=[(a.assign(anchor_84=a[anchor]),b.assign(anchor_84=b[anchor])) for a,b in folds]
        for family,vars in family_specs.items():
            rows=[]
            for spec in product(vars,(.15,.25,.4),('pooled','crop')):
                via=[audit.losses(b,audit.send(b,spec,audit.fit(a,spec))) for a,b in earlier]
                fitted=audit.fit(known,spec)
                prev=audit.losses(known,audit.send(known,spec,fitted))
                rows.append(dict(anchor=anchor,family=family,spec=spec,plan=fitted,
                                 forward_fp=sum(i for i,_ in via),forward_tp=sum(j for _,j in via),past_fp=prev[0],past_tp=prev[1]))
            eligible=[r for r in rows if r['forward_fp']>0 and r['forward_tp']==r['past_tp']==0]
            selected.append(max(eligible,key=lambda r:(r['forward_fp'],r['past_fp'])) if eligible else
                            dict(anchor=anchor,family=family,spec=None,plan={}))
            candidates.extend(rows)
    return frozen_qwen,selected,pd.DataFrame(candidates)


def evaluation_metrics(rows,cuts,split):
    output=[]
    for item,group in [('ALL',rows),*rows.groupby('item')]:
        y=group.spike_label.eq(1)
        for model in (*BASE_MODELS,*MODELS):
            score=group[model]
            alerts=score.ge(group.item.map(cuts[model]))
            output.append(dict(split=split,item=item,model=model,n=len(group),positives=int(y.sum()),
                ap=average_precision_score(y,score),roc=roc_auc_score(y,score),
                fp=int((alerts&~y).sum()),tp=int((alerts&y).sum()),
                brier=float(np.square(score-y.astype(int)).mean()) if model in MODELS else np.nan))
    return pd.DataFrame(output)


def replay_guard(test,selected):
    metrics,times,removed=[],[],[]
    for anchor in ('reference_84','reference_fno','reference_qwen_fno'):
        ref=test.assign(anchor_84=test[anchor],anchor_70=test[anchor])
        controls=[dict(anchor=anchor,family='original',spec=None,plan={})]
        for rule in [*controls,*[r for r in selected if r['anchor']==anchor]]:
            method=rule['family']
            alerts=audit.send(ref,rule['spec'],rule['plan'])
            stats,dates=audit.baseline.warning.metric(ref,alerts)
            old=dates.old_first.notna()
            metrics.append(dict(anchor=anchor,method=method,active=rule['spec'] is not None,
                first_dates_kept=int(dates.loc[old,'old_first'].eq(dates.loc[old,'new_first']).sum()),**stats))
            times.append(dates.assign(anchor=anchor,method=method))
            removed.append(ref.loc[ref.anchor_84&~alerts,KEYS+['spike_label',*MODELS]].assign(anchor=anchor,method=method))
    return pd.DataFrame(metrics),pd.concat(times),pd.concat(removed)


def joint_guard_diagnostics(past,test,selected,distribution,data):
    rule=next(x for x in selected if (x['anchor'],x['family'])==('reference_84','both'))
    if not rule['spec']:
        return pd.DataFrame(),pd.DataFrame(),pd.DataFrame()
    variables,_,scope=rule['spec']
    table=test.loc[test.reference_84,KEYS+['spike_label',*[v for v,_ in variables]]].copy()
    for v,direction in variables:
        cut=rule['plan'].get('all',{}).get(v,np.nan) if scope=='pooled' else table.item.map({k:x[v] for k,x in rule['plan'].items()})
        table['low_'+v]=(direction*table[v]).lt(cut)
    fields=['low_'+v for v,_ in variables]
    table['joint_low']=table[fields].all(axis=1)
    groups=table.groupby(fields+['spike_label']).size().rename('dates').reset_index()
    tail=next(v for v,_ in variables if v in QUANTILE_FEATURES)
    curve=distribution[distribution.model.eq(tail)][KEYS+['threshold','q0.5','q0.9']]
    table=table.merge(curve,on=KEYS,validate='one_to_one').merge(data[KEYS+['return7','peak_return','miss_reason']],on=KEYS,validate='one_to_one')
    table['predicted_p90_return']=np.expm1(audit.LOG_TARGET+table['q0.9']-table.threshold)
    out=[]
    for fold,valid in list(past.groupby('fold'))[1:]:
        known=past[past.resolved_at.lt(pd.Timestamp(fold))]
        a=known.assign(anchor_84=known.reference_84)
        b=valid.assign(anchor_84=valid.reference_84)
        removed=audit.losses(b,audit.send(b,rule['spec'],audit.fit(a,rule['spec'])))
        out.append(dict(fold=fold,fp_removed=removed[0],tp_removed=removed[1]))
    return groups,table,pd.DataFrame(out)


def high_regime_rates(past,test,distributions):
    rates=[]
    high=distributions[distributions.model.eq('tail_high')]
    for split,rows in [('past',past),('test',test)]:
        active=high.split.eq('test')
        distribution=high[active if split=='test' else ~active]
        merged=distribution.merge(rows[KEYS+['fno_price']],on=KEYS,validate='one_to_one')
        for item,group in [('ALL',merged),*merged.groupby('item')]:
            for required,sub in group.groupby(group.threshold.gt(0)):
                y=sub.spike_label
                rates.append(dict(split=split,item=item,needs_new_high=required,n=len(y),positives=int(y.sum()),
                    spike_rate=y.mean(),fno_ap=average_precision_score(y,sub.fno_price) if y.sum() else np.nan,
                    tail_ap=average_precision_score(y,sub.tail_probability) if y.sum() else np.nan))
    return pd.DataFrame(rates)


def paired_ap(test, base, names):
    labels=test.spike_label.to_numpy()
    scores=test[list(names)+[base]].to_numpy()
    block=((test[DATE]-test[DATE].min()).dt.days//14).to_numpy()
    indices=[np.flatnonzero(block==i) for i in np.unique(block)]
    rng=np.random.default_rng(61)
    ranks=[]
    for _ in range(700):
        sample=np.concatenate([indices[i] for i in rng.integers(len(indices),size=len(indices))])
        if labels[sample].sum():
            aps=np.array([average_precision_score(labels[sample],model[sample]) for model in scores.T])
            ranks.append(aps[:-1]-aps[-1])
    low,high=np.quantile(ranks,[.025,.975],axis=0)
    return pd.DataFrame([dict(model=name,reference=base,
        change=average_precision_score(labels,test[name])-average_precision_score(labels,test[base]),low=a,high=b)
        for name,a,b in zip(names,low,high,strict=True)])


@threadpool_limits.wrap(limits=2)
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('data','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    data=dataset(args.data)
    saved=references(audit.read_scores('past'))
    result, distributions, fits=[],[],[]
    for fold, group in saved.groupby('fold'):
        score, dist, log=predictions(data,group,pd.Timestamp(fold))
        result.append(group.merge(score,on=KEYS,validate='one_to_one'))
        distributions.append(dist.assign(split=fold))
        fits.append(log)
    past=pd.concat(result,ignore_index=True)
    if len(past)!=811 or not past.resolved_at.lt(TEST_START).all():
        raise ValueError('Past predictions changed')
    cuts=audit.model_cuts(past,(*BASE_MODELS,*MODELS))
    past_report=evaluation_metrics(past,cuts,'past')
    past_order=past_report[(past_report.item=='ALL') & past_report.model.isin(MODELS)].sort_values('ap',ascending=False)
    prechosen=past_order.iloc[0].model
    frozen_qwen,guard,candidates=prepare_guards(past)
    audit.baseline.warning.c.writejson(args.out/'protocol_before_test.json',dict(models=MODELS, features=FEATURES,
        target={'calendar_days':7,'rise':.20}, quantiles=QUANTILES.tolist(), historical_fits=fits,
        best_new_model_by_past_ap=prechosen,cutoffs=cuts,guard=guard,qwen_filter=frozen_qwen,
        data_sha=audit.baseline.warning.c.sha(args.data)))

    saved=audit.read_scores('test')
    ref=pd.read_csv(audit.ARCHIVE/'exact7_market_breadth_v02/test_predictions.csv',parse_dates=[DATE])[KEYS+['anchor_84']]
    saved=saved.merge(ref,on=KEYS,validate='one_to_one').rename(columns={'anchor_84':'reference_84'})
    scores,dist,log=predictions(data,saved,TEST_START)
    test=saved.merge(scores,on=KEYS,validate='one_to_one')
    if len(test)!=464 or test.spike_label.sum()!=68:
        raise ValueError('Held-out benchmark changed')
    test=anchor_options(past,test,frozen_qwen)
    guards,dates,removed=replay_guard(test,guard)
    actual=guards[guards.method.eq('original')][['fp','tp','detected','first_dates_kept']].to_numpy().tolist()
    if actual!=[[84,37,27,27],[84,40,20,20],[57,11,7,7]]:
        raise ValueError('An archived baseline no longer reproduces')
    report=pd.concat([past_report,evaluation_metrics(test,cuts,'test')],ignore_index=True)
    details=pd.concat([*distributions,dist.assign(split='test')],ignore_index=True)
    joint_groups,joint_cases,prior_joint=joint_guard_diagnostics(past,test,guard,dist,data)
    checks=[]
    for (split,model),group in details.groupby(['split','model']):
        checks.append(dict(split=split,model=model,n=len(group),crossing_raw=int(group.raw_crossing.sum()),
            coverage_10_to_90=float(group.realized.between(group['q0.1'],group['q0.9']).mean()),
            above_pred_90=float(group.realized.gt(group['q0.9']).mean())))
    paired=paired_ap(test,'fno_price',MODELS)
    for name,table in dict(past_predictions=past,test_predictions=test,model_metrics=report,paired_ap=paired,
        guard_candidates=candidates,guard_metrics=guards,first_alert_dates=dates,removed_alerts=removed,
        quantile_predictions=details,quantile_diagnostics=pd.DataFrame(checks),fit_cutoffs=pd.DataFrame([*fits,log]),
        joint_guard_agreement=joint_groups,joint_guard_dates=joint_cases,joint_guard_past_folds=prior_joint,
        high_regime_rates=high_regime_rates(past,test,details)).items():
        table.to_csv(args.out/f'{name}.csv',index=False,encoding='utf-8-sig')
    print('Model selected on past AP:',prechosen,flush=True)
    print(report.loc[report.item.eq('ALL'),['split','model','ap','fp','tp','brier']].to_string(index=False),flush=True)
    print(guards[['anchor','method','active','fp','tp','detected','first_dates_kept']].to_string(index=False),flush=True)


if __name__=='__main__':
    main()
