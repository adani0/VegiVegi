"""Confirm restored breakout alerts with causally observed momentum and market support."""
import argparse
from itertools import product
import json
from pathlib import Path

from lightgbm import LGBMClassifier
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import evaluate_exact7_regime_rescue as regime


base=regime.base
audit=regime.audit
models=regime.models
DATE,KEYS,TEST_START=regime.DATE,regime.KEYS,regime.TEST_START
REFERENCE=audit.ARCHIVE/'exact7_regime_rescue_v01'
LAST_KNOWN=pd.Timestamp('2026-06-27')
FOLDS=pd.date_range('2023-01-01','2026-04-01',freq='QS')
PRICE_COLS=('ret1','ret3','ret7','ret14','price_acceleration','weekly_mad','required_from_high',
            'price_above_median','scaled_persistence','volume_supported_trend','log_weekday_volume',
            'log_volume_28','month_sin','month_cos','crop_cabbage','crop_radish','crop_onion','crop_green_onion')
MARKET_COLS=('fraction_up_five_pct_1','breadth_3','within_3','mix_3','median_return_3','within_market_price_7d')


def build(path):
    data=regime.regime_data(path)
    persistence=np.minimum(data.ret1,data.ret3/3)
    sigma=np.maximum(.02,data.weekly_mad)
    return data.assign(trend_persistence=persistence,
        scaled_persistence=persistence/sigma,
        volume_supported_trend=persistence.clip(upper=0)+persistence.clip(lower=0)*np.exp(data.log_weekday_volume.clip(upper=0)),
        easier_target=-data.required_from_high)


def probability_fit(training,query,cutoff):
    if len(training)==0 or len(query)==0 or training.target_date.max()>=cutoff or query[DATE].min()<cutoff:
        raise ValueError('Breakout model saw a price unavailable at the prediction boundary')
    cols=list(PRICE_COLS)
    out=query.copy()
    for key,model,fields in (
        ('logistic_price',make_pipeline(SimpleImputer(strategy='median',add_indicator=True),StandardScaler(),
                                       LogisticRegression(C=.35,max_iter=1000)),cols),
        ('boosted_market',LGBMClassifier(**{**models.COMMON_LGB,'n_estimators':170}),[*cols,*MARKET_COLS]),
        ('boosted_price',LGBMClassifier(**{**models.COMMON_LGB,'n_estimators':170}),cols),
    ):
        model.fit(training[fields],training.spike20.astype(int))
        out[key]=model.predict_proba(query[fields])[:,1]
    return out


def load_history(data):
    history=data.loc[data.regime.eq('breakout')&data.target_date.le(LAST_KNOWN)&data.spike20.notna()].copy()
    if history[DATE].max()>=TEST_START:
        raise ValueError('The history contains July outcomes')
    scored=[]
    for start in FOLDS:
        through=min(start+pd.DateOffset(months=3),TEST_START)
        known=history[history.target_date.lt(start)]
        future=history[history[DATE].ge(start)&history.target_date.lt(through)]
        scored.append(probability_fit(known,future,start).assign(fold=start.strftime('%Y-%m-%d')))
    return history,pd.concat(scored,ignore_index=True)


def groups(rows,mode):
    return [('all',rows)] if mode=='pooled' else rows.groupby('item')


def fit(known,cols,mode,rank,separation):
    plans={}
    for key,group in groups(known.dropna(subset=cols),mode):
        true=group[group.spike20.eq(1)]
        other=group[group.spike20.eq(0)]
        if len(true)<3 or len(other)<10:
            continue
        threshold=other[list(cols)].quantile(rank)
        # Lower the last coordinate until every observed true case gets at least one pass.
        incomplete=true if len(cols)==1 else true[true[cols[0]].lt(threshold[cols[0]])]
        tail=cols[-1]
        if len(incomplete):
            threshold[tail]=min(threshold[tail],incomplete[tail].min())
        if separation:
            threshold[tail]-=separation*float(other[tail].quantile(.75)-other[tail].quantile(.25))
        plans[str(key)]={name:float(value) for name,value in threshold.items()}
    return plans


def should_hold(rows,spec,plan):
    blocked=pd.Series(False,index=rows.index)
    if not spec or not plan:
        return blocked
    cols,mode,*_=spec
    for key,g in groups(rows,mode):
        cutoff=plan.get(str(key))
        if cutoff:
            blocked.loc[g.index]=g[list(cols)].lt(pd.Series(cutoff)).all(axis=1)
    return blocked


def count(rows,blocked):
    y=rows.spike20.eq(1)
    return int((blocked&~y).sum()),int((blocked&y).sum())


def select(history,scored):
    families={
        'weekday_volume':(('log_weekday_volume',),('log_weekday_volume','log_volume_28')),
        'price_persistence':(('trend_persistence',),('scaled_persistence',),('volume_supported_trend',),('ret1','ret3'),
                             ('trend_persistence','easier_target')),
        'market_followthrough':(('within_3','breadth_3'),('within_3','trend_persistence'),('volume_supported_trend','within_3')),
        'conditional_probability':(('logistic_price',),('boosted_market',),('boosted_price',),
                                   ('boosted_market','log_weekday_volume'),('logistic_price','trend_persistence'))
    }
    summaries=[]
    winners={}
    for family,attempts in families.items():
        model=family=='conditional_probability'
        verified=scored if model else history
        folds=FOLDS[4:] if model else FOLDS
        trials=[(cut,verified[verified.target_date.lt(cut)],
                 scored[scored.fold.eq(cut.strftime('%Y-%m-%d'))]) for cut in folds]
        metrics=[]
        for spec in product(attempts,('pooled','crop'),(.01,.025,.05,.10,.20,.35),(0.,.025)):
            final=fit(verified,*spec)
            prior=count(verified,should_hold(verified,spec,final))
            replay=[]
            for date,known,query in trials:
                actual=count(query,should_hold(query,spec,fit(known,*spec)))
                replay.append((*actual,str(date.date())))
            metrics.append(dict(family=family,spec=spec,plan=final,fit_fp=prior[0],fit_tp=prior[1],
                 forward_fp=sum(x[0] for x in replay),forward_tp=sum(x[1] for x in replay),
                 folds_reduced=sum(x[0]>0 and x[1]==0 for x in replay),
                 replay={name:dict(fp=fp,tp=tp) for fp,tp,name in replay}))
        eligible=[x for x in metrics if x['plan'] and x['fit_tp']==x['forward_tp']==0 and x['forward_fp']>0]
        winners[family]=max(eligible,key=lambda x:(x['folds_reduced'],x['forward_fp'],x['fit_fp'])) if eligible else None
        summaries.extend(metrics)
    applicable=[r for r in winners.values() if r is not None]
    primary=max(applicable,key=lambda x:(x['folds_reduced'],x['forward_fp'],x['fit_fp']))['family'] if applicable else None
    return winners,primary,pd.DataFrame(summaries)


def test_frame(source,features,history):
    before=pd.read_csv(regime.SOURCE/'test_predictions.csv',parse_dates=[DATE,'resolved_at'],float_precision='round_trip')
    cols=['regime','ret1','ret3','ret7','price_acceleration','log_weekday_volume','log_volume_28','trend_persistence',
          'scaled_persistence','volume_supported_trend','easier_target','within_3','breadth_3','spike20']
    rows=before.merge(features[KEYS+[x for x in cols if x not in before]],on=KEYS,validate='one_to_one')
    report=pd.read_csv(source/'cases.csv',parse_dates=[DATE])
    keys=report.loc[report.regime.eq('breakout'),KEYS].assign(breakout_restored=True)
    rows=rows.merge(keys,on=KEYS,how='left',validate='one_to_one')
    rows['breakout_restored']=rows.breakout_restored.eq(True)
    rows['anchor_70']=rows.anchor_66|(rows.anchor_84&~rows.anchor_66&rows.regime.isin(regime.EXTREMES))
    removed=rows.anchor_84&~rows.anchor_66&rows.regime.eq('breakout')
    if not removed.eq(rows.breakout_restored).all() or not rows.spike_label.eq(rows.spike20).all():
        raise ValueError('Archived alert and outcome identities do not match')
    info=features.merge(keys[KEYS],on=KEYS,validate='one_to_one')
    pred=probability_fit(history,info,TEST_START)
    return rows.merge(pred[KEYS+['logistic_price','boosted_market','boosted_price']],on=KEYS,how='left',validate='one_to_one')


def replay(rows,winners):
    ref=rows.assign(anchor_70=rows.anchor_70)
    y=rows.spike_label.eq(1)
    required=rows.anchor_70&y
    targets=rows[rows.breakout_restored]
    stats,dates,actions=[],[],[]
    for method,plan in [('reference_70',None),*winners.items()]:
        excluded=should_hold(targets,plan['spec'],plan['plan']) if plan else pd.Series(False,index=targets.index)
        issued=rows.anchor_70.copy()
        issued.loc[targets.index[excluded]]=False
        numbers,first=base.METRIC(ref,issued)
        archived=first.old_first.notna()
        stats.append(dict(method=method,active=plan is not None,same_true_dates=bool(required.eq(issued&y).all()),
            first_dates_kept=int(first.loc[archived,'old_first'].eq(first.loc[archived,'new_first']).sum()),**numbers))
        dates.append(first.assign(method=method))
        actions.append(targets[KEYS].assign(method=method,held=excluded.to_numpy()))
    table=targets[KEYS+['spike_label','resolved_at','actual_return','g_percent','ret1','ret3','ret7','log_weekday_volume',
        'log_volume_28','within_3','breadth_3','trend_persistence','volume_supported_trend',
        'logistic_price','boosted_market','boosted_price']].copy()
    for label,name in [('price_1obs','ret1'),('price_3obs','ret3'),('price_7days','ret7')]:
        table[label]=np.expm1(table[name])
    table['volume_vs_same_weekday']=np.exp(table.log_weekday_volume)
    table['volume_vs_28obs']=np.exp(table.log_volume_28)
    detail=pd.concat(actions,ignore_index=True)
    table=table.merge(detail.pivot(index=KEYS,columns='method',values='held').reset_index(),on=KEYS,validate='one_to_one')
    return pd.DataFrame(stats),pd.concat(dates),table,detail


def observed_market_coverage(cases,path):
    market='도매시장코드'
    volume='거래물량_kg'
    rows=pd.read_csv(path,usecols=KEYS+[market,volume,'valid_market_price'],parse_dates=[DATE],dtype={market:str})
    rows=rows[rows.valid_market_price].merge(cases[KEYS],on=KEYS,validate='many_to_one')
    weight=rows[volume]/rows.groupby(KEYS)[volume].transform('sum')
    rows=rows.assign(weight=weight,weight_squared=weight**2)
    coverage=rows.groupby(KEYS).agg(valid_market_count=(market,'nunique'),volume=(volume,'sum'),
                                   top_market_share=('weight','max'),concentration=('weight_squared','sum')).reset_index()
    return coverage.assign(effective_markets=1/coverage.concentration)


@threadpool_limits.wrap(limits=2)
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('data','out'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--market',type=Path,help='Official market rows from the same snapshot')
    args=parser.parse_args()
    if (args.out/'comparison.csv').exists():
        raise FileExistsError('Use a different folder for an already published run')
    args.out.mkdir(parents=True,exist_ok=True)
    data=build(args.data)
    history,scored=load_history(data)
    winners,primary,choices=select(history,scored)
    audit.baseline.warning.c.writejson(args.out/'protocol_before_test.json',dict(
        target='7 calendar days and at least 20% increase',known_through=history.target_date.max(),primary=primary,
        source_sha=audit.baseline.warning.c.sha(args.data),selected=winners,
        design='Select with earlier rolling quarters only; apply exclusively to the five revived breakout alerts'))
    test=test_frame(REFERENCE,data,history)
    stats,dates,cases,actions=replay(test,winners)
    if stats.iloc[0][['n','fp','tp','detected','first_dates_kept','early_kept']].tolist()!=[464,70,37,27,27,2]:
        raise ValueError('The 70 false-alert baseline no longer matches')
    if len(cases)!=5 or cases.spike_label.sum()!=1:
        raise ValueError('The five breakout candidates changed')
    early_history=history.assign(year=history[DATE].dt.year).groupby(['year','item']).spike20.agg(n='size',true='sum').reset_index()
    files=dict(comparison=stats,first_alert_dates=dates,case_diagnostics=cases,actions=actions,
               past_candidates=choices,past_breakouts=early_history)
    if args.market:
        files['case_market_coverage']=observed_market_coverage(cases,args.market)
    for name,table in files.items():
        table.to_csv(args.out/f'{name}.csv',index=False,encoding='utf-8-sig')
    print('Primary from earlier folds:',primary,flush=True)
    print(stats[['method','active','fp','tp','detected','first_dates_kept','early_kept']].to_string(index=False),flush=True)


if __name__=='__main__':
    main()
