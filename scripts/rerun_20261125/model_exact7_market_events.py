"""Model exact-day spike risk with observed wholesale-market and calendar events."""
import argparse
from itertools import product
import json
from pathlib import Path

from catboost import CatBoostClassifier
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import evaluate_exact7_breakout_confirmation as breakout


base,models,audit=breakout.base,breakout.models,breakout.audit
DATE,KEYS,TEST_START=breakout.DATE,breakout.KEYS,breakout.TEST_START
MARKET='도매시장코드'
Q='거래물량_kg'
AMOUNT='거래금액_원'
P='가격_원kg'
FROZEN=audit.ARCHIVE/'exact7_breakout_confirmation_v01'
VOLUME_BUDGET=.10
FESTIVALS={
    'seollal':('2018-02-16','2019-02-05','2020-01-25','2021-02-12','2022-02-01','2023-01-22',
               '2024-02-10','2025-01-29','2026-02-17'),
    'chuseok':('2018-09-24','2019-09-13','2020-10-01','2021-09-21','2022-09-10','2023-09-29',
               '2024-09-17','2025-10-06','2026-09-25')}
COVERAGE=('active_markets','single_market','log_effective_markets','top_market_share','market_count_ratio',
          'expected_weight_covered','market_quality','signed_amount_ratio','wide_price_gap','after_trade_gap')
BASKET=('reported_vs_basket','basket_price_1','basket_price_3','basket_priced_share')
CALENDAR=tuple(f'{event}_{key}' for event in FESTIVALS for key in ('before','after','on','target_holiday'))
GROUPS={'base':models.FEATURES,'market':(*models.FEATURES,*COVERAGE),
        'calendar':(*models.FEATURES,*CALENDAR),'events':(*models.FEATURES,*COVERAGE,*CALENDAR),
        'basket':(*models.FEATURES,*COVERAGE,*BASKET),'events_basket':(*models.FEATURES,*COVERAGE,*CALENDAR,*BASKET)}
MODELS=tuple(f'{kind}_{group}' for kind,group in product(('lr','cat'),GROUPS))+('coverage_shrinkage',)


def calendar_features(rows):
    dates=rows[DATE].to_numpy(dtype='datetime64[D]')
    for name,days in FESTIVALS.items():
        anchor=np.array(days,dtype='datetime64[D]')
        gaps=(dates[:,None]-anchor[None,:]).astype(int)
        rows[name+'_before']=((gaps>=-7)&(gaps<=-2)).any(axis=1).astype(float)
        rows[name+'_after']=((gaps>=2)&(gaps<=7)).any(axis=1).astype(float)
        rows[name+'_on']=(np.abs(gaps)<=1).any(axis=1).astype(float)
        rows[name+'_target_holiday']=(np.abs(gaps+7)<=1).any(axis=1).astype(float)
    return rows


def basket_price(good,dates,matched,weights):
    """Use available market prices and the latest known quote, keeping its calendar age."""
    live=good.pivot(index=DATE,columns=MARKET,values=P).reindex(index=dates,columns=weights.columns).where(matched,axis=0)
    asof=pd.DataFrame(np.broadcast_to(dates.to_numpy()[:,None],live.shape),index=dates,columns=live.columns)
    elapsed=asof-asof.where(live.notna()).ffill()
    price=live.ffill().where(elapsed.le(pd.Timedelta(days=7)))
    used=weights.where(price.notna())
    available=used.sum(axis=1,min_count=1)
    fraction=available/weights.sum(axis=1,min_count=1)
    total=(price*used).sum(axis=1,min_count=1)
    reference=total.div(available.where(available.gt(0))).where(fraction.ge(.8)&matched)
    return reference,fraction.where(matched)


def origin_events(keys,market,reconciliation):
    trades=pd.read_csv(market,usecols=KEYS+[Q,AMOUNT,P,MARKET,'valid_market_price'],parse_dates=[DATE],dtype={MARKET:str})
    totals=pd.read_csv(reconciliation,usecols=KEYS+['exact_national_totals'],parse_dates=[DATE])
    if trades.duplicated(KEYS+[MARKET]).any() or totals.duplicated(KEYS).any():
        raise ValueError('Duplicate daily market keys')
    source=keys.merge(totals,on=KEYS,how='left',validate='one_to_one')
    outputs=[]
    for item,national in source.groupby('item'):
        g=trades[trades.item.eq(item)]
        okay=g.valid_market_price & g[Q].gt(0) & g[AMOUNT].gt(0)
        good=g[okay].pivot(index=DATE,columns=MARKET,values=Q)
        dates=pd.DatetimeIndex(national[DATE].sort_values())
        matched=national.set_index(DATE).exact_national_totals.reindex(dates).eq(True)
        quantity=good.reindex(dates).fillna(0.).where(matched,axis=0)
        active=quantity.gt(0)&quantity.notna()
        shares=quantity.div(quantity.sum(axis=1,min_count=1),axis=0)
        expected_shares=shares.groupby(dates.dayofweek).transform(lambda s:s.shift(1).rolling(8,min_periods=4).mean())
        expected_total=expected_shares.sum(axis=1,min_count=1)
        weight_covered=expected_shares.where(active,0.).sum(axis=1,min_count=1).div(expected_total).clip(0,1)
        n=active.sum(axis=1).where(matched)
        typical=n.groupby(dates.dayofweek).transform(lambda s:s.shift(1).rolling(8,min_periods=4).median())
        count_ratio=n.div(typical.replace(0,np.nan))
        eff=1/shares.pow(2).sum(axis=1,min_count=1)
        risk_weight=pd.concat([count_ratio.clip(upper=1.),weight_covered],axis=1).min(axis=1,skipna=False)
        amount=g[AMOUNT].abs().groupby(g[DATE]).sum()
        signed=g.loc[~okay].assign(invalid_abs=g.loc[~okay,AMOUNT].abs()).groupby(DATE).invalid_abs.sum()
        signed_ratio=signed.reindex(dates,fill_value=0).div(amount.reindex(dates)).where(matched)
        local_price=g.loc[okay].groupby(DATE)[P].median().reindex(dates)
        all_amount=g.groupby(DATE)[AMOUNT].sum().reindex(dates)
        all_qty=g.groupby(DATE)[Q].sum().reindex(dates)
        wide_gap=np.abs(np.log((all_amount/all_qty).where(matched)/local_price))
        fixed,priced=basket_price(g[okay],dates,matched,expected_shares)
        fixed_log=np.log(fixed)
        reported_vs=np.log((all_amount/all_qty).where(matched))-fixed_log
        gap=dates.to_series().diff().dt.days
        outputs.append(pd.DataFrame({DATE:dates,'item':item,'active_markets':n.to_numpy(),
            'single_market':n.eq(1).astype(float).where(matched).to_numpy(),'log_effective_markets':np.log(eff).to_numpy(),
            'top_market_share':shares.max(axis=1).to_numpy(),'market_count_ratio':count_ratio.to_numpy(),
            'expected_weight_covered':weight_covered.where(matched).to_numpy(),'market_quality':risk_weight.where(matched).to_numpy(),
            'signed_amount_ratio':signed_ratio.to_numpy(),'wide_price_gap':wide_gap.to_numpy(),
            'reported_vs_basket':reported_vs.to_numpy(),'basket_price_1':fixed_log.diff().to_numpy(),
            'basket_price_3':fixed_log.diff(3).to_numpy(),'basket_priced_share':priced.to_numpy(),
            'after_trade_gap':gap.ge(3).astype(float).where(gap.notna()).to_numpy()}))
    return calendar_features(pd.concat(outputs,ignore_index=True))


def data_panel(args):
    data=breakout.build(args.data)
    events=origin_events(data[KEYS],args.market,args.audit)
    data=data.merge(events,on=KEYS,validate='one_to_one')
    if len(data)!=len(events):
        raise ValueError('The market-event dates changed')
    data['festival_cycle']=data[list(CALENDAR)].max(axis=1).eq(1)
    return data


def read_archive(folder,data,old_plan=None):
    frame=pd.read_csv(breakout.regime.SOURCE/f'{folder}_predictions.csv',parse_dates=[DATE,'resolved_at'],float_precision='round_trip')
    additions=[x for x in [*COVERAGE,*BASKET,*CALENDAR,'festival_cycle','regime','spike20','target_date','required_from_high',
        'log_weekday_volume','log_volume_28'] if x not in frame]
    rows=frame.merge(data[KEYS+additions],on=KEYS,validate='one_to_one')
    if not rows.spike_label.eq(rows.spike20).all() or not rows.resolved_at.eq(rows.target_date).all():
        raise ValueError('An archived forecast label differs from the official target')
    reopened=rows.anchor_84&~rows.anchor_66
    rows['revived_breakout']=reopened&rows.regime.eq('breakout')
    start=rows.anchor_66|(reopened&rows.regime.isin(breakout.regime.EXTREMES))
    denied=pd.Series(False,index=rows.index)
    if folder=='test':
        denied=breakout.should_hold(rows,old_plan['spec'],old_plan['plan'])
    else:
        for fold,b in rows.groupby('fold'):
            known=data[data.target_date.lt(pd.Timestamp(fold))&data.spike20.notna()&data.regime.eq('breakout')]
            plan=breakout.fit(known,*old_plan['spec'])
            denied.loc[b.index]=breakout.should_hold(b,old_plan['spec'],plan)
    return rows.assign(anchor_69=start&~(rows.revived_breakout&denied))


def forecast(data,origins,cutoff):
    training=data[data.target_date.lt(cutoff)&data.spike20.notna()]
    query=origins.merge(data,on=KEYS,validate='one_to_one')
    if len(query)!=len(origins) or training.target_date.max()>=query[DATE].min():
        raise ValueError('An outcome unavailable at issue time was used')
    parts=query[KEYS].copy()
    for kind,group in product(('lr','cat'),GROUPS):
        columns=list(GROUPS[group])
        if kind=='lr':
            estimator=make_pipeline(SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True),
                                    StandardScaler(),LogisticRegression(C=.25,max_iter=800))
        else:
            estimator=CatBoostClassifier(iterations=285,depth=5,learning_rate=.05,l2_leaf_reg=5,thread_count=2,
                                         random_seed=61,allow_writing_files=False,verbose=False)
        estimator.fit(training[columns],training.spike20.astype(int))
        parts[f'{kind}_{group}']=estimator.predict_proba(query[columns])[:,1]
    season=training.assign(month=training[DATE].dt.month).groupby(['item','month']).spike20.agg(['sum','count'])
    rates=training.groupby('item').spike20.mean()
    typical={}
    for (item,month),v in season.iterrows():
        typical[(item,month)]=(v['sum']+40*rates[item])/(v['count']+40)
    prior=np.array([typical.get((item,date.month),rates[item]) for item,date in query[KEYS].itertuples(index=False,name=None)])
    coverage=query.market_quality.fillna(1).clip(0,1).to_numpy()
    parts['coverage_shrinkage']=coverage*parts.cat_base+(1-coverage)*prior
    return parts


def calibrate(past):
    families={'baseline_risk':(('cat_base',),('lr_base',)),
              'market_events':(('cat_market',),('lr_market',),('market_quality','cat_market')),
              'festival_events':(('cat_calendar',),('lr_calendar',)),
              'all_events':(('cat_events',),('lr_events',),('market_quality','cat_events')),
              'fixed_basket':(('cat_basket',),('lr_basket',),('cat_events_basket',),('market_quality','cat_basket')),
              'coverage_weighted':(('coverage_shrinkage',),('coverage_shrinkage','cat_market'))}
    selected={}
    records=[]
    def scoped(rows,where):
        active=rows.anchor_69 if where=='all_69' else (rows.anchor_69&rows.revived_breakout)
        return rows.assign(anchor_84=active)
    for scope in ('all_69','revived_breakout'):
        for family,options in families.items():
            fits=[]
            history=scoped(past,scope)
            windows=[(name,history[history.resolved_at.lt(pd.Timestamp(name))],query)
                      for name,query in list(history.groupby('fold'))[1:]]
            for fields,mode,rank in product(options,('pooled','crop'),(.15,.30,.45,.60)):
                plan=base.fit_scalar(history,fields,mode,rank)
                here=audit.losses(history,base.scalar_sent(history,fields,mode,plan))
                forward=[audit.losses(query,base.scalar_sent(query,fields,mode,base.fit_scalar(known,fields,mode,rank)))
                         for _,known,query in windows]
                fits.append(dict(scope=scope,family=family,cols=fields,mode=mode,rank=rank,plan=plan,
                    in_fp=here[0],in_tp=here[1],forward_fp=sum(x[0] for x in forward),
                    forward_tp=sum(x[1] for x in forward),folds_reduced=sum(a>0 and b==0 for a,b in forward)))
            safe=[r for r in fits if r['in_tp']==r['forward_tp']==0 and r['forward_fp']>0]
            selected[scope+'_'+family]=max(safe,key=lambda r:(r['folds_reduced'],r['forward_fp'],r['in_fp'])) if safe else None
            records.extend(fits)
    return selected,pd.DataFrame(records)


def metrics(past,test,cuts):
    tables=[]
    for split,rows in [('past',past),('test',test)]:
        for key,mask in [('all',rows[DATE].notna()),('one_market',rows.single_market.eq(1)),
                        ('market_gap',rows.expected_weight_covered.lt(.5)),('festival_cycle',rows.festival_cycle)]:
            actual=rows[mask]
            y=actual.spike_label.eq(1)
            for model in MODELS:
                score=actual[model]
                send=score.ge(actual.item.map(cuts[model]))
                tables.append(dict(split=split,group=key,model=model,n=len(y),events=int(y.sum()),
                    ap=average_precision_score(y,score) if y.any() else np.nan,
                    brier=brier_score_loss(y,score) if len(y) else np.nan,
                    tp=int((send&y).sum()),fp=int((send&~y).sum())))
    return pd.DataFrame(tables)


def gates(test,plans):
    ref=test.assign(anchor_70=test.anchor_69)
    original=test.anchor_69&test.spike_label.eq(1)
    output,dates,cases=[],[],[]
    for method,rule in [('reference_69',None),*plans.items()]:
        issue=test.anchor_69.copy()
        if rule:
            eligible=issue if rule['scope']=='all_69' else issue&test.revived_breakout
            blocked=eligible & ~base.scalar_sent(test.assign(anchor_84=eligible),rule['cols'],rule['mode'],rule['plan'])
            issue&=~blocked
        stat,time=base.METRIC(ref,issue)
        previous=time.old_first.notna()
        output.append(dict(method=method,active=rule is not None,exact_true_dates=bool(original.eq(issue&test.spike_label.eq(1)).all()),
            first_dates_kept=int(time.loc[previous,'old_first'].eq(time.loc[previous,'new_first']).sum()),**stat))
        dates.append(time.assign(method=method))
        cases.append(test.loc[test.anchor_69&~issue,KEYS+['spike_label','active_markets','market_quality','festival_cycle',
            'cat_base','cat_events']].assign(method=method))
    return pd.DataFrame(output),pd.concat(dates),pd.concat(cases)


@threadpool_limits.wrap(limits=2)
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for field in ('data','market','audit','out'):
        p.add_argument('--'+field,type=Path,required=True)
    args=p.parse_args()
    if (args.out/'comparison.csv').exists():
        raise FileExistsError('Use a new folder for a completed experiment')
    args.out.mkdir(parents=True,exist_ok=True)
    data=data_panel(args)
    old=json.loads((FROZEN/'protocol_before_test.json').read_text(encoding='utf-8'))['selected']['weekday_volume']
    raw=read_archive('past',data,old)
    if len(raw)!=811 or not raw.resolved_at.lt(TEST_START).all():
        raise ValueError('Historical origins changed')
    past=pd.concat([g.merge(forecast(data,g[KEYS],pd.Timestamp(fold)),on=KEYS,validate='one_to_one')
                    for fold,g in raw.groupby('fold')],ignore_index=True)
    cuts=audit.model_cuts(past,MODELS)
    plans,candidates=calibrate(past)
    audit.baseline.warning.c.writejson(args.out/'protocol_before_test.json',dict(
        known_through=past.resolved_at.max(),target='exactly seven calendar days and at least 20%',
        features=GROUPS,calendar=FESTIVALS,reference_69=old,calibration_fpr=VOLUME_BUDGET,thresholds=cuts,guard=plans,
        input_sha={str(x.name):audit.baseline.warning.c.sha(x) for x in [args.data,args.market,args.audit]}))
    raw=read_archive('test',data,old)
    test=raw.merge(forecast(data,raw[KEYS],TEST_START),on=KEYS,validate='one_to_one')
    result,first,removed=gates(test,plans)
    if result.iloc[0][['n','fp','tp','detected','first_dates_kept','early_kept']].tolist()!=[464,69,37,27,27,2]:
        raise ValueError('The frozen 69 false-alert benchmark changed')
    comparison=metrics(past,test,cuts)
    composition=[]
    broad=data[data.target_date.lt(TEST_START)&data.spike20.notna()].assign(spike_label=lambda d:d.spike20)
    for split,group in [('historical_full',broad),('past',past),('test',test)]:
        for key,mask in [('single_market',group.single_market.eq(1)),('market_gap',group.expected_weight_covered.lt(.5)),
            ('after_trade_gap',group.after_trade_gap.eq(1)),('festival_cycle',group.festival_cycle)]:
            y=group.loc[mask,'spike_label']
            composition.append(dict(split=split,event=key,n=len(y),positives=int(y.sum())))
    ablations=pd.concat([models.paired_ap(test,kind+'_base',[f'{kind}_{name}' for name in GROUPS if name!='base'])
                        for kind in ('lr','cat')],ignore_index=True)
    for name,table in dict(comparison=result,model_metrics=comparison,first_alert_dates=first,removed_alerts=removed,
        event_counts=pd.DataFrame(composition),past_candidates=candidates,paired_ap=ablations,
        event_features=data[KEYS+list(COVERAGE)+list(BASKET)+list(CALENDAR)],past_predictions=past,test_predictions=test).items():
        table.to_csv(args.out/f'{name}.csv',index=False,encoding='utf-8-sig')
    print(comparison.query("group=='all'").to_string(index=False),flush=True)
    print(result[['method','active','fp','tp','detected','first_dates_kept','early_kept']].to_string(index=False),flush=True)


if __name__=='__main__':
    main()
