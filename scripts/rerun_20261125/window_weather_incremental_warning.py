"""Check whether lagged growing-region weather adds independent warning evidence."""

import argparse
from itertools import product
import json
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import window_anomaly_fixed_fpr as budget
import window_fno_tail_forecast as tail
import window_seasonal_price_decomposition as trend


DATE, KEYS, c, veto = tail.DATE, tail.KEYS, tail.c, tail.veto
AUDIT = tail.previous.audit
WEATHER_LAG = 8
SEASON = ('month_sin','month_cos')
PRICE = tuple(AUDIT.previous.CHANGES) + SEASON
EXPOSURES = ('heat7','freeze7','temperature7','rain7','rain28','heavy_rain7','dry14','soil7')
WEATHER = tuple('weather_'+name for name in EXPOSURES)
FAKE = tuple('placebo_'+name for name in EXPOSURES)
MODELS = {'season': ('lr', SEASON), 'weather_only': ('lr', SEASON+WEATHER),
          'price_lr': ('lr', PRICE), 'weather_lr': ('lr', PRICE+WEATHER), 'placebo_lr': ('lr', PRICE+FAKE),
          'price_hgb': ('hgb',PRICE), 'weather_hgb': ('hgb',PRICE+WEATHER), 'placebo_hgb': ('hgb',PRICE+FAKE)}


def formula(frame):
    heat=(frame.temperature_2m_max-30).clip(lower=0)
    cold=(-frame.temperature_2m_min).clip(lower=0)
    t=(frame.temperature_2m_max+frame.temperature_2m_min)/2
    rain=frame.precipitation_sum
    return pd.DataFrame(dict(heat7=heat.rolling(7).sum(),freeze7=cold.rolling(7).sum(),temperature7=t.rolling(7).mean(),
        rain7=np.log1p(rain.rolling(7).sum()),rain28=np.log1p(rain.rolling(28).sum()),
        heavy_rain7=rain.ge(30).rolling(7).sum(),dry14=rain.lt(1).rolling(14).sum(),
        soil7=frame.soil_moisture_0_to_7cm_mean.rolling(7).mean()),index=frame.index)


def days_of_year(series):
    return pd.to_datetime('2000-'+series.dt.strftime('%m-%d')).dt.dayofyear.to_numpy()


def features(weather,mapping):
    history=[]
    for region,frame in weather.groupby('region'):
        ordered=frame.sort_values('date').reset_index(drop=True)
        measure=formula(ordered)
        early=ordered.date.lt('2024-01-01')
        train_days=days_of_year(ordered.loc[early,'date'])
        partial=measure.loc[early]
        typical,scale=[],[]
        for doy in range(1,367):
            gap=np.abs(train_days-doy)
            tracked=partial.loc[np.minimum(gap,366-gap)<=14]
            typical.append(tracked.median())
            scale.append((tracked.quantile(.75)-tracked.quantile(.25)).clip(lower=.05))
        index=days_of_year(ordered.date)-1
        current=((measure.to_numpy()-np.stack(typical)[index])/np.stack(scale)[index]).clip(-6,6)
        history.append(pd.DataFrame(current,columns=WEATHER).assign(region=region,weather_date=ordered.date))
    series=pd.concat(history,ignore_index=True)
    crops=[]
    for item,regions in mapping.items():
        table=series[series.region.isin(regions)].groupby('weather_date')[list(WEATHER)].mean().reset_index().assign(item=item)
        real=table.assign(**{DATE: table.weather_date+pd.Timedelta(days=WEATHER_LAG)})
        fake=table.rename(columns=dict(zip(WEATHER,FAKE,strict=True))).assign(**{
            DATE:table.weather_date+pd.Timedelta(days=WEATHER_LAG+364)})
        crops.append(real.merge(fake[KEYS+list(FAKE)],on=KEYS,how='left',validate='one_to_one'))
    return pd.concat(crops,ignore_index=True)


def frame(raw,weather):
    state=trend.known_windows(raw)
    merged=state.merge(weather,on=KEYS,how='left',validate='one_to_one')
    if not merged.weather_date.eq(merged[DATE]-pd.Timedelta(days=WEATHER_LAG)).all():
        raise ValueError('The as-of weather date could not be established')
    return merged


def learner(name):
    if name=='lr':
        return make_pipeline(SimpleImputer(strategy='median',add_indicator=True),StandardScaler(),
                             LogisticRegression(C=.075,max_iter=1200))
    return make_pipeline(SimpleImputer(strategy='median'),HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=7,
                         min_samples_leaf=20,l2_regularization=3.,random_state=c.SEED))


def score(history,current,origins,cut):
    hist=history[history.end_of_window.lt(cut) & history.observed_future_return.notna()]
    data=origins[KEYS].merge(current,on=KEYS,validate='one_to_one')
    if len(data)!=len(origins) or hist.end_of_window.max()>=data[DATE].min():
        raise ValueError('One of the label windows was not closed before training')
    result=[]
    for item,issue in data.groupby('item'):
        past=hist[hist.item.eq(item)]
        y=past.observed_future_return.ge(np.log(1.2))
        estimated=issue[KEYS].copy()
        for name,(model,cols) in MODELS.items():
            ls=list(cols)
            fit=learner(model).fit(past[ls],y)
            estimated[name]=fit.predict_proba(issue[ls])[:,1]
        result.append(estimated)
    output=origins.merge(pd.concat(result,ignore_index=True),on=KEYS,validate='one_to_one')
    output['increment_lr']=output.weather_lr-output.price_lr
    output['increment_hgb']=output.weather_hgb-output.price_hgb
    print(f'{cut.date()}: {len(hist)} resolved origins; {len(output)} evaluated',flush=True)
    return output


def base_70(data,archive,split):
    if split=='test':
        return data.assign(anchor_70=data.sent_past_fit)
    saved=json.loads((archive/'protocol_before_test.json').read_text(encoding='utf-8'))['gates']['past_fit']['spec']
    old=AUDIT.previous.issue(data.assign(anchor_74=data.anchor_72),saved)
    return data.assign(anchor_70=old)


def random_check(test):
    signed=test[test.anchor_72].copy()
    removed=signed[~signed.anchor_70].copy()
    if len(removed)!=2 or not removed.spike_label.eq(0).all():
        raise ValueError('The two deleted date keys from the earlier experiment do not match')
    for rows in (signed,removed):
        rows['quarter']=rows[DATE].dt.to_period('Q').astype(str)
    total=len(signed)
    false=int(signed.spike_label.eq(0).sum())
    number=len(removed)
    values=[]
    p=1.
    for (item,quarter),g in removed.groupby(['item','quarter']):
        band=signed[signed.item.eq(item)&signed.quarter.eq(quarter)]
        neg=int(band.spike_label.eq(0).sum())
        value=comb(neg,len(g))/comb(len(band),len(g))
        p*=value
        values.append(dict(item=item,quarter=quarter,n=len(band),false=neg,removed=len(g),probability=value))
    return dict(n=total,false=false,removed=number,all_false_uniform=comb(false,number)/comb(total,number),
                all_false_matching_crop_and_quarter=p,strata=values)


def metric(rows,flag):
    return AUDIT.audit(rows.assign(anchor_73=rows.anchor_70),flag)


def learn_rule(rows,opt):
    if opt is None:
        return None
    col,margin,mode,scope,required_drop=opt
    eligible=rows.anchor_70 & (True if scope=='all' else ~rows[veto.BASE])
    if required_drop is not None:
        eligible &= rows[f'increment_{col.split("_")[-1]}'].lt(-required_drop)
    fixed=AUDIT.previous.cutoff_table(rows.assign(anchor_74=eligible),col,mode,margin=margin,scope='all')
    return dict(score=col,margin=margin,mode=mode,scope=scope,required_drop=required_drop,cuts=fixed)


def decide(rows,rule):
    if rule is None:
        return rows.anchor_70.copy()
    sent=AUDIT.previous.issue(rows.assign(anchor_74=rows.anchor_70),rule)
    minimum=rule['required_drop']
    if minimum is not None:
        sent |= rows.anchor_70 & ~rows['increment_'+rule['score'].split('_')[-1]].lt(-minimum)
    return sent


def removals(rows,rule):
    y=rows.loc[rows.anchor_70 & ~decide(rows,rule),'spike_label']
    return int(y.eq(0).sum()),int(y.eq(1).sum())


def select(past):
    opts=[None,*[(col,m,group,scope,d) for col,m,group,scope in product(
        ('price_lr','price_hgb','weather_lr','weather_hgb','weather_only'),(.0,.025,.075),('pooled','crop'),('all','additional'))
        for d in ((None,.05) if col in ('weather_lr','weather_hgb') else (None,))]]
    records=[]
    folds=sorted(past.fold.unique())[1:]
    for i,opt in enumerate(opts):
        rule=learn_rule(past,opt)
        fp,tp=removals(past,rule)
        if tp:
            raise ValueError('A rule dropped a true warning in its calibration')
        replay=[removals(past[past.fold.eq(fold)],learn_rule(past[past.future_date.lt(fold)],opt)) for fold in folds]
        source='anchor' if opt is None else ('price' if opt[0].startswith('price') else 'weather')
        records.append(dict(index=i,arm=source,spec=rule,fit_fp=fp,fit_tp=tp,forward_fp=sum(x[0] for x in replay),
                            forward_tp=sum(x[1] for x in replay)))
    best={}
    for arm in ('price','weather'):
        base=[x for x in records if x['arm'] in (arm,'anchor')]
        best[arm+'_past_fit']=max(base,key=lambda x:(x['fit_fp'],-x['forward_tp'],-x['index']))
    best['forward_protected']=max([x for x in records if x['forward_tp']==0],
                                 key=lambda x:(x['forward_fp'],x['fit_fp'],-x['index']))
    return best,pd.DataFrame(records)


def thresholds(past):
    return [dict(model=col,cut=budget.cutoff(past.loc[past.spike_label.eq(0),col].to_numpy(),.10)[0],
                 past_ap=average_precision_score(past.spike_label,past[col])) for col in MODELS]


@threadpool_limits.wrap(limits=2)
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('data','weather','mapping','archive','out'):
        parser.add_argument('--'+key,type=Path,required=True)
    a=parser.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    mapping=json.loads(a.mapping.read_text(encoding='utf-8'))['item_regions']
    raw=tail.read(a.data)
    weather=features(pd.read_csv(a.weather,parse_dates=['date']),mapping)
    earlier=frame(raw[raw[DATE].lt(veto.START)],weather)
    known=base_70(tail.read(a.archive/'past_predictions.csv',('future_date',)),a.archive,'past')
    if [int((known.anchor_70&known.spike_label.eq(y)).sum()) for y in (0,1)] != [115,68]:
        raise ValueError('The base of 70 false warnings was not reproduced on historical folds')
    past=pd.concat([score(earlier,earlier,rows,pd.Timestamp(fold)) for fold,rows in known.groupby('fold')],ignore_index=True)
    rules,scans=select(past)
    levels=thresholds(past)
    scans.to_csv(a.out/'past_warning_rules.csv',index=False)
    past.to_csv(a.out/'past_predictions.csv',index=False)
    c.writejson(a.out/'protocol_before_test.json',dict(lag_days=WEATHER_LAG,days=[5,9],spike=.20,selection=rules,
        operating_points=levels,latest_calibration_label=past.future_date.max(),input_weather_sha=c.sha(a.weather),script_sha=c.sha(Path(__file__))))
    future=base_70(tail.read(a.archive/'test_predictions.csv'),a.archive,'test')
    result=score(earlier,frame(raw[raw[DATE].le(future[DATE].max())],weather),future,veto.START)
    initial,_=metric(result,result.anchor_70)
    if [initial[k] for k in ('n','fp','tp','detected','early')]!=[476,70,72,36,6]:
        raise ValueError('The test baseline did not reproduce')
    diag=random_check(result)
    c.writejson(a.out/'random_baseline.json',diag)
    all_scores=[]
    y=result.spike_label.eq(1)
    for rule in levels:
        sent=result[rule['model']].ge(rule['cut'])
        all_scores.append(dict(**rule,test_ap=average_precision_score(y,result[rule['model']]),tp=int((y&sent).sum()),
                               fp=int((~y&sent).sum())))
    model_table=pd.DataFrame(all_scores)
    model_table.to_csv(a.out/'test_20pct_forecasters.csv',index=False)
    records=[dict(method='reference_70',**initial)]
    times=[]
    for name,rule in rules.items():
        sent=decide(result,rule['spec'])
        counts,first=metric(result,sent)
        records.append(dict(method=name,past_false_removed=rule['fit_fp'],past_forward_tp_lost=rule['forward_tp'],**counts))
        times.append(first.assign(method=name))
        result[f'alert_{name}']=sent
    outcomes=pd.DataFrame(records)
    outcomes.to_csv(a.out/'test_alarm_filter.csv',index=False)
    pd.concat(times,ignore_index=True).to_csv(a.out/'test_first_alerts.csv',index=False)
    result.to_csv(a.out/'test_predictions.csv',index=False)
    print(json.dumps(diag,ensure_ascii=False),flush=True)
    print(model_table[['model','past_ap','test_ap','tp','fp']].to_string(index=False),flush=True)
    print(outcomes.to_string(index=False),flush=True)


if __name__=='__main__':
    main()
