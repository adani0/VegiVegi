"""Check EWMA corroboration and price-volume protection on frozen exact-seven-day alerts."""
import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd

import window_exact7_preprocess_fno as prev
from window_external_cohort import DATE, KEYS, PRICE, VOLUME, TEST_START, read_panel


SCORES=('ewma','laplace_28_m6','stl_7')
warning=prev.warning


def market_features(panel):
    results=[]
    for _,g in panel.groupby('item'):
        x,q=g[PRICE],g[VOLUME]
        logx=np.log(x)
        high=x.shift(1).rolling(14,min_periods=14).max()
        short=logx.ewm(span=5,adjust=False).mean()
        long=logx.ewm(span=26,adjust=False).mean()
        results.append(g[KEYS].assign(price1=x.pct_change(),price3=x.pct_change(3),price7=x.pct_change(7),
            volume1=q.pct_change(),volume7_relative=q/q.shift(1).rolling(7).median()-1,
            fast_slow_ema=np.expm1(short-long),minimum_rise_above_high=1.2*x/high-1))
    return pd.concat(results,ignore_index=True)


def read(path, features):
    data=prev.prior.read_predictions(path)
    data[list(SCORES)]=data[list(SCORES)].astype('float32')
    result=data.merge(features,on=KEYS,validate='one_to_one')
    if len(result)!=len(data) or result[['price1','price3','volume1','volume7_relative']].isna().any().any():
        raise ValueError('An original evaluation date lost its market indicators')
    return result


def fit_reference(frame, template):
    known=frame.assign(anchor_70=frame.anchor_91)
    return prev.prior.learn_base(known,template)


def primary_history(frame, stl):
    parts=[]
    for fold,current in frame.groupby('fold'):
        earlier=frame[frame.resolved_at.lt(pd.Timestamp(fold))]
        rule=fit_reference(earlier,stl)
        anchor=prev.apply_second(current,current.anchor_91,rule)
        parts.append(current.assign(anchor_90=anchor))
    return pd.concat(parts,ignore_index=True)


def protect(data, definition, guards):
    family, variable, q=definition
    if family=='none':
        return pd.Series(False,index=data.index)
    if family in ('volume','volume_and_models'):
        falling=data[variable].lt(0)
        recovery=data.volume1.gt(guards.get('volume1',0.))
        if family=='volume_and_models':
            return ((falling & recovery) | data.laplace_28_m6.ge(guards.get('laplace_28_m6',np.inf)) |
                    data.stl_7.ge(guards.get('stl_7',np.inf)))
        return falling & recovery
    if family=='volume_above_typical':
        return data[variable].lt(0) & data.volume1.gt(guards.get('volume1',0.)) & data.volume7_relative.gt(0)
    if family=='models_both':
        return (data.laplace_28_m6.ge(guards.get('laplace_28_m6',np.inf)) |
                data.stl_7.ge(guards.get('stl_7',np.inf)))
    return data[variable].ge(guards.get(variable,np.inf))


def calibrate(past, spec, original):
    eligible=past[past.anchor_90]
    family, _, rank=spec['protect']
    guards={}
    if len(eligible)>=20 and rank is not None:
        if family.startswith('volume'):
            guards['volume1']=max(0.,float(eligible.volume1.quantile(rank)))
        if family in ('models_both','volume_and_models'):
            for col in ('laplace_28_m6','stl_7'):
                guards[col]=float(eligible[col].quantile(rank))
        if family=='model':
            var=spec['protect'][1]
            guards[var]=float(eligible[var].quantile(rank))
    protection=protect(past,spec['protect'],guards)
    if spec['threshold']=='frozen_ewma':
        cut=fit_reference(past,original)
    else:
        fit=past.assign(anchor_70=past.anchor_90 & ~protection)
        option=('ewma',spec['margin'],spec['threshold'],'all',None)
        cut=warning.learn_rule(fit,option)
    return dict(protect=spec['protect'],guards=guards,cut=cut)


def apply(data, fitted):
    if fitted is None:
        return data.anchor_90.copy()
    would_keep=prev.apply_second(data,data.anchor_90,fitted['cut'])
    return would_keep | (data.anchor_90 & protect(data,fitted['protect'],fitted['guards']))


def changes(data, fitted):
    denied=data.anchor_90 & ~apply(data,fitted)
    labels=data.loc[denied,'spike_label']
    return int(labels.eq(0).sum()),int(labels.eq(1).sum())


def candidates(past, ewma):
    definitions=[('none','',None)]
    definitions.extend((family,x,q) for family,x,q in product(
        ('volume','volume_above_typical'),('price1','price3'),(None,.5,.65)))
    definitions.extend(('model',x,q) for x,q in product(('laplace_28_m6','stl_7'),(.5,.6,.7)))
    definitions.extend(('models_both','',q) for q in (.5,.6,.7))
    definitions.extend(('volume_and_models','price1',q) for q in (.5,.6,.7))
    spans=[]
    for fold in sorted(past.fold.unique())[1:]:
        cut=pd.Timestamp(fold)
        spans.append((past[past.resolved_at.lt(cut)],past[past.fold.eq(fold)]))
    trial=[]
    for design,(kind,margin) in product(definitions,
            [('frozen_ewma',0.),*product(('pooled','crop'),(.0,.025,.075))]):
        spec=dict(protect=design,threshold=kind,margin=margin)
        learned=calibrate(past,spec,ewma)
        batch=changes(past,learned)
        replay=[changes(test,calibrate(train,spec,ewma)) for train,test in spans]
        trial.append(dict(spec=spec,rule=learned,fit_fp=batch[0],fit_tp=batch[1],
                          forward_fp=sum(x[0] for x in replay),forward_tp=sum(x[1] for x in replay),folds=replay))
    null=dict(spec=None,rule=None,fit_fp=0,fit_tp=0,forward_fp=0,forward_tp=0)
    simple=next(t for t in trial if t['spec']==dict(protect=('volume','price1',None),
                                                   threshold='frozen_ewma',margin=0.))
    control=next(t for t in trial if t['spec']==dict(protect=('none','',None),
                                                    threshold='frozen_ewma',margin=0.))
    def select(allowed):
        safe=[t for t in trial if allowed(t['spec']['protect'][0]) and
              t['fit_tp']==0 and t['forward_tp']==0 and t['forward_fp']>0]
        return max([null,*safe],key=lambda t:(t['forward_fp'],t['fit_fp']))
    chosen=dict(ewma_control=control,simple_price_down_volume_up=simple,
                volume_prior_selected=select(lambda name:name in ('volume','volume_above_typical')),
                model_prior_selected=select(lambda name:name in ('model','models_both')),
                combined_prior_selected=select(lambda name:name=='volume_and_models'),
                pooled_prior_selected=select(lambda name:True))
    return chosen,trial


def assess(test, chosen):
    results=[]
    dates=[]
    drops=[]
    ref=test.assign(anchor_70=test.anchor_90)
    for name,plan in [('reference_90',dict(rule=None)),*chosen.items()]:
        actions=apply(test,plan['rule'])
        summary,first=warning.metric(ref,actions)
        test['sent_'+name]=actions
        yes=test.anchor_90 & test.spike_label.eq(1)
        same=actions[test.spike_label.eq(1)].eq(yes[test.spike_label.eq(1)]).all()
        exact=first.loc[first.old_first.notna(),'new_first'].eq(first.loc[first.old_first.notna(),'old_first']).all()
        results.append(dict(method=name,same_true_dates=same,same_first_dates=exact,**summary))
        dates.append(first.assign(method=name))
        drops.append(test.loc[test.anchor_90 & ~actions,KEYS+['spike_label','spike_window']].assign(method=name))
    return pd.DataFrame(results),pd.concat(dates,ignore_index=True),pd.concat(drops,ignore_index=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('data','earlier','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    a=parser.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    protocol=json.loads((a.earlier/'protocol_before_test.json').read_text(encoding='utf-8'))['selected']
    stl,ewma=(protocol[k]['rule'] for k in ('stl_sequential','other_sequential'))
    features=market_features(read_panel(a.data))
    past=read(a.earlier/'past_predictions.csv',features)
    for spec in (stl,ewma):
        if spec!=fit_reference(past,spec):
            raise ValueError('An archived pooled baseline cutoff changed')
    if not past.resolved_at.lt(TEST_START).all() or len(past)!=811:
        raise ValueError('Historical quarter bounds have changed')
    past=primary_history(past,stl)
    selected,trials=candidates(past,ewma)
    warning.c.writejson(a.out/'protocol_before_test.json',dict(
        days=7,percent=.20,baseline=stl,legacy_ewma=ewma,selected=selected,candidates=len(trials),
        calibration_labels_through=past.resolved_at.max(),
        source_sha=warning.c.sha(a.data),past_scores_sha=warning.c.sha(a.earlier/'past_predictions.csv'),
        hypothesis='Previous retrospective July 13 case motivates a sign-based price-volume protection. Thresholds and ranked choices use earlier folds only.'))
    pd.DataFrame(trials).to_csv(a.out/'past_candidates.csv',index=False,encoding='utf-8-sig')
    test=read(a.earlier/'test_predictions.csv',features)
    anchor=prev.apply_second(test,test.anchor_91,stl)
    if not anchor.eq(test.sent_stl_sequential).all():
        raise ValueError('The archived 90-FP alert IDs have changed')
    reevaluate=prev.apply_second(test,test.anchor_91,ewma)
    if not reevaluate.eq(test.sent_other_sequential).all():
        raise ValueError('The previously archived EWMA comparison no longer reproduces')
    test['anchor_90']=anchor
    baseline,_=warning.metric(test.assign(anchor_70=anchor),anchor)
    if [baseline[k] for k in ('n','detected','early_kept','tp','fp')]!=[464,27,2,37,90]:
        raise ValueError('The fixed benchmark changed')
    diagnostic=test.loc[anchor & ~reevaluate,KEYS+['spike_label','spike_window','origin_price','endpoint_price',
        'price1','price3','price7','volume1','volume7_relative','fast_slow_ema','minimum_rise_above_high',*SCORES]].copy()
    diagnostic['realized_return_7d']=diagnostic.endpoint_price/diagnostic.origin_price-1
    result,dates,drops=assess(test,selected)
    for name,frame in [('diagnostic_dates',diagnostic),('results',result),('test_first_alerts',dates),
                       ('test_removed_alerts',drops),('test_predictions',test),('past_predictions',past)]:
        frame.to_csv(a.out/f'{name}.csv',index=False,encoding='utf-8-sig')
    print(diagnostic.to_string(index=False),flush=True)
    print(result.to_string(index=False),flush=True)
    print('Past:',{k:(v['fit_fp'],v['fit_tp'],v['forward_fp'],v['forward_tp'],v['spec']) for k,v in selected.items()},flush=True)


if __name__=='__main__':
    main()

