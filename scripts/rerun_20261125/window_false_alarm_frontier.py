"""Select a monotone warning-veto region that avoids historical true alerts."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd

import window_fno_tail_forecast as tail


METHOD = tail.previous.audit
DATE, KEYS, veto, c = tail.DATE, tail.KEYS, tail.veto, tail.c
SINGLE = tuple((col,) for col in ('fno_14_spike','fno_28_spike','fno_14_anomaly','fno_28_anomaly',
                                  'cnn_28_spike','cnn_28_anomaly','fno_anomaly','fno_spike'))
PAIRS = (('fno_14_spike','fno_14_anomaly'),('fno_28_spike','fno_28_anomaly'),('cnn_28_spike','cnn_28_anomaly'),
         ('fno_14_spike','fno_28_spike'),('fno_28_spike','cnn_28_spike'),('fno_28_spike','direct_lr'),
         ('fno_28_anomaly','direct_lr'),('fno_anomaly','fno_spike'),('fno_spike','cnn_spike'),
         ('fno_28_spike','joint_price_volume_lr'))
OPTIONS = list(product((*SINGLE,*PAIRS),('crop','pooled'),(.0,.05,.10),('all','additional'),(None,.15)))


def audit(rows, flags):
    return METHOD.audit(rows.assign(anchor_73=rows.anchor_72), flags)


def rankify(raw, ordered):
    return np.column_stack([(.5*(np.searchsorted(col, raw[:,i], side='left')+
                                np.searchsorted(col, raw[:,i], side='right')))/len(col) for i,col in enumerate(ordered)])


def cache(past, targets, fields, mode, scope):
    active = past.anchor_72 & (True if scope == 'all' else ~past[veto.BASE])
    eligible = targets.anchor_72 & (True if scope == 'all' else ~targets[veto.BASE])
    known = past[active].dropna(subset=list(fields))
    tested = targets[eligible].dropna(subset=list(fields))
    historical = {item: group for item, group in known.groupby('item')} if mode == 'crop' else {'all': known}
    groups = tested.groupby('item') if mode == 'crop' else [('all',tested)]
    margin = pd.Series(np.nan,index=targets.index)
    proximity = margin.copy()
    for key, query in groups:
        if key not in historical or query.empty:
            continue
        ref = historical[key]
        positives = ref[ref.spike_label.eq(1)]
        negatives = ref[ref.spike_label.eq(0)]
        if len(positives) < 5 or len(negatives) < 5:
            continue
        ordered = [np.sort(ref[field].to_numpy()) for field in fields]
        x = rankify(query[list(fields)].to_numpy(),ordered)
        y = rankify(positives[list(fields)].to_numpy(),ordered)
        false = rankify(negatives[list(fields)].to_numpy(),ordered)
        # For dominance by any prior true alert, every coordinate would need to be at or below x.
        margin.loc[query.index] = (y[None,:,:]-x[:,None,:]).max(axis=-1).min(axis=1)
        d = abs(false[None,:,:]-x[:,None,:]).max(axis=-1)
        # Exclude the same archived warning from its own support during calibration.
        same = (query.item.to_numpy()[:,None] == negatives.item.to_numpy()[None,:]) & (
            query[DATE].to_numpy()[:,None] == negatives[DATE].to_numpy()[None,:])
        d[same] = np.inf
        proximity.loc[query.index] = d.min(axis=1)
    return margin,proximity


def apply(rows, opt, margin=None, proximity=None):
    if opt is None:
        return rows.anchor_72.copy()
    _,_,buffer,_,near = opt
    removed = margin.gt(buffer) & (True if near is None else proximity.le(near))
    return rows.anchor_72 & ~removed


def removals(rows, opt, values):
    sent = apply(rows,opt,*values)
    y = rows.loc[rows.anchor_72 & ~sent,'spike_label']
    return int(y.eq(0).sum()),int(y.eq(1).sum())


def train(past):
    folds = sorted(past.fold.unique())
    regimes = [('fit',past,past)] + [(label,past[past.future_date.lt(label)],past[past.fold.eq(label)]) for label in folds[1:]]
    precomputed = {}
    results = [dict(i=0,option=None,fit_fp=0,fit_tp=0,forward_fp=0,forward_tp=0,successful_folds=0,dimensions=0)]
    for i,opt in enumerate(OPTIONS,1):
        fields,mode,_,scope,_ = opt
        trials=[]
        for name,known,target in regimes:
            key = (name,fields,mode,scope)
            if key not in precomputed:
                precomputed[key] = cache(known,target,fields,mode,scope)
            trials.append(removals(target,opt,precomputed[key]))
        fit,forward = trials[0],trials[1:]
        if fit[1] != 0:
            raise ValueError('A Pareto veto removed one of its own reference true alarms')
        results.append(dict(i=i,option=opt,fit_fp=fit[0],fit_tp=fit[1],forward_fp=sum(x[0] for x in forward),
                            forward_tp=sum(x[1] for x in forward),successful_folds=sum(x[0]>0 and x[1]==0 for x in forward),
                            dimensions=len(fields)))
    output = pd.DataFrame(results)
    proposed = {}
    for family, selection in [('single_score_fit', [r for r in results if r['dimensions'] in (0,1)]),
        ('two_score_frontier_fit', [r for r in results if r['dimensions'] in (0,2)]),
        ('no_past_forward_losses', [r for r in results if r['forward_tp']==0])]:
        key = (lambda r: (r['forward_fp'],r['successful_folds'],r['fit_fp'],-r['i'])) if family == 'no_past_forward_losses' else (
            lambda r: (r['fit_fp'],-r['forward_tp'],r['forward_fp'],-r['i']))
        proposed[family] = max(selection,key=key)
    return proposed,output


def original_overlap(rows, previous):
    observed = rows[rows.anchor_73]
    if not observed.alert_cnn.eq(observed.alert_fno).all():
        raise ValueError('The original two neural filters did not agree on action dates')
    example = observed[~observed.alert_fno]
    config = json.loads((previous/'protocol_before_test.json').read_text(encoding='utf-8'))['historical_only']
    details = []
    for model in ('cnn','fno'):
        key = config[model]['spec']
        for _, item in example.iterrows():
            details.append(dict(model=model,item=item['item'],date=item[DATE],score=float(item[key['score']]),
                                cutoff=key['cuts'][item['item']],outcome=int(item.spike_label)))
    return dict(anchors=len(observed), identical_actions=True, vetoed_both=len(example),
                score_spearman=float(observed.cnn_spike.corr(observed.fno_spike,method='spearman')),removed_details=details)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source','previous','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    a=parser.parse_args()
    a.out.mkdir(parents=True,exist_ok=False)
    past=tail.read(a.source/'past_predictions.csv',('future_date',)).reset_index(drop=True)
    base,_=audit(past,past.anchor_72)
    if [base[k] for k in ('n','fp','tp','detected','early')] != [832,126,68,41,3] or not past.future_date.lt(veto.START).all():
        raise ValueError('The prior FNO comparison did not reproduce on the past calibration rows')
    selection,history=train(past)
    history.to_csv(a.out/'past_candidates.csv',index=False)
    c.writejson(a.out/'protocol_before_test.json',dict(days=[5,9],gain=.2,selection=selection,
        historical_calibration_end=past.future_date.max(),past_hash=c.sha(a.source/'past_predictions.csv'),script_hash=c.sha(Path(__file__))))
    test=tail.read(a.source/'test_predictions.csv').reset_index(drop=True)
    base,_=audit(test,test.anchor_72)
    if [base[k] for k in ('n','fp','tp','detected','early')] != [476,72,72,36,6]:
        raise ValueError('The anchor did not reproduce on test')
    diag=original_overlap(test,a.previous)
    c.writejson(a.out/'why_same_warning.json',diag)
    report=[dict(method='reference_72',**base)]
    pairs=[]
    for method,chosen in selection.items():
        opt=chosen['option']
        scores = cache(past,test,opt[0],opt[1],opt[3]) if opt is not None else (None,None)
        flags = apply(test,opt,*scores)
        result, first = audit(test,flags)
        report.append(dict(method=method,fit_fp_removed=chosen['fit_fp'],forward_fp_removed=chosen['forward_fp'],
                           forward_tp_removed=chosen['forward_tp'],**result))
        pairs.append(first.assign(method=method))
        test[f'alert_{method}']=flags
    out=pd.DataFrame(report)
    out.to_csv(a.out/'test_summary.csv',index=False)
    pd.concat(pairs).to_csv(a.out/'test_first_alerts.csv',index=False)
    test.to_csv(a.out/'test_decisions.csv',index=False)
    print(out.to_string(index=False),flush=True)
    print(json.dumps(diag,ensure_ascii=False,default=str),flush=True)


if __name__=='__main__':
    main()
