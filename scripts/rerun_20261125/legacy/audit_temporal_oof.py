"""Purged expanding-window predictions used only to select alarm thresholds."""
import numpy as np
import pandas as pd
import run_m1_ordered as m
FOLDS=[('2024-10-01','2024-12-31'),('2025-01-01','2025-03-31'),
       ('2025-04-01','2025-06-30'),('2025-07-01','2025-09-30'),('2025-10-01','2025-12-31')]
OOF=[]

def folds(f):
    u=f[f.spike_label.notna()]
    for start,end in FOLDS:
        start,end=pd.Timestamp(start),pd.Timestamp(end)
        train=u[(u['경매일자']<start)&(u.future_date<start)]
        valid=u[(u['경매일자']>=start)&(u.future_date<=end)]
        assert len(train)>0 and len(valid)>0
        assert train.future_date.max()<valid['경매일자'].min()
        yield start,end,train,valid

def pooled(f,cols,predict,metadata):
    parts=[]
    for start,end,train,valid in folds(f):
        s=predict(train,valid,cols)
        p=valid[['경매일자','future_date','spike_label']].copy()
        p['score']=s;p['fold_start']=start;p['fold_end']=end
        p['train_max_target']=train.future_date.max()
        for k,v in metadata.items():p[k]=v
        parts.append(p)
    p=pd.concat(parts,ignore_index=True)
    if p.spike_label.nunique()!=2:raise ValueError('OOF threshold requires both classes')
    assert p['경매일자'].max()<m.old.TEST_START
    OOF.append(p)
    return p.spike_label.astype(int).to_numpy(),p.score.to_numpy()

def experiment(f,cols,name,estimator,metadata,method):
    tr,va,tv,te=m.split(f)
    def predict(a,b,c):return m.fit(estimator,name,a,c).predict_proba(b[c])[:,1]
    if method=='pooled_oof':
        y,s=pooled(f,cols,predict,dict(**metadata,model=name))
    else:
        y=va.spike_label.astype(int).to_numpy();s=predict(tr,va,cols)
    # Single-quarter retained solely as the historical data-repair control.
    identifiable=len(np.unique(y))==2
    if method=='pooled_oof' and not identifiable:raise ValueError('Unidentifiable OOF threshold')
    threshold=m.old.choose_threshold(y,s)
    score=predict(tv,te,cols);actual=te.spike_label.astype(int).to_numpy()
    row=dict(**metadata,model=name,threshold=threshold,threshold_method=method,
        valid_positive=int(y.sum()),valid_n=len(y),threshold_identifiable=identifiable,
        **m.metrics(actual,score,threshold))
    p=te[['경매일자','future_date','spike_label']].copy();p['score']=score;p['predicted']=(score>=threshold).astype(int)
    for k,v in dict(**metadata,model=name,threshold_method=method).items():p[k]=v
    return row,p


