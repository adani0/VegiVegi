"""Fixed blending and purged sequential stacking of v01 predictions."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import core as c
from report_results import locate

SOURCE=c.OUT;OUT=SOURCE.with_name('rerun_20261125_v02')
BASE=['LogisticRegression','ExtraTrees','CatBoost','LightGBM','TabPFN']

def read_frame(item,tag,role):
    rows=pd.read_csv(SOURCE/'all_metrics.csv');parts=[]
    for model in BASE:
        row=rows[(rows['item']==item)&(rows.model==model)&(rows.tag==tag)&(rows.variant==0)&(rows.scope=='national')&(rows.h==7)&np.isclose(rows.tau,.2)].iloc[0]
        a=pd.read_csv(locate(row)/(role+'.csv'),parse_dates=['경매일자','future_date'],float_precision='round_trip')
        if role=='oof':a['train_max_target']=pd.to_datetime(a.train_max_target)
        part=a[['경매일자','future_date','spike_label','score']+(['fold_start','train_max_target'] if role=='oof' else [])].rename(columns={'score':model})
        if parts:
            same=parts[0][['경매일자','future_date','spike_label']].merge(part,on=['경매일자','future_date','spike_label'],validate='one_to_one')
            assert len(same)==len(part)==len(parts[0])
        parts.append(part)
    result=parts[0]
    for a in parts[1:]:result=result.merge(a[['경매일자']+[x for x in BASE if x in a]],on='경매일자',validate='one_to_one')
    return result.sort_values('경매일자').reset_index(drop=True)

def save(item,tag,name,variant,v,t,vs,ts,metadata):
    th=c.threshold(v.spike_label,vs);identity=dict(item=item,tag=tag,model=name,variant=variant,h=7,tau=.2,scope='national')
    folder=OUT/'ensembles'/f'{item}_{tag}_{name}_{variant}';folder.mkdir(parents=True,exist_ok=True)
    keep=['경매일자','future_date','spike_label']
    a=v[keep+['fold_start','train_max_target']].copy();a['score']=vs
    b=t[keep].copy();b['score']=ts;b['threshold']=th;b['predicted']=(ts>=th).astype(int)
    row=dict(**identity,threshold=th,oof_ap=float(c.average_precision_score(v.spike_label,vs)),oof_n=len(v),oof_positives=int(v.spike_label.sum()),**c.metrics(t.spike_label,ts,th))
    a.to_csv(folder/'oof.csv',index=False);b.to_csv(folder/'test.csv',index=False)
    c.writejson(folder/'metrics.json',row);c.writejson(folder/'protocol.json',metadata)
    return row

def stack_fit(train,valid,variant):
    if train.spike_label.nunique()<2:return valid[BASE].mean(axis=1).to_numpy(),None
    model=make_pipeline(StandardScaler(),LogisticRegression(C=[.1,1.][variant],max_iter=2000,class_weight='balanced',random_state=c.SEED))
    model.fit(logit(train[BASE].clip(1e-5,1-1e-5)),train.spike_label.astype(int))
    return model.predict_proba(logit(valid[BASE].clip(1e-5,1-1e-5)))[:,1],model

def main():
    rows=[]
    for item in c.ITEMS:
        for tag in ['ifs','combined']:
            v=read_frame(item,tag,'oof');t=read_frame(item,tag,'test')
            for name,members in [('MeanFive',BASE),('MeanTrees',['ExtraTrees','CatBoost','LightGBM','TabPFN']),('MeanLinearFoundation',['LogisticRegression','TabPFN'])]:
                rows.append(save(item,tag,name,0,v,t,v[members].mean(axis=1).to_numpy(),t[members].mean(axis=1).to_numpy(),dict(members=members,weights='fixed equal; no labels or test optimization')))
            for variant in [0,1]:
                score=np.zeros(len(v));checks=[]
                for start in sorted(v.fold_start.unique()):
                    mask=v.fold_start==start;prior=v[v.future_date<pd.Timestamp(start)];current=v[mask]
                    if not len(prior):score[mask]=current[BASE].mean(axis=1);checks.append(dict(fold=start,policy='first fold uses fixed mean; no earlier meta labels'));continue
                    assert prior.future_date.max()<current['경매일자'].min()
                    score[mask],_=stack_fit(prior,current,variant)
                    checks.append(dict(fold=start,meta_train_n=len(prior),meta_train_target_max=str(prior.future_date.max()),current_min=str(current['경매일자'].min())))
                ts,model=stack_fit(v,t,variant)
                row=save(item,tag,'PurgedStacking',variant,v,t,score,ts,dict(members=BASE,meta_input='clipped probability logits',meta_oof='earlier-fold OOF only; targets resolved before current fold',checks=checks,test_meta_target_max=str(v.future_date.max())))
                folder=OUT/'ensembles'/f'{item}_{tag}_PurgedStacking_{variant}'
                joblib.dump(model,folder/'meta_model.joblib');rows.append(row)
            pd.DataFrame(rows).to_csv(OUT/'ensemble_metrics.csv',index=False,encoding='utf-8-sig')
    print('ENSEMBLES COMPLETE',len(rows),flush=True)
if __name__=='__main__':main()
