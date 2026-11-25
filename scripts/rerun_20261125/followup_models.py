"""Second-round improvements: causal sequence models and rolling-window fits.

Uses the frozen v01 inputs and time splits; writes v02 without replacing v01.
The models adapt published architectures to a binary +7-observation event.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path
import core as c
import numpy as np
import pandas as pd
import joblib
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
import torch
from torch import nn
import torch.nn.functional as F

SOURCE=c.OUT
OUT=SOURCE.with_name('rerun_20261125_v02')
OUT.mkdir(exist_ok=True)
torch.set_num_threads(2)
ORIGINAL_PREDICT=c.predict
SERIES={}
CACHE={}

def windows(frame,length):
    item=frame['item'].iloc[0]
    values=SERIES[item]
    result=[]
    for origin in frame.observation_index.astype(int):
        a=values[max(0,origin-length+1):origin+1]
        if len(a)<length:a=np.pad(a,((length-len(a),0),(0,0)),mode='edge')
        p=np.log(a[:,0]);v=np.log1p(a[:,1])
        result.append(np.stack([p-p[-1],np.diff(p,prepend=p[0]),v-v.mean()]))
    return np.asarray(result,dtype=np.float32)

def fit_record(train,valid,name,extra=None):
    record=dict(model=name,item=train['item'].iloc[0],train_n=len(train),train_positive=int(train.spike_label.sum()),train_origin_min=str(train['경매일자'].min()),train_origin_max=str(train['경매일자'].max()),train_target_max=str(train.future_date.max()),valid_min=str(valid['경매일자'].min()),valid_max=str(valid['경매일자'].max()),normalization_train_only=True)
    record.update(extra or {})
    with (OUT/'fit_records.jsonl').open('a',encoding='utf-8') as handle:handle.write(json.dumps(record,ensure_ascii=False)+'\n')

def inputs(train,valid,cols,length):
    a=windows(train,length);b=windows(valid,length)
    mean=a.mean(axis=(0,2),keepdims=True);scale=a.std(axis=(0,2),keepdims=True).clip(.001)
    a=np.clip((a-mean)/scale,-10,10);b=np.clip((b-mean)/scale,-10,10)
    if cols:
        tab=make_pipeline(SimpleImputer(strategy='median',add_indicator=True),StandardScaler())
        x=tab.fit_transform(train[cols]).astype(np.float32);z=tab.transform(valid[cols]).astype(np.float32)
    else:tab=None;x=np.empty((len(a),0),np.float32);z=np.empty((len(b),0),np.float32)
    return a,b,x,z,dict(sequence_mean=mean,sequence_scale=scale,tabular=tab)

class CausalBlock(nn.Module):
    def __init__(self,inc,outc,dilation):
        super().__init__();self.pad=2*dilation
        self.conv1=nn.Conv1d(inc,outc,3,dilation=dilation)
        self.conv2=nn.Conv1d(outc,outc,3,dilation=dilation)
        self.skip=nn.Conv1d(inc,outc,1) if inc!=outc else nn.Identity()
        self.dropout=nn.Dropout(.15)
    def forward(self,x):
        y=self.dropout(F.relu(self.conv1(F.pad(x,(self.pad,0)))))
        y=self.dropout(F.relu(self.conv2(F.pad(y,(self.pad,0)))))
        return F.relu(y+self.skip(x))

class TCN(nn.Module):
    def __init__(self,extra):
        super().__init__();self.blocks=nn.Sequential(*[CausalBlock(3 if i==0 else 16,16,2**i) for i in range(4)])
        self.head=nn.Sequential(nn.Linear(32+extra,32),nn.ReLU(),nn.Dropout(.15),nn.Linear(32,1))
    def embed(self,x,z):
        h=self.blocks(x);return torch.cat([h[:,:,-1],h.mean(dim=2),z],dim=1)
    def forward(self,x,z):return self.head(self.embed(x,z)).flatten()

def sequence_predict(train,valid,cols,name,variant):
    length=int(''.join(x for x in name if x.isdigit()))
    extra=cols if len(cols)>2 else []
    key=(train['item'].iloc[0],tuple(train.observation_index),tuple(valid.observation_index),length,tuple(extra))
    if name.startswith('MiniRocket'):
        from sktime.transformations.panel.rocket import MiniRocketMultivariate
        rocketkey=('rocket',key)
        if rocketkey not in CACHE:
            a,b,x,z,scalers=inputs(train,valid,extra,length)
            transform=MiniRocketMultivariate(num_kernels=1680,n_jobs=2,random_state=c.SEED)
            at=np.asarray(transform.fit_transform(a),dtype=np.float32);bt=np.asarray(transform.transform(b),dtype=np.float32)
            CACHE[rocketkey]=(np.c_[at,x],np.c_[bt,z],transform,scalers)
        a,b,transform,scalers=CACHE[rocketkey]
        est=make_pipeline(StandardScaler(),LogisticRegression(C=[.1,1.][variant],class_weight='balanced',solver='liblinear',max_iter=2000,random_state=c.SEED))
        est.fit(a,train.spike_label.astype(int));score=est.predict_proba(b)[:,1]
        stamp=hashlib.sha256(repr((key,variant)).encode()).hexdigest()[:16]
        joblib.dump(dict(rocket=transform,scalers=scalers,classifier=est),OUT/'checkpoints'/('rocket_'+stamp+'.joblib'))
        fit_record(train,valid,name,dict(length=length,variant=variant,kernels=1680,sequence_ends_at_origin=True))
        return score
    if ('tcn',key) not in CACHE:
        a,b,x,z,scalers=inputs(train,valid,extra,length)
        aa=torch.from_numpy(a);bb=torch.from_numpy(b);xx=torch.from_numpy(x);zz=torch.from_numpy(z)
        yy=torch.tensor(train.spike_label.to_numpy(dtype=float),dtype=torch.float32)
        scores=[];hybrid=[]
        from xgboost import XGBClassifier
        for seed in [c.SEED,c.SEED+1]:
            torch.manual_seed(seed);net=TCN(x.shape[1]);optimizer=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
            lossfn=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(min(float((len(yy)-yy.sum())/yy.sum()),20.)))
            generator=torch.Generator().manual_seed(seed)
            for epoch in range(48):
                net.train()
                for indices in torch.randperm(len(yy),generator=generator).split(64):
                    optimizer.zero_grad();loss=lossfn(net(aa[indices],xx[indices]),yy[indices]);loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.);optimizer.step()
            net.eval()
            with torch.no_grad():
                score=torch.sigmoid(net(bb,zz)).numpy();latent_a=net.embed(aa,xx).numpy();latent_b=net.embed(bb,zz).numpy()
                # Causal convolution check: changing later positions cannot change earlier output.
                altered=aa[:1].clone();altered[:,:,length//2:]+=100
                assert torch.allclose(net.blocks(aa[:1])[:,:,:length//2],net.blocks(altered)[:,:,:length//2],atol=1e-6)
            booster=XGBClassifier(n_estimators=200,max_depth=2,learning_rate=.03,reg_lambda=10,subsample=.9,colsample_bytree=.9,scale_pos_weight=min(float((len(yy)-yy.sum())/yy.sum()),20.),n_jobs=2,random_state=seed)
            booster.fit(latent_a,train.spike_label.astype(int));hybrid.append(booster.predict_proba(latent_b)[:,1]);scores.append(score)
            stamp=hashlib.sha256(repr((key,seed)).encode()).hexdigest()[:16]
            torch.save(dict(state_dict=net.state_dict(),extra=x.shape[1],seed=seed,epochs=48),OUT/'checkpoints'/('tcn_'+stamp+'.pt'))
            joblib.dump(dict(scalers=scalers,booster=booster),OUT/'checkpoints'/('hybrid_'+stamp+'.joblib'))
        CACHE[('tcn',key)]=(np.mean(scores,axis=0),np.mean(hybrid,axis=0))
        fit_record(train,valid,'TCN+TCN_XGB',dict(length=length,seeds=[c.SEED,c.SEED+1],epochs=48,sequence_ends_at_origin=True,causal_convolution_checked=True,adaptation='binary event classifier; not original price-regression benchmark reproduction'))
    return CACHE[('tcn',key)][1 if name.startswith('TCN_XGB') else 0]

def predict(train,valid,cols,name,variant=0):
    if train.spike_label.nunique()<2:
        fit_record(train,valid,name,dict(constant_single_class=True));return np.full(len(valid),float(train.spike_label.mean()))
    if name.startswith('Rolling'):
        days=int(''.join(x for x in name if x.isdigit()));base='CatBoost' if 'CatBoost' in name else 'LogisticRegression'
        boundary=valid['경매일자'].min().to_period('Q').start_time
        subset=train[train['경매일자']>=boundary-pd.Timedelta(days=days)]
        fit_record(subset,valid,name,dict(window_days=days,selection_boundary=str(boundary)))
        return ORIGINAL_PREDICT(subset,valid,cols,base,variant)
    return sequence_predict(train,valid,cols,name,variant)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['sequence','rolling']);args=parser.parse_args()
    f,groups=c.data(True)
    for item in c.ITEMS:SERIES[item]=f[f.item==item].sort_values('observation_index')[['가격_원kg','거래물량_kg']].to_numpy()
    source_hash=c.sha(SOURCE/'national_ifs.csv')
    c.OUT=OUT;c.predict=predict;(OUT/'checkpoints').mkdir(exist_ok=True)
    c.writejson(OUT/'protocol.json',dict(source=str(SOURCE),source_sha256=source_hash,question='7 subsequent observed dates / endpoint +20%',oof_folds=c.FOLDS,test='2026H1 repeatedly inspected retrospective evaluation',selection='past OOF only; no test optimization',new_families=['MiniRocket logistic','causal TCN','TCN-XGBoost','rolling-window Logistic/CatBoost'],sequence_windows=[28,56],tcn_seeds=[c.SEED,c.SEED+1],epochs=48,architecture_adaptation='Published architecture ideas adapted to binary events; not full paper reproduction'))
    rows=[]
    for item in c.ITEMS:
        g=f[f.item==item].sort_values('observation_index').copy()
        # Independent window boundary audit, including edge padding.
        for length in [28,56]:
            before=windows(g.iloc[[0,100,300]],length)
            original=SERIES[item].copy();SERIES[item][301:]*=1000
            assert np.array_equal(before,windows(g.iloc[[0,100,300]],length));SERIES[item]=original
        if args.stage=='sequence':
            specs=[(f'MiniRocket{w}',tag,v,(['가격_원kg','거래물량_kg'] if tag=='sequence_only' else groups[item]['ifs'])) for w in [28,56] for tag in ['sequence_only','sequence_ifs'] for v in [0,1]]
            specs += [(f'{model}{w}','sequence_ifs',0,groups[item]['ifs']) for w in [28,56] for model in ['TCN','TCN_XGB']]
        else:specs=[(f'Rolling{model}{days}',tag,0,groups[item][tag]) for days in [180,365,540] for model in ['Logistic','CatBoost'] for tag in ['ifs','combined']]
        for name,tag,variant,cols in specs:
            row=c.experiment(g,cols,name,tag,variant);rows.append(row)
            pd.DataFrame(rows).to_csv(OUT/(args.stage+'_metrics.csv'),index=False,encoding='utf-8-sig')
        CACHE.clear()
    print('FOLLOWUP COMPLETE',args.stage,len(rows),flush=True)
if __name__=='__main__':main()
