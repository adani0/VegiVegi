"""Causal daily adaptations of STL-ELM and feature-attention STL-LSTM.

Not a reproduction of the original monthly-data experiments. Protocol is frozen
before fitting; historical STL inputs are endpoint vintages, never full-series fits.
"""
import os
os.environ['OMP_NUM_THREADS']='2'
os.environ['MKL_NUM_THREADS']='2'
os.environ['OPENBLAS_NUM_THREADS']='2'
from pathlib import Path
import json, hashlib, time, argparse, datetime
import numpy as np
import pandas as pd
import joblib
from statsmodels.tsa.seasonal import STL
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
import core as c

SOURCE=c.ROOT/'model_results/rerun_20261125_v01'
OUT=c.ROOT/'model_results/stl_baselines_20261125_v01'
OUT.mkdir(exist_ok=True,parents=True)
LOOKBACK=28
SEEDS=[20261125,20261126]
EPOCHS=100

def dump(path,obj): c.writejson(path,obj)
def load(path): return json.loads(Path(path).read_text(encoding='utf-8'))
def specs():
    rows=[]
    for item in c.ITEMS:
        for period in [0,7,365]:
            for width in [32,64]: rows.append(dict(item=item,model='ELM',period=period,width=width))
            rows.append(dict(item=item,model='Ridge',period=period,width=0))
            for model in ['LSTM','FeatureAttentionLSTM']:
                rows.append(dict(item=item,model=model,period=period,width=6))
    assert len(rows)==60
    return rows

def endpoint(series,period):
    if len(series)<(14 if period==7 else 366):
        return np.array([series[-1],0.,0.]),0
    fit=STL(series,period=period,seasonal=13,robust=False,
            seasonal_jump=2,trend_jump=1 if period==7 else 14,
            low_pass_jump=1 if period==7 else 14).fit()
    return np.array([fit.trend[-1],fit.seasonal[-1],fit.resid[-1]]),1

def vintages(f,period):
    dates=pd.DatetimeIndex(f['경매일자'])
    logp=np.log(f['가격_원kg'].to_numpy())
    daily=pd.Series(logp,index=dates).asfreq('D').ffill()
    values=daily.to_numpy();positions=daily.index.get_indexer(dates)
    parts=[];ready=[]
    for pos in positions:
        z,r=endpoint(values[:pos+1],period);parts.append(z);ready.append(r)
    parts=np.array(parts)
    assert np.allclose(parts.sum(axis=1),logp,atol=1e-10)
    checks=[]
    for i in [100,400,600]:
        pos=positions[i];changed=values.copy();changed[pos+1:]+=4
        z,_=endpoint(changed[:pos+1],period)
        assert np.allclose(z,parts[i],atol=1e-12)
        prefix=f.iloc[:i+1]
        prefix_daily=pd.Series(np.log(prefix['가격_원kg'].to_numpy()),index=pd.DatetimeIndex(prefix['경매일자'])).asfreq('D').ffill()
        z,_=endpoint(prefix_daily.to_numpy(),period)
        assert np.allclose(z,parts[i],atol=1e-12)
        checks.append(dict(origin=str(dates[i]),prefix_and_future_perturbation_invariant=True))
    return parts,np.asarray(ready),positions+1,checks

def prepare():
    started=time.time()
    protocol=dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        source_sha256=c.sha(SOURCE/'national_ifs.csv'),groups_sha256=c.sha(SOURCE/'groups.json'),
        script_sha256=c.sha(__file__),lookback_observations=LOOKBACK,horizon_observations=7,
        event='future_price/current_price >= 1.2',folds=c.FOLDS,test='2026H1 retrospective',
        periods_calendar_days=[7,365],min_calendar_history={7:14,365:366},
        short_history='T=logprice,S=0,R=0; ready=0; no observations excluded',
        daily_grid='forward-fill nontrading dates only inside STL; supervise original observation dates only',
        causal='recompute STL at each historical origin using prefix through that origin only',
        seeds=SEEDS,epochs=EPOCHS,batch='full batch',optimizer='Adam lr=.001, betas=(.9,.999)',
        neural='stateless LSTM6, dropout .2, linear10, linear1; optional averaged feature-axis attention',
        elm='tanh random hidden weights; Ridge alpha1 output; two-seed prediction mean',
        scaling='fit imputer/scalers only on training windows/targets; missing indicators retained',
        score='predicted future logprice minus current logprice; uncalibrated score, not probability',
        threshold='pooled five past-fold OOF F1 maximum; highest threshold on ties',
        selection='pooled OOF AP; no test selection',specs=specs())
    if (OUT/'protocol.json').exists():
        old=load(OUT/'protocol.json')
        assert old['script_sha256']==protocol['script_sha256'],'Do not mutate frozen experiment source'
        return
    dump(OUT/'protocol.json',protocol)
    data=pd.read_csv(SOURCE/'national_ifs.csv',parse_dates=['경매일자','future_date'])
    groups=load(SOURCE/'groups.json');audits=[]
    for item in c.ITEMS:
        f=data[data.item==item].sort_values('경매일자').reset_index(drop=True)
        assert np.array_equal(f.observation_index,np.arange(len(f)))
        for period in [7,365]:
            parts,ready,history,checks=vintages(f,period)
            cache=pd.DataFrame(parts,columns=['trend','seasonal','remainder'])
            cache['origin']=f['경매일자'];cache['max_used_date']=f['경매일자']
            cache['ready']=ready;cache['calendar_history']=history
            cache.to_csv(OUT/f'vintages_{item}_{period}.csv',index=False)
            audits.append(dict(item=item,period=period,ready=int(ready.sum()),fallback=int((ready==0).sum()),checks=checks))
    dump(OUT/'causality_checks.json',audits)
    dump(OUT/'preparation.json',dict(seconds=time.time()-started,configurations=60))
    print('PREPARED causal STL',round(time.time()-started,1),flush=True)

def arrays(f,groups,period,model):
    logp=np.log(f['가격_원kg'].to_numpy());n=len(f)
    if period:
        v=pd.read_csv(OUT/f'vintages_{f.item.iloc[0]}_{period}.csv')
        parts=v[['trend','seasonal','remainder']].to_numpy();ready=v.ready.to_numpy()
    else: parts=logp[:,None];ready=np.ones(n)
    idx=np.maximum(np.arange(n)[:,None]+np.arange(-LOOKBACK+1,1)[None,:],0)
    if model in ['ELM','Ridge']:
        # Each component is predicted from its own causal 28-observation history.
        x=parts[idx];names=['raw_logprice'] if not period else ['trend','seasonal','remainder']
        if period: x=np.concatenate([x,ready[idx][:,:,None]],axis=2)
        return x,parts,names
    signal=pd.Series(parts[:,-1] if period else logp)
    x=pd.DataFrame(dict(current_logprice=logp,signal=signal,
        signal_diff1=signal.diff(),signal_diff7=signal.diff(7),
        signal_mean7=signal.rolling(7,min_periods=1).mean(),
        signal_std7=signal.rolling(7,min_periods=2).std(),signal_ewm7=signal.ewm(span=7,adjust=False).mean(),
        ready=ready))
    basic=['log_volume','volume_change_1','volume_change_7','max_market_share','volume_hhi','dow_sin','dow_cos','year_sin','year_cos']
    ext=[col for col in groups['combined'] if col not in groups['m1_full']]
    for col in list(dict.fromkeys(basic+ext)): x[col]=f[col].to_numpy()
    return x.to_numpy(dtype=float)[idx],logp[:,None],list(x.columns)

def network(p,attention):
    import torch
    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__();self.attention=torch.nn.Linear(p,p) if attention else None
            self.lstm=torch.nn.LSTM(p,6,batch_first=True)
            self.dropout=torch.nn.Dropout(.2);self.fc1=torch.nn.Linear(6,10);self.fc2=torch.nn.Linear(10,1)
        def forward(self,x):
            if self.attention is not None:
                weights=torch.softmax(self.attention(x),dim=-1).mean(dim=1,keepdim=True);x=x*weights
            y,_=self.lstm(x);return self.fc2(self.fc1(self.dropout(y[:,-1]))).squeeze(-1)
    return Net()

def fit_predict(x,targets,current_logp,trainidx,valididx,spec,path):
    neural='LSTM' in spec['model'];predictions=[];payload=[]
    for seed in (SEEDS if spec['model']!='Ridge' else SEEDS[:1]):
        rng=np.random.default_rng(seed);imp=SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True)
        if neural:
            shape=x[trainidx].shape
            a=imp.fit_transform(x[trainidx].reshape(-1,shape[-1]));b=imp.transform(x[valididx].reshape(-1,shape[-1]))
            scaler=StandardScaler().fit(a);a=scaler.transform(a).reshape(len(trainidx),LOOKBACK,-1);b=scaler.transform(b).reshape(len(valididx),LOOKBACK,-1)
            y=targets[trainidx+7,0];ys=StandardScaler().fit(y[:,None]);y=ys.transform(y[:,None]).ravel()
            import torch
            torch.set_num_threads(2);torch.manual_seed(seed)
            net=network(a.shape[-1],spec['model']=='FeatureAttentionLSTM')
            optimizer=torch.optim.Adam(net.parameters(),lr=.001,betas=(.9,.999))
            aa=torch.tensor(a,dtype=torch.float32);yy=torch.tensor(y,dtype=torch.float32)
            net.train()
            for epoch in range(EPOCHS):
                optimizer.zero_grad();loss=torch.nn.functional.mse_loss(net(aa),yy);loss.backward();optimizer.step()
                assert torch.isfinite(loss)
            net.eval()
            with torch.no_grad(): estimate=ys.inverse_transform(net(torch.tensor(b,dtype=torch.float32)).numpy()[:,None]).ravel()
            payload.append(dict(seed=seed,imputer=imp,scaler=scaler,target_scaler=ys,
                state={k:v.detach().cpu().numpy() for k,v in net.state_dict().items()},features=a.shape[-1],loss=float(loss.detach())))
        else:
            results=[];models=[]
            for j in range(targets.shape[1]):
                # Ready flag is appended to each component's own lag history.
                a=x[trainidx,:,j];b=x[valididx,:,j]
                if spec['period']: a=np.c_[a,x[trainidx,:,-1]];b=np.c_[b,x[valididx,:,-1]]
                scaler=StandardScaler().fit(a);a=scaler.transform(a);b=scaler.transform(b)
                ys=StandardScaler().fit(targets[trainidx+7,j,None]);y=ys.transform(targets[trainidx+7,j,None]).ravel()
                W=bias=None
                if spec['model']=='ELM':
                    W=rng.normal(0,1/np.sqrt(a.shape[1]),(a.shape[1],spec['width']));bias=rng.uniform(-1,1,spec['width'])
                    a=np.tanh(a@W+bias);b=np.tanh(b@W+bias)
                est=Ridge(alpha=1.).fit(a,y)
                results.append(ys.inverse_transform(est.predict(b)[:,None]).ravel())
                models.append(dict(scaler=scaler,target_scaler=ys,W=W,bias=bias,estimator=est,component=j))
            estimate=np.sum(results,axis=0);payload.append(dict(seed=seed,models=models))
        assert np.isfinite(estimate).all();predictions.append(estimate)
    logforecast=np.mean(predictions,axis=0)
    joblib.dump(dict(spec=spec,payload=payload,trainidx=trainidx,valididx=valididx),path)
    return logforecast-current_logp[valididx]

def replay(path,x,current_logp):
    obj=joblib.load(path);s=obj['spec'];idx=obj['valididx'];pred=[]
    for p in obj['payload']:
        if 'LSTM' in s['model']:
            import torch
            a=p['scaler'].transform(p['imputer'].transform(x[idx].reshape(-1,x.shape[-1]))).reshape(len(idx),LOOKBACK,-1)
            net=network(p['features'],s['model']=='FeatureAttentionLSTM')
            net.load_state_dict({k:torch.from_numpy(v) for k,v in p['state'].items()});net.eval()
            with torch.no_grad(): z=p['target_scaler'].inverse_transform(net(torch.tensor(a,dtype=torch.float32)).numpy()[:,None]).ravel()
        else:
            zs=[]
            for m in p['models']:
                a=x[idx,:,m['component']]
                if s['period']: a=np.c_[a,x[idx,:,-1]]
                a=m['scaler'].transform(a)
                if m['W'] is not None:a=np.tanh(a@m['W']+m['bias'])
                zs.append(m['target_scaler'].inverse_transform(m['estimator'].predict(a)[:,None]).ravel())
            z=np.sum(zs,axis=0)
        pred.append(z)
    return np.mean(pred,axis=0)-current_logp[idx]

def run(kind):
    protocol=load(OUT/'protocol.json');assert protocol['script_sha256']==c.sha(__file__)
    assert protocol['source_sha256']==c.sha(SOURCE/'national_ifs.csv')
    data=pd.read_csv(SOURCE/'national_ifs.csv',parse_dates=['경매일자','future_date']);groups=load(SOURCE/'groups.json')
    for s in specs():
        if (kind=='neural')!=('LSTM' in s['model']):continue
        key=hashlib.sha256(json.dumps(s,sort_keys=True).encode()).hexdigest()[:16]
        folder=OUT/'experiments'/key;folder.mkdir(parents=True,exist_ok=True)
        if (folder/'metrics.json').exists():continue
        started=time.time();f=data[data.item==s['item']].sort_values('경매일자').reset_index(drop=True)
        x,y,names=arrays(f,groups[s['item']],s['period'],s['model']);logp=np.log(f['가격_원kg'].to_numpy())
        folds=list(c.slices(f));a=f[f.spike_label.notna()&(f.future_date<='2025-12-31')];b=f[f.spike_label.notna()&(f['경매일자']>='2026-01-01')]
        folds.append(('test',a,b));oof=[];records=[]
        for label,a,b in folds:
            ai=a.observation_index.to_numpy(int);bi=b.observation_index.to_numpy(int)
            assert (a.future_date < b['경매일자'].min()).all()
            score=fit_predict(x,y,logp,ai,bi,s,folder/f'{label}.joblib')
            p=b[['경매일자','future_date','spike_label','future_price','가격_원kg']].copy()
            p['score']=score;p['predicted_price']=np.exp(score+logp[bi]);p['fold']=label
            if label=='test':test=p
            else:oof.append(p)
            records.append(dict(fold=label,n_train=len(ai),n_valid=len(bi),max_training_target=str(a.future_date.max()),min_prediction_origin=str(b['경매일자'].min()),checkpoint_sha256=c.sha(folder/f'{label}.joblib')))
        oof=pd.concat(oof,ignore_index=True);threshold=c.threshold(oof.spike_label,oof.score)
        test['threshold']=threshold;test['predicted']=(test.score>=threshold).astype(int)
        err=test.predicted_price-test.future_price
        row=dict(**s,threshold=threshold,oof_ap=c.metrics(oof.spike_label,oof.score,threshold)['average_precision'],
            oof_n=len(oof),**c.metrics(test.spike_label,test.score,threshold),price_mae=float(err.abs().mean()),price_rmse=float(np.sqrt(np.mean(err**2))),price_mape=float((err.abs()/test.future_price).mean()),seconds=time.time()-started,
            fixed_20pct_f1=c.metrics(test.spike_label,test.score,np.log(1.2))['f1'])
        check=replay(folder/'test.joblib',x,logp)
        assert np.allclose(check,test.score,atol=1e-7)
        oof.to_csv(folder/'oof.csv',index=False);test.to_csv(folder/'test.csv',index=False)
        dump(folder/'features.json',names);dump(folder/'fits.json',records)
        dump(folder/'verification.json',dict(replay_max_abs_error=float(np.max(np.abs(check-test.score))),source_unchanged=c.sha(SOURCE/'national_ifs.csv')==protocol['source_sha256']))
        dump(folder/'metrics.json',row)
        print('DONE',s,'AP',round(row['average_precision'],4),'F1',round(row['f1'],4),'sec',round(row['seconds'],1),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','linear','neural']);args=parser.parse_args()
    if args.stage=='prepare':prepare()
    else:run(args.stage)
