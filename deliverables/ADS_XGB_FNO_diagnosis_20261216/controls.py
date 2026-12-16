"""Mechanism checks for the saved M3 comparisons. No fitting on test labels or selection."""
import os,sys,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from math import ceil
OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
sys.path.insert(0,str(ROOT/'scripts'/'rerun_20261125'))
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']: os.environ[key]='2'
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from xgboost import XGBRegressor,XGBClassifier
import evaluate_exact7_factorial as fac
import compare_exact7_fno_high as fno
from evaluate_price_diffs_nonlinear import XGBOOST_PARAMETERS
from evaluate_direct_spike_tabular_fno import XGB
from build_exact7_price_diff_panel import PRICE,load_diff_panel
from evaluate_exact7_distribution import cohorts
DT=fac.DATE
DIR=OUT/'checks'
DIR.mkdir(exist_ok=True)

def train_fno(tx,qx,y,route,steps):
    """Original 2 seeds, loss and batch order. Read predictions after 140 and 336 steps."""
    preds={s:[] for s in steps}
    y=y.astype('float32') if route=='direct' else y
    unit=max(float(y.std()),.05) if route=='price' else 1.
    label=torch.as_tensor(y/unit,dtype=torch.float32)
    alphas=torch.as_tensor(fno.QUANTILES,dtype=torch.float32)
    for seed in fno.SEEDS:
        torch.manual_seed(seed)
        model=fno.previous.Operator(tx.shape[-1],fno.ARM,outputs=len(alphas) if route=='price' else 2)
        opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
        step=0
        while step<max(steps):
            for ids in torch.randperm(len(tx)).split(128):
                z=model(tx[ids])
                if route=='price':
                    err=label[ids,None]-z
                    loss=torch.maximum(alphas*err,(alphas-1)*err).mean()
                else:
                    loss=F.binary_cross_entropy_with_logits(z[:,0],label[ids])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
                opt.step()
                step+=1
                if step in steps:
                    with torch.inference_mode():
                        raw=model.eval()(qx)
                        output=np.sort(raw.numpy()*unit,axis=1)[:,len(alphas)//2] if route=='price' else torch.sigmoid(raw[:,0]).numpy()
                        preds[step].append(output)
                        model.train()
                if step==max(steps):break
    return {s:np.exp(np.mean(v,axis=0)).astype(float)-1 if route=='price' else np.mean(v,axis=0) for s,v in preds.items()}

def job(jobkey):
    arm,crop=jobkey
    torch.set_num_threads(2)
    path=DIR/f'{arm}_{crop}.csv'
    if path.exists():return 'cached '+path.name
    fields=fac.ARMS[arm]
    panel,manifest=load_diff_panel()
    panel['spike_label']=panel.target_price.ge(1.2*panel[PRICE]).astype(float).where(panel.target_price.notna())
    data,x,q=fac.prepare(panel,cohorts(),fields)
    q=q.loc[(q.item==crop)&(q.split=='test')].sort_values(fac.KEYS)
    out=q[['item',DT,'spike_label']].copy()
    tr={p:data.loc[(data.item==crop)&data.history_start.ge(start)&data.target_price.notna()&data.resolved_at.lt('2026-01-01')] for p,start in fac.STARTS.items()}
    steps={p:fno.EPOCHS*ceil(len(v)/128) for p,v in tr.items()}
    assert steps==dict(short=140,long=336)
    idx=q.idx.to_numpy()
    for p,v in tr.items():
        a=v.idx.to_numpy()
        assert v.resolved_at.max()<q[DT].min()
        tx,qx=fno.normalized(x,a,idx)
        xx,zz=(np.column_stack([z[:,:,0],z[:,-1,1:]]) for z in (x[a],x[idx]))
        for route in ('price','direct'):
            target=v.y.to_numpy() if route=='price' else v.spike_label.to_numpy()
            model,pars=(XGBRegressor,XGBOOST_PARAMETERS) if route=='price' else (XGBClassifier,XGB)
            for weight in ['standard','scaled']:
                if weight=='scaled' and p=='short':continue
                ratio=(len(v)/len(tr['short'])) if weight=='scaled' else 1.
                options={**pars,'min_child_weight':pars['min_child_weight']*ratio,'reg_lambda':pars['reg_lambda']*ratio}
                bst=model(**options).fit(xx,target)
                out[f'xgboost_{route}_{p}_{weight}']=np.exp(bst.predict(zz)).astype(float)-1 if route=='price' else bst.predict_proba(zz)[:,1]
            for step,vals in train_fno(tx,qx,target,route,list(steps.values())).items():
                out[f'fno_{route}_{p}_{step}']=vals
    out.to_csv(path,index=False,encoding='utf-8-sig')
    return path.name

if __name__=='__main__':
    print('seeds',fno.SEEDS,'torch',torch.__version__,flush=True)
    jobs=[(arm,crop) for arm in ['both','base','diff','weather'] for crop in ['무','배추','양파','대파']]
    with ProcessPoolExecutor(max_workers=4) as ex:
        for v in ex.map(job,jobs):print(v,flush=True)
