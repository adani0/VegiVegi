"""Preprocessing and random-initialization checks using the unchanged paired design."""
from controls import *
import xgboost as xgb
P=OUT/'probes'
P.mkdir(exist_ok=True)
seeds=tuple(fno.SEEDS)
def probe(jobkey):
    arm,crop=jobkey
    path=P/f'{arm}_{crop}.csv'
    if path.exists():return 'cached '+path.name
    torch.set_num_threads(2)
    fields=fac.ARMS[arm]
    panel,_=load_diff_panel()
    panel['spike_label']=panel.target_price.ge(1.2*panel[PRICE]).astype(float).where(panel.target_price.notna())
    data,x,q=fac.prepare(panel,cohorts(),fields)
    q=q.loc[(q.item==crop)&(q.split=='test')].sort_values(fac.KEYS)
    out=q[['item',DT,'spike_label']].copy()
    tr={p:data.loc[(data.item==crop)&data.history_start.ge(start)&data.target_price.notna()&data.resolved_at.lt('2026-01-01')] for p,start in fac.STARTS.items()}
    idx=q.idx.to_numpy()
    for p,v in tr.items():
        a=v.idx.to_numpy()
        step=fno.EPOCHS*ceil(len(v)/128)
        tx,qx=fno.normalized(x,a,idx)
        xx,zz=(np.column_stack([z[:,:,0],z[:,-1,1:]]) for z in (x[a],x[idx]))
        for route in ['price','direct']:
            target=v.y.to_numpy() if route=='price' else v.spike_label.to_numpy()
            model,pars=(XGBRegressor,XGBOOST_PARAMETERS) if route=='price' else (XGBClassifier,XGB)
            fit=model(**pars).fit(xx,target)
            booster=fit.get_booster()
            inputs=xgb.DMatrix(zz)
            contrib=booster.predict(inputs,pred_contribs=True)
            margin=booster.predict(inputs,output_margin=True)
            np.testing.assert_allclose(contrib.sum(axis=1),margin,atol=2e-5,rtol=1e-4)
            h=f'{route}_{p}_'
            out[h+'margin']=margin
            for name,idxs in [('lag8_27',range(20)),('lag1_7',range(20,27)),('current',[27]),
                ('weather',[28+i for i,col in enumerate(fields) if col in fac.ARMS['weather']]),
                ('differences',[28+i for i,col in enumerate(fields) if col in fac.ARMS['diff']])]:
                raw=contrib[:,list(idxs)].sum(axis=1)
                out[h+name]=raw-raw.mean()
            for k in [1,2]:
                fno.SEEDS=tuple(s+2*k for s in seeds)
                out[h+'rep'+str(k)]=train_fno(tx,qx,target,route,[step])[step]
            if p=='long':
                fno.SEEDS=seeds
                _,all_scaled=fno.normalized(x,tr['short'].idx.to_numpy(),np.r_[a,idx])
                out[h+'fix_input_scaler']=train_fno(all_scaled[:len(a)],all_scaled[len(a):],target,route,[step])[step]
    out.to_csv(path,index=False,encoding='utf-8-sig')
    return path.name

if __name__=='__main__':
    jobs=[(arm,crop) for arm in ['both','base','diff','weather'] for crop in ['대파','무','배추','양파']]
    with ProcessPoolExecutor(max_workers=4) as ex:
        for v in ex.map(probe,jobs):print(v,flush=True)
