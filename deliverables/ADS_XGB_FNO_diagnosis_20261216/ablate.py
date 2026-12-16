"""Post-hoc tests. Never use these interventions to choose the submitted forecast."""
from controls import *
P=OUT/'influence'
P.mkdir(exist_ok=True)
def ablate(key):
    arm,tag=key
    path=P/f'{arm}_{tag}.csv'
    if path.exists():return path.name
    torch.set_num_threads(2)
    fields=fac.ARMS[arm]
    panel,_=load_diff_panel()
    panel['spike_label']=panel.target_price.ge(1.2*panel[PRICE]).astype(float).where(panel.target_price.notna())
    data,x,q=fac.prepare(panel,cohorts(),fields)
    parts=[]
    for crop in (['대파'] if tag!='lag' else ['대파','배추','무','양파']):
        query=q.loc[(q.item==crop)&(q.split=='test')].sort_values(fac.KEYS)
        out=query[['item',DT,'spike_label','run_id']].copy()
        tr={p:data.loc[(data.item==crop)&data.history_start.ge(start)&data.target_price.notna()&data.resolved_at.lt('2026-01-01')] for p,start in fac.STARTS.items()}
        idx=query.idx.to_numpy()
        if tag=='lag':
            for h,v in tr.items():
                for route in ['price','direct']:
                    target=v.y.to_numpy() if route=='price' else v.spike_label.to_numpy()
                    model,pars=(XGBRegressor,XGBOOST_PARAMETERS) if route=='price' else (XGBClassifier,XGB)
                    xx,zz=(np.column_stack([z[:,-8:,0],z[:,-1,1:]]) for z in (x[v.idx.to_numpy()],x[idx]))
                    fit=model(**pars).fit(xx,target)
                    out[f'xgboost_{route}_{h}']=np.exp(fit.predict(zz)).astype(float)-1 if route=='price' else fit.predict_proba(zz)[:,1]
            parts.append(out)
            continue
        old=tr['long'][~tr['long'].index.isin(tr['short'].index)]
        threshold=tr['short'][PRICE].quantile(.05)
        low=old.loc[old[PRICE].le(threshold)]
        assert len(low)==318
        if tag=='low':
            remove=low.index
        elif tag.startswith("season"):
            rng=np.random.default_rng(5010+int(tag[6:]))
            group=[old[DT].dt.to_period('M'),old.spike_label]
            pools=old.groupby(group).groups
            remove=np.concatenate([rng.choice(pools[g],size=len(t),replace=False) for g,t in low.groupby([low[DT].dt.to_period('M'),low.spike_label])])
            assert len(set(remove))==318
            assert old.loc[remove].spike_label.sum()==low.spike_label.sum()
            (P/f'overlap_{arm}_{tag}.txt').write_text(str(len(low.index.intersection(remove))))
        else:
            rng=np.random.default_rng(4010+int(tag))
            remove=np.concatenate([rng.choice(old.index[old[DT].dt.year.eq(y)],size=len(g),replace=False) for y,g in low.groupby(low[DT].dt.year)])
        v=tr['long'].drop(index=remove)
        assert len(v)==2700
        tx,qx=fno.normalized(x,v.idx.to_numpy(),idx)
        xx,zz=(np.column_stack([z[:,:,0],z[:,-1,1:]]) for z in (x[v.idx.to_numpy()],x[idx]))
        for route in ['price','direct']:
            target=v.y.to_numpy() if route=='price' else v.spike_label.to_numpy()
            out['fno_'+route]=train_fno(tx,qx,target,route,[336])[336]
            model,pars=(XGBRegressor,XGBOOST_PARAMETERS) if route=='price' else (XGBClassifier,XGB)
            fit=model(**pars).fit(xx,target)
            out['xgboost_'+route]=np.exp(fit.predict(zz)).astype(float)-1 if route=='price' else fit.predict_proba(zz)[:,1]
        parts.append(out)
    pd.concat(parts).to_csv(path,index=False,encoding='utf-8-sig')
    return path.name
if __name__=='__main__':
    jobs=[(arm,t) for t in ['lag','low','1','2','3','4','5','season1','season2','season3','season4','season5'] for arm in ['both','base','diff','weather']]
    with ProcessPoolExecutor(max_workers=5) as ex:
        for p in ex.map(ablate,jobs):print(p,flush=True)
