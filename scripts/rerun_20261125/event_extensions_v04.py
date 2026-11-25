"""Frozen addendum: market transmission, AP ranking, interval targets, Chronos.

Same labels and dates as the prior 721 configurations. No test-based tuning.
"""
import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='2'
from pathlib import Path
import argparse,datetime,json,hashlib,time,traceback
import numpy as np
import pandas as pd
import joblib
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import core as c

SOURCE=c.ROOT/'model_results/rerun_20261125_v01'
OUT=c.ROOT/'model_results/event_extensions_20261125_v04'
WEIGHTS=c.ROOT/'.deps/chronos_20261125'
OUT.mkdir(exist_ok=True,parents=True)
CURRENT={}

def load(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def key(spec):return hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest()[:16]
def specs():
    result=[]
    for item in c.ITEMS:
        for tag in ['compact_ifs','market_summary','market_panel']:
            for v in range(3):result.append(dict(item=item,tag=tag,model='SVM_RBF',variant=v))
            for model in ['CatBoostBinary','XGBoostBinary','XGBRankPairwiseAll','XGBRankPairwiseQuarter','XGBRankMAPAll','XGBRankMAPQuarter','CatBoostInterval3','CatBoostInterval7','CatBoostReturn']:
                result.append(dict(item=item,tag=tag,model=model,variant=0))
    assert len(result)==144
    return result

def features(base,markets):
    frames=[];bundles={}
    market_codes=sorted(markets['도매시장코드'].unique())
    assert len(market_codes)==32
    for item in c.ITEMS:
        f=base[base.item==item].sort_values('경매일자').reset_index(drop=True).copy()
        dates=pd.DatetimeIndex(f['경매일자']);m=markets[markets['품목명']==item]
        prices=m.pivot(index='경매일자',columns='도매시장코드',values='가격_원kg').reindex(index=dates,columns=market_codes)
        volumes=m.pivot(index='경매일자',columns='도매시장코드',values='거래물량_kg').reindex(index=dates,columns=market_codes)
        # No filling of unavailable market quotes or future interpolation.
        rel=prices.div(f['가격_원kg'].to_numpy(),axis=0)-1
        aggregate={};panel={}
        aggregate['market_relative_q10']=rel.quantile(.1,axis=1).to_numpy()
        aggregate['market_relative_q90']=rel.quantile(.9,axis=1).to_numpy()
        aggregate['market_relative_iqr']=(rel.quantile(.75,axis=1)-rel.quantile(.25,axis=1)).to_numpy()
        aggregate['market_active_fraction']=prices.notna().mean(axis=1).to_numpy()
        for h in [1,3,7]:
            ret=prices/prices.shift(h)-1;vret=volumes/volumes.shift(h)-1
            available=ret.notna();den=available.sum(axis=1).replace(0,np.nan)
            weight=volumes.where(available);weight=weight.div(weight.sum(axis=1),axis=0)
            for cutoff in [.05,.1,.2]:
                aggregate[f'breadth_up_{h}_{cutoff}']=((ret>=cutoff)&available).sum(axis=1).div(den).to_numpy()
                aggregate[f'weighted_breadth_up_{h}_{cutoff}']=weight.where(ret>=cutoff,0).sum(axis=1,min_count=1).where(den.notna()).to_numpy()
            aggregate[f'breadth_down_{h}']=((ret<-.1)&available).sum(axis=1).div(den).to_numpy()
            aggregate[f'market_return_median_{h}']=ret.median(axis=1).to_numpy()
            aggregate[f'market_return_iqr_{h}']=(ret.quantile(.75,axis=1)-ret.quantile(.25,axis=1)).to_numpy()
            aggregate[f'market_volume_change_median_{h}']=vret.median(axis=1).to_numpy()
            aggregate[f'market_volume_drop_breadth_{h}']=vret.lt(-.2).sum(axis=1).div(vret.notna().sum(axis=1).replace(0,np.nan)).to_numpy()
            aggregate[f'market_return_coverage_{h}']=available.mean(axis=1).to_numpy()
            if h==7:
                for code in market_codes:
                    panel[f'market_{code}_return7']=ret[code].to_numpy()
                    panel[f'market_{code}_volume_change7']=vret[code].to_numpy()
        for code in market_codes:panel[f'market_{code}_relative_price']=rel[code].to_numpy()
        f['relative_price_std_7']=f.price_std_7/f.price_mean_7
        f['relative_price_std_14']=f.price_std_14/f.price_mean_14
        f['relative_volume_std_7']=f.volume_std_7/f.volume_mean_7
        compact=[f'price_return_{h}' for h in [1,3,7,14]]+['price_vs_mean_7','relative_price_std_7','relative_price_std_14']+[f'volume_change_{h}' for h in [1,3,7,14]]+['volume_vs_mean_7','relative_volume_std_7','max_market_share','volume_hhi','year_sin','year_cos','dow_sin','dow_cos']+[col for col in f if col.startswith('ifs_')]
        # Other crops' latest already-observed changes, never their future labels.
        cross={}
        for j,other in enumerate(c.ITEMS):
            if other==item:continue
            z=base[base.item==other][['경매일자','price_return_3','price_return_7','volume_change_7']].sort_values('경매일자').copy()
            z=z.rename(columns={'경매일자':'other_observed_date'})
            joined=pd.merge_asof(f[['경매일자']],z,left_on='경매일자',right_on='other_observed_date',direction='backward')
            assert (joined.other_observed_date.dropna()<=joined.loc[joined.other_observed_date.notna(),'경매일자']).all()
            cross[f'crop{j}_age_days']=(joined['경매일자']-joined.other_observed_date).dt.days.to_numpy()
            for col in ['price_return_3','price_return_7','volume_change_7']:cross[f'crop{j}_{col}']=joined[col].to_numpy()
        additions=pd.DataFrame({**aggregate,**cross,**panel})
        f=pd.concat([f,additions],axis=1).replace([np.inf,-np.inf],np.nan)
        bundles[item]=dict(compact_ifs=compact,market_summary=compact+list(aggregate)+list(cross),market_panel=compact+list(aggregate)+list(cross)+list(panel))
        frames.append(f)
    return pd.concat(frames,ignore_index=True),bundles

def prepare():
    p=OUT/'frozen_protocol.json'
    if p.exists():
        old=load(p);assert old['script_sha256']==c.sha(__file__);assert old['source_sha256']==c.sha(SOURCE/'national_ifs.csv');return
    raw=pd.read_csv(SOURCE/'national_ifs.csv',parse_dates=['경매일자','future_date'])
    markets=pd.read_csv(SOURCE/'clean_markets.csv',parse_dates=['경매일자'])
    f,bundles=features(raw,markets)
    # Causality check: recomputing a prefix must give identical historical inputs.
    checks=[]
    cutoff=pd.Timestamp('2025-04-30')
    a,g=features(raw[raw['경매일자']<=cutoff],markets[markets['경매일자']<=cutoff])
    for item in c.ITEMS:
        cols=bundles[item]['market_panel'];u=f[(f.item==item)&(f['경매일자']<=cutoff)].sort_values('경매일자');v=a[a.item==item].sort_values('경매일자')
        assert np.allclose(u[cols],v[cols],equal_nan=True)
        checks.append(dict(item=item,prefix_invariant=True,features=len(cols)))
    f.to_csv(OUT/'features.csv',index=False);c.writejson(OUT/'feature_groups.json',bundles)
    c.writejson(OUT/'feature_causality_verification.json',checks)
    protocol=dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),script_sha256=c.sha(__file__),
        source_sha256=c.sha(SOURCE/'national_ifs.csv'),market_source_sha256=c.sha(SOURCE/'clean_markets.csv'),features_sha256=c.sha(OUT/'features.csv'),
        target='unchanged: endpoint price 7 subsequent observations ahead is >=20% higher',folds=c.FOLDS,
        test='2026H1 repeatedly inspected; retrospective experiment',selection='pooled past OOF AP; threshold pooled past OOF F1, highest threshold on ties',
        planned_configurations=specs(),feature_bundles=bundles,
        settings=dict(SVM=dict(C=[.1,1,10],gamma='scale',class_weight='balanced'),
            XGBoost=dict(rounds=300,depth=3,eta=.03,min_child_weight=10,reg_lambda=10,subsample=1,colsample_bytree=1),
            ranking=dict(objectives=['rank:pairwise','rank:map'],queries=['all training origins for one crop','calendar quarter of origin'],pair_method='mean',pairs_per_sample=8,
                scale='training-score empirical CDF, (count<=score+1)/(n_train+1); not event probability'),
            CatBoost=dict(rounds=350,depth=4,learning_rate=.04,l2_leaf_reg=10),interval_edges=[[-0.0,.2],[-.2,-.1,0.,.1,.2,.4]],
            interval_target='observed future fractional return bins, trained MultiClass; sum classes >=.2; no synthetic labels',return_target='log(future_price/current_price)',
            chronos=dict(models=['amazon/chronos-bolt-tiny','amazon/chronos-bolt-mini'],contexts=[64,256],prediction_length=7,
                inputs='raw national price; original observation order; prefix ends at origin',scores=['quantile_tail','median_return'],
                quantiles=[.1,.2,.3,.4,.5,.6,.7,.8,.9],quantile_policy='sort horizon7 values; linear inverse CDF clipped to .1/.9 tails',
                inference_only=True,settings=16,score_evaluations=32)),
        rules=['No label/value/date changes, resampling or fabricated observations','No fitting of feature transforms on validation/test','No eval_set or test early stopping',
            'Models, intervals, contexts and policies frozen before fitting; failed attempts retained','Ranking is an adaptation to ordering dates, not original retrieval-task reproduction',
            'Chronos pretraining corpus overlap with these public prices cannot be independently ruled out; external foundation benchmark, not clean historical deployment proof'],seed=c.SEED)
    c.writejson(p,protocol);print('PREPARED',len(specs()),'trained configurations +32 Chronos score evaluations',flush=True)

def predict(train,valid,cols,name,variant=0):
    assert train.future_date.max()<valid['경매일자'].min()
    stamp=key(dict(config=CURRENT,train=train['경매일자'].astype(str).tolist(),valid=valid['경매일자'].astype(str).tolist()))
    folder=OUT/'fits'/stamp;folder.mkdir(parents=True,exist_ok=True)
    imp=SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True)
    x=imp.fit_transform(train[cols]);z=imp.transform(valid[cols]);y=train.spike_label.astype(int).to_numpy();scaler=None;cdf=None
    if name=='SVM_RBF':
        scaler=StandardScaler().fit(x);x=scaler.transform(x);z=scaler.transform(z)
        est=SVC(C=[.1,1,10][variant],gamma='scale',class_weight='balanced',probability=False,random_state=c.SEED).fit(x,y)
        score=est.decision_function(z)
    elif name.startswith('XGB'):
        from xgboost import XGBClassifier,XGBRanker
        common=dict(n_estimators=300,max_depth=3,learning_rate=.03,min_child_weight=10,reg_lambda=10,subsample=1,colsample_bytree=1,n_jobs=2,random_state=c.SEED,tree_method='hist')
        if name=='XGBoostBinary':
            est=XGBClassifier(**common,objective='binary:logistic',scale_pos_weight=min((y==0).sum()/max(y.sum(),1),20)).fit(x,y)
            score=est.predict_proba(z)[:,1]
        else:
            qid=np.zeros(len(train),dtype=int) if name.endswith('All') else train['경매일자'].dt.to_period('Q').astype('int64').to_numpy()
            assert np.all(np.diff(qid)>=0)
            est=XGBRanker(**common,objective='rank:map' if 'MAP' in name else 'rank:pairwise',lambdarank_pair_method='mean',lambdarank_num_pair_per_sample=8).fit(x,y,qid=qid)
            cdf=np.sort(est.predict(x));score=(np.searchsorted(cdf,est.predict(z),side='right')+1)/(len(cdf)+1)
    else:
        from catboost import CatBoostClassifier,CatBoostRegressor
        common=dict(iterations=350,depth=4,learning_rate=.04,l2_leaf_reg=10,verbose=False,thread_count=2,random_seed=c.SEED,allow_writing_files=False)
        if name=='CatBoostBinary':
            est=CatBoostClassifier(**common,loss_function='Logloss',auto_class_weights='Balanced').fit(x,y);score=est.predict_proba(z)[:,1]
        elif name=='CatBoostReturn':
            target=np.log(train.future_price.to_numpy()/train['가격_원kg'].to_numpy())
            est=CatBoostRegressor(**common,loss_function='RMSE').fit(x,target);score=est.predict(z)
        else:
            edges=[0.,.2] if name.endswith('3') else [-.2,-.1,0.,.1,.2,.4]
            returns=train.future_price.to_numpy()/train['가격_원kg'].to_numpy()-1
            labels=np.searchsorted(edges,returns,side='right');event_start=edges.index(.2)+1
            est=CatBoostClassifier(**common,loss_function='MultiClass').fit(x,labels)
            score=est.predict_proba(z)[:,np.asarray(est.classes_)>=event_start].sum(axis=1)
    assert np.isfinite(score).all()
    joblib.dump(dict(estimator=est,imputer=imp,scaler=scaler,cdf=cdf,model=name,cols=cols,variant=variant),folder/'model.joblib')
    valid[['경매일자']+cols].to_csv(folder/'replay_inputs.csv',index=False)
    np.save(folder/'predictions.npy',score)
    c.writejson(folder/'record.json',dict(config=CURRENT,train_n=len(train),valid_n=len(valid),train_target_max=str(train.future_date.max()),valid_origin_min=str(valid['경매일자'].min()),
        training_sha256=hashlib.sha256(pd.util.hash_pandas_object(train[cols+['spike_label','future_price']],index=False).values.tobytes()).hexdigest(),model_sha256=c.sha(folder/'model.joblib')))
    return score

def run(stage):
    protocol=load(OUT/'frozen_protocol.json');assert protocol['script_sha256']==c.sha(__file__);assert protocol['features_sha256']==c.sha(OUT/'features.csv')
    f=pd.read_csv(OUT/'features.csv',parse_dates=['경매일자','future_date']);groups=load(OUT/'feature_groups.json')
    c.OUT=OUT;c.predict=predict;rows=[];errors=[]
    for spec in specs():
        if stage=='ranking' and not spec['model'].startswith('XGBRank'):continue
        if stage=='other' and spec['model'].startswith('XGBRank'):continue
        CURRENT.clear();CURRENT.update(spec)
        try:
            row=c.experiment(f[f.item==spec['item']].copy(),groups[spec['item']][spec['tag']],spec['model'],spec['tag'],spec['variant']);rows.append(row)
        except Exception as exc:
            errors.append(dict(**spec,error=str(exc),traceback=traceback.format_exc()));print('FAILED',spec,str(exc),flush=True)
        pd.DataFrame(rows).to_csv(OUT/f'{stage}_metrics.csv',index=False)
        c.writejson(OUT/f'{stage}_failures.json',errors)
    print('COMPLETED',stage,len(rows),'failed',len(errors),flush=True)

def download():
    from huggingface_hub import HfApi,snapshot_download
    records=[];WEIGHTS.mkdir(exist_ok=True,parents=True)
    for model in ['tiny','mini']:
        repo=f'amazon/chronos-bolt-{model}';info=HfApi().model_info(repo)
        folder=WEIGHTS/model
        snapshot_download(repo,revision=info.sha,local_dir=folder,allow_patterns=['config.json','model.safetensors','README.md'])
        records.append(dict(model=repo,revision=info.sha,files={p.name:c.sha(p) for p in folder.iterdir() if p.is_file()},path=str(folder)))
    c.writejson(OUT/'chronos_weights_manifest.json',records)

def chronos():
    import torch
    from chronos import BaseChronosPipeline
    torch.set_num_threads(2);torch.manual_seed(c.SEED)
    protocol=load(OUT/'frozen_protocol.json');assert protocol['script_sha256']==c.sha(__file__)
    f=pd.read_csv(SOURCE/'national_ifs.csv',parse_dates=['경매일자','future_date']);rows=[]
    manifests=load(OUT/'chronos_weights_manifest.json');origin_count=0
    for manifest in manifests:
        size=manifest['model'].split('-')[-1]
        for filename,sha in manifest['files'].items():assert c.sha(Path(manifest['path'])/filename)==sha
        pipe=BaseChronosPipeline.from_pretrained(manifest['path'],device_map='cpu',torch_dtype=torch.float32,local_files_only=True)
        for context in [64,256]:
            for item in c.ITEMS:
                spec=dict(item=item,model=f'ChronosBolt_{size}',context=context);folder=OUT/'chronos'/key(spec);folder.mkdir(exist_ok=True,parents=True)
                if (folder/'metrics.json').exists():rows.extend(load(folder/'metrics.json'));continue
                started=time.time();g=f[f.item==item].sort_values('경매일자').reset_index(drop=True);price=g['가격_원kg'].to_numpy()
                folds=list(c.slices(g));train=g[g.spike_label.notna()&(g.future_date<='2025-12-31')];test=g[g.spike_label.notna()&(g['경매일자']>='2026-01-01')];folds.append(('test',train,test))
                indices=sorted(set(int(i) for _,_,b in folds for i in b.observation_index));forecasts=[]
                for begin in range(0,len(indices),64):
                    batch=indices[begin:begin+64];inputs=[torch.tensor(price[max(0,i-context+1):i+1],dtype=torch.float32) for i in batch]
                    quantiles,_=pipe.predict_quantiles(inputs,prediction_length=7,quantile_levels=[.1,.2,.3,.4,.5,.6,.7,.8,.9])
                    forecasts.append(quantiles[:,6,:].numpy())
                raw=np.concatenate(forecasts);q=np.sort(raw,axis=1);lookup={i:z for i,z in zip(indices,q)}
                outputs=[]
                for label,a,b in folds:
                    p=b[['경매일자','future_date','spike_label','future_price','가격_원kg','observation_index']].copy();p['fold']=label
                    qq=np.stack([lookup[int(i)] for i in p.observation_index]);levels=np.arange(.1,1,.1)
                    p['quantile_tail']=[1-np.interp(1.2*current,z,levels,left=.1,right=.9) for current,z in zip(p['가격_원kg'],qq)]
                    p['median_return']=qq[:,4]/p['가격_원kg'].to_numpy()-1
                    p['predicted_price']=qq[:,4]
                    for j in range(9):p[f'q{j+1}']=qq[:,j]
                    outputs.append(p)
                outputs=pd.concat(outputs,ignore_index=True);outputs.to_csv(folder/'forecasts.csv',index=False)
                results=[]
                for policy in ['quantile_tail','median_return']:
                    oof=outputs[outputs.fold!='test'].copy();test=outputs[outputs.fold=='test'].copy();threshold=c.threshold(oof.spike_label,oof[policy])
                    err=test.predicted_price-test.future_price
                    row=dict(**spec,tag=f'context{context}_{policy}',variant=0,scope='national',h=7,tau=.2,policy=policy,artifact=folder.name,
                        threshold=threshold,oof_n=len(oof),oof_ap=c.metrics(oof.spike_label,oof[policy],threshold)['average_precision'],
                        **c.metrics(test.spike_label,test[policy],threshold),price_mae=float(err.abs().mean()),price_rmse=float(np.sqrt(np.mean(err**2))),seconds=time.time()-started)
                    results.append(row);rows.append(row)
                np.savez_compressed(folder/'quantiles.npz',raw=raw,sorted=q,indices=np.array(indices))
                # Re-run an origin in isolation and with truncated raw history.
                i=indices[-1];qq,_=pipe.predict_quantiles([torch.tensor(price[:i+1][-context:],dtype=torch.float32)],prediction_length=7,quantile_levels=[.1,.2,.3,.4,.5,.6,.7,.8,.9])
                error=float(np.max(np.abs(np.sort(qq[0,6].numpy())-lookup[i])))
                assert np.allclose(np.sort(qq[0,6].numpy()),lookup[i],rtol=1e-4,atol=.01)
                c.writejson(folder/'verification.json',dict(origin_count=len(indices),max_history_used='origin itself',isolated_replay_max_absolute_error=error,raw_quantile_crossing_rows=int(np.any(np.diff(raw,axis=1)<0,axis=1).sum()),weights_revision=manifest['revision']))
                c.writejson(folder/'metrics.json',results);pd.DataFrame(rows).to_csv(OUT/'chronos_metrics.csv',index=False)
                origin_count+=len(indices);print('CHRONOS',spec,'origins',len(indices),'seconds',round(time.time()-started,1),flush=True)
    pd.DataFrame(rows).to_csv(OUT/'chronos_metrics.csv',index=False);print('CHRONOS COMPLETE',len(rows),'score evaluations',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','download','ranking','other','chronos']);args=parser.parse_args()
    {'prepare':prepare,'download':download,'ranking':lambda:run('ranking'),'other':lambda:run('other'),'chronos':chronos}[args.stage]()
