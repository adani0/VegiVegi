"""Question-driven unsupervised t-SNE/UMAP sensitivity; no outcome-driven tuning.

Run from project scripts/. Existing cleaned market panel is the sole raw input.
Future +7/+20% labels are metadata only, never embedding features.
"""
from pathlib import Path
import os,sys,json,hashlib,time,itertools
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS']:
    os.environ[key]='1'
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'.deps'))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import sklearn,umap
from sklearn.preprocessing import StandardScaler,RobustScaler
from sklearn.impute import SimpleImputer
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE,trustworthiness
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import silhouette_score
from threadpoolctl import threadpool_limits

OUT=ROOT/'model_results/m2_manifold_followup_v01_20261102'
ITEMS=['배추','무','양파','대파']; EN=dict(zip(ITEMS,['Cabbage','Radish','Onion','Green onion']))
SEEDS=[42,2026,20261102]
COLORS=['#205493','#d89427','#6c9749','#b25570']

def savecsv(df,name):df.to_csv(OUT/name,index=False,encoding='utf-8-sig')
def neighbors(x,k=10):return NearestNeighbors(n_neighbors=k+1).fit(x).kneighbors(x,return_distance=False)[:,1:]
def overlap(a,b):return float(np.mean([len(set(x)&set(y))/len(x) for x,y in zip(a,b)]))
def normalize(values,fit_mask):
    # Clip thresholds and scalers are fixed using <=2025 data for daily states.
    fit=values.loc[fit_mask];lo=fit.quantile(.01);hi=fit.quantile(.99)
    bounded=values.clip(lo,hi,axis=1)
    imp=SimpleImputer(strategy='median');z=imp.fit_transform(bounded.loc[fit_mask])
    scaler=StandardScaler().fit(z)
    return scaler.transform(imp.transform(bounded)),{'lower':lo.to_dict(),'upper':hi.to_dict(),'mean':scaler.mean_.tolist(),'scale':scaler.scale_.tolist()}

def daily_states(clean):
    national=clean.groupby(['품목명','경매일자'],as_index=False).agg(volume=('거래물량_kg','sum'),amount=('거래금액_원','sum'),markets=('도매시장코드','nunique'))
    national['price']=national.amount/national.volume
    share=clean.merge(national[['품목명','경매일자','volume']],on=['품목명','경매일자'])
    share['share']=share['거래물량_kg']/share.volume
    share['logprice']=np.log(share['가격_원kg'])
    extra=share.groupby(['품목명','경매일자']).agg(hhi=('share',lambda s:(s*s).sum()),market_log_dispersion=('logprice','std')).reset_index()
    national=national.merge(extra,on=['품목명','경매일자'])
    output=[]
    for item,g in national.groupby('품목명'):
        g=g.sort_values('경매일자').copy();p=g.price;v=g.volume
        for lag in [1,3,7,14]:g[f'return_{lag}']=np.log(p/p.shift(lag))
        for w in [7,28]:
            g[f'price_vs_mean_{w}']=np.log(p/p.rolling(w,min_periods=w).mean())
            g[f'volatility_{w}']=g.return_1.rolling(w,min_periods=w).std()
        g['volume_vs_mean_28']=np.log(v/v.rolling(28,min_periods=28).mean())
        g['volume_return_7']=np.log(v/v.shift(7))
        g['volume_cv_28']=v.rolling(28,min_periods=28).std()/v.rolling(28,min_periods=28).mean()
        g['market_fraction']=g.markets/32
        g['future_return']=p.shift(-7)/p-1
        g['label']=np.where(g.future_return.notna(),(g.future_return>=.2).astype(float),np.nan)
        g['future_date']=g['경매일자'].shift(-7)
        g['item_en']=EN[item]
        g['obs_index']=np.arange(len(g))
        output.append(g)
    daily=pd.concat(output,ignore_index=True)
    features=[f'return_{k}' for k in [1,3,7,14]]+[f'{base}_{w}' for w in [7,28] for base in ['price_vs_mean','volatility']]+['volume_vs_mean_28','volume_return_7','volume_cv_28','market_fraction','hhi','market_log_dispersion']
    # No exclusion based on future outcomes. Fixed past warm-up only.
    daily=daily[daily.obs_index>=28].reset_index(drop=True)
    values=daily[features].replace([np.inf,-np.inf],np.nan)
    fit=daily['경매일자']<pd.Timestamp('2026-01-01')
    x,protocol=normalize(values,fit)
    # Equal, deterministic coverage per crop; no label-based sampling.
    idx=np.concatenate([np.linspace(0,len(g)-1,min(400,len(g)),dtype=int)+g.index.min() for _,g in daily.groupby('품목명',sort=False)])
    daily=daily.iloc[idx].reset_index(drop=True);x=x[idx]
    return daily,x,features,protocol

def corrected_profiles(clean):
    rows=[]
    for (item,code,name),g in clean.groupby(['품목명','도매시장코드','도매시장명']):
        g=g.sort_values('경매일자');p=g.set_index('경매일자')['가격_원kg'];v=g['거래물량_kg']
        if len(g)<365:continue
        # Calendar one-day return: missing market days never bridged as one day.
        daily=p.reindex(pd.date_range(p.index.min(),p.index.max(),freq='D'))
        r=np.log(daily/daily.shift(1));r7=np.log(daily/daily.shift(7))
        row=dict(품목명=item,item_en=EN[item],market=name,code=code,n=len(g),log_volume=np.log1p(v.median()),price=p.median(),volatility=r.std(),relative_iqr=(p.quantile(.75)-p.quantile(.25))/p.median(),ret7_std=r7.std(),volume_cv=v.std()/v.mean(),price_volume_corr=np.log(g['가격_원kg']).corr(np.log(v)))
        for q in range(1,5):row[f'quarter_{q}']=p[p.index.quarter==q].median()/p.median()
        rows.append(row)
    frame=pd.DataFrame(rows)
    features=['relative_iqr','volatility','ret7_std','volume_cv','price_volume_corr']+[f'quarter_{q}' for q in range(1,5)]
    # Dimensionless pattern features: omit absolute price/volume, future outcomes/weather.
    x,protocol=normalize(frame[features],pd.Series(True,index=frame.index))
    return frame,x,features,protocol

def plot_views(meta,coords,name,colorspec):
    fig,axes=plt.subplots(2,3,figsize=(12,7),layout='constrained')
    for row,method in enumerate(['TSNE','UMAP']):
        z=coords[method]
        for col,kind in enumerate(colorspec):
            ax=axes[row,col]
            if kind=='item':
                for item,c in zip(ITEMS,COLORS):
                    mask=meta['품목명'].eq(item);ax.scatter(*z[mask].T,s=13,alpha=.65,c=c,label=EN[item],linewidths=0)
                ax.legend(fontsize=7,frameon=False,loc='best')
            elif kind=='future_event':
                ax.scatter(*z.T,c='#bfc6ce',s=10,alpha=.45,linewidths=0)
                mask=meta.label.eq(1);ax.scatter(*z[mask].T,c='#b23a34',s=22,marker='x',linewidths=.7,label='Future +7/+20%')
                ax.legend(fontsize=7,frameon=False)
            else:
                val=meta[kind];vmin,vmax=val.quantile([.02,.98])
                im=ax.scatter(*z.T,c=val,cmap='viridis',vmin=vmin,vmax=vmax,s=14,alpha=.8,linewidths=0)
                fig.colorbar(im,ax=ax,shrink=.75)
            ax.set_title(f'{method}: '+kind.replace('_',' '),fontsize=11);ax.set_xticks([]);ax.set_yticks([])
    fig.savefig(OUT/(name+'.png'),dpi=180);fig.savefig(OUT/(name+'.pdf'));plt.close(fig)

def run_view(name,meta,x,features,protocol):
    original_nn=neighbors(x);allrows=[];embeddings={};nn_cache={}
    for seed in SEEDS:
        candidates=[('PCA','2 components',lambda:PCA(2,random_state=seed).fit_transform(x))]
        for perplexity in [10,30,50]:
            candidates.append(('TSNE',f'p{perplexity}',lambda p=perplexity:TSNE(n_components=2,perplexity=p,init='pca',learning_rate='auto',n_iter=1000,random_state=seed,n_jobs=1).fit_transform(x)))
        for k,dist in [(10,.1),(30,.1),(30,.5)]:
            candidates.append(('UMAP',f'n{k}_d{dist}',lambda k=k,d=dist:umap.UMAP(n_neighbors=k,min_dist=d,n_components=2,random_state=seed,n_jobs=1).fit_transform(x)))
        for method,param,fit in candidates:
            started=time.time();z=fit();nn=neighbors(z);embeddings[(method,param,seed)]=z;nn_cache[(method,param,seed)]=nn
            row=dict(view=name,method=method,parameters=param,seed=seed,n=len(x),features=len(features),trustworthiness_10=trustworthiness(x,z,n_neighbors=10),neighbor_recall_10=overlap(original_nn,nn),elapsed_seconds=time.time()-started)
            # Labels only describe the fixed projection; not used for selection.
            row['same_item_neighbor_fraction']=np.mean(meta['품목명'].to_numpy()[nn]==meta['품목명'].to_numpy()[:,None])
            if 'label' in meta:
                valid=meta.label.notna(); row['event_silhouette']=silhouette_score(z[valid],meta.loc[valid,'label'])
            allrows.append(row);print(name,method,param,seed,round(row['trustworthiness_10'],3),flush=True)
    results=pd.DataFrame(allrows);savecsv(results,name+'_metrics.csv')
    summary=results.groupby(['view','method','parameters']).agg(trust_mean=('trustworthiness_10','mean'),trust_sd=('trustworthiness_10','std'),neighbor_recall=('neighbor_recall_10','mean'),same_item_fraction=('same_item_neighbor_fraction','mean')).reset_index()
    stability=[]
    for (method,param),g in results.groupby(['method','parameters']):
        stability.append(dict(method=method,parameters=param,seed_neighbor_overlap=np.mean([overlap(nn_cache[(method,param,a)],nn_cache[(method,param,b)]) for a,b in itertools.combinations(SEEDS,2)])))
    summary=summary.merge(pd.DataFrame(stability),on=['method','parameters']);savecsv(summary,name+'_summary.csv')
    # Declared neutral defaults; never choose parameters using future-label separation.
    default={'PCA':'2 components','TSNE':'p30','UMAP':'n30_d0.1'}
    selected={m:embeddings[(m,param,42)] for m,param in default.items()}
    for method,z in selected.items():meta[[method+'_1',method+'_2']]=z
    savecsv(meta,name+'_coordinates.csv')
    (OUT/(name+'_feature_protocol.json')).write_text(json.dumps(dict(features=features,normalization=protocol,projection='unsupervised; no label input; fixed default plot seed42/p30/n30/min_dist.1'),ensure_ascii=False,indent=2),encoding='utf-8')
    # Multi-setting view: all settings shown, no aesthetic cherry-picking.
    fig,axes=plt.subplots(2,3,figsize=(11,6),layout='constrained')
    configs=[('TSNE',f'p{q}') for q in [10,30,50]]+[('UMAP',f'n{k}_d{d}') for k,d in [(10,.1),(30,.1),(30,.5)]]
    for ax,(method,param) in zip(axes.flat,configs):
        z=embeddings[(method,param,42)]
        for item,c in zip(ITEMS,COLORS):
            mask=meta['품목명'].eq(item);ax.scatter(*z[mask].T,s=9,alpha=.65,c=c,linewidths=0)
        ax.set_title(method+' '+param,fontsize=10);ax.set_xticks([]);ax.set_yticks([])
    fig.savefig(OUT/(name+'_parameter_grid.png'),dpi=160);plt.close(fig)
    return summary,selected

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    source=ROOT/'model_results/m2_workflow/03_cleaning/clean_market_panel.csv'
    clean=pd.read_csv(source,parse_dates=['경매일자']).rename(columns={'품목명':'품목명'})
    assert (clean['거래물량_kg']>0).all() and (clean['거래금액_원']>0).all()
    results=[]
    for name,build in [('market_patterns',corrected_profiles),('daily_states',daily_states)]:
        meta,x,features,protocol=build(clean);savecsv(pd.concat([meta.reset_index(drop=True),pd.DataFrame(x,columns=['X_'+f for f in features])],axis=1),name+'_inputs.csv')
        summary,coords=run_view(name,meta,x,features,protocol);results.append(summary)
        if name=='market_patterns':plot_views(meta,coords,name+'_explanatory',['item','log_volume','volatility'])
        else:plot_views(meta,coords,name+'_explanatory',['item','return_7','future_event'])
    combined=pd.concat(results);savecsv(combined,'all_summaries.csv')
    (OUT/'manifest.json').write_text(json.dumps(dict(source=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),seeds=SEEDS,sklearn=sklearn.__version__,umap=umap.__version__,purpose='descriptive EDA only, no classifier results',future_outcomes_used_in_X=False,sampling='daily <=400 evenly spaced observations per item, independent of future label',default_plot='seed42, TSNE perplexity30, UMAP neighbors30 min_dist0.1',limitations=['whole-period unsupervised embedding; not out-of-sample prediction','overlapping windows cause temporal dependence','daily normalization fit <=2025; profile normalization whole period','event colors are post-hoc annotation only']),ensure_ascii=False,indent=2),encoding='utf-8')
    print(combined.to_string(index=False),flush=True)

if __name__=='__main__':
    with threadpool_limits(limits=1):main()
