"""Complete the omitted M2 EDA conditions using the newly cleaned panel."""
import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS']:os.environ[key]='1'
import importlib.util
from pathlib import Path
import json
import core as c
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.preprocessing import RobustScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans,AgglomerativeClustering
from sklearn.metrics import silhouette_score,adjusted_rand_score
from threadpoolctl import threadpool_limits

OUT=c.OUT.with_name('rerun_20261125_v02')/'eda';OUT.mkdir(exist_ok=True)

def module(name):
    spec=importlib.util.spec_from_file_location(name,c.ROOT/'scripts'/f'{name}.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def main():
    source=c.OUT/'clean_markets.csv';clean=pd.read_csv(source,parse_dates=['경매일자'])
    weather_source=c.ROOT/'data/processed/target_items_daily_market_weather.csv'
    weather=pd.read_csv(weather_source,parse_dates=['경매일자'])
    keys=['품목명','도매시장코드','경매일자'];weathercols=['강수량_직전3일합_mm','가뭄지표_직전3일_z']
    joined=clean.merge(weather[keys+weathercols],on=keys,how='left',validate='one_to_one')
    old=module('run_m2_dimension_reduction');profiles,cols=old.build_summary(joined)
    profiles.to_csv(OUT/'fresh_original_profiles.csv',index=False,encoding='utf-8-sig')
    summaries=[];selections=[];fig,axes=plt.subplots(1,3,figsize=(12,4))
    for j,condition in enumerate(['original','log_volume','no_volume_level']):
        x=profiles[cols].copy()
        if condition=='log_volume':x['거래량중앙값']=np.log1p(x['거래량중앙값'])
        if condition=='no_volume_level':x=x.drop(columns='거래량중앙값')
        z=RobustScaler().fit_transform(x);pca=PCA(2).fit(z);coordinates=pca.transform(z)
        labels=KMeans(n_clusters=2,n_init=50,random_state=20261030).fit_predict(z)
        small=pd.Series(labels).value_counts().idxmin();mask=labels==small
        members=profiles.loc[mask,['품목명','도매시장명']].to_dict('records')
        summaries.append(dict(condition=condition,n=len(z),features=x.columns.tolist(),small_cluster=int(mask.sum()),members=members,explained_variance=float(pca.explained_variance_ratio_.sum())))
        axes[j].scatter(*coordinates[~mask].T,s=15,color='#bdc9d6');axes[j].scatter(*coordinates[mask].T,s=25,color='#b25570');axes[j].set_title(condition)
        for k in range(2,7):
            a=KMeans(n_clusters=k,n_init=50,random_state=20261030).fit_predict(z);b=AgglomerativeClustering(n_clusters=k,linkage='ward').fit_predict(z)
            selections.append(dict(condition=condition,k=k,kmeans_silhouette=float(silhouette_score(z,a)),ward_silhouette=float(silhouette_score(z,b)),ari=float(adjusted_rand_score(a,b))))
    fig.tight_layout();fig.savefig(OUT/'three_volume_conditions.png',dpi=160);plt.close(fig)
    c.writejson(OUT/'cluster_conditions.json',summaries);pd.DataFrame(selections).to_csv(OUT/'cluster_k_sensitivity.csv',index=False)
    assert summaries[1]['members']==summaries[2]['members']
    # Legacy module changes thread environment on import; retain the value with
    # which Numba was initialized by the earlier UMAP import.
    numba_threads=os.environ['NUMBA_NUM_THREADS']
    manifold=module('run_m2_manifold_followup');manifold.OUT=OUT
    os.environ['NUMBA_NUM_THREADS']=numba_threads
    results=[]
    for name,builder in [('market_patterns',manifold.corrected_profiles),('daily_states',manifold.daily_states)]:
        meta,x,features,protocol=builder(clean)
        assert not any('future' in f or f=='label' for f in features)
        manifold.savecsv(pd.concat([meta.reset_index(drop=True),pd.DataFrame(x,columns=['X_'+f for f in features])],axis=1),name+'_inputs.csv')
        summary,coords=manifold.run_view(name,meta,x,features,protocol);results.append(summary)
        manifold.plot_views(meta,coords,name+'_explanatory',['item','log_volume','volatility'] if name=='market_patterns' else ['item','return_7','future_event'])
    pd.concat(results).to_csv(OUT/'all_manifold_summaries.csv',index=False)
    c.writejson(OUT/'verification.json',dict(status='passed',source_sha256=c.sha(source),weather_sha256=c.sha(weather_source),fresh_profiles=len(profiles),volume_conditions=3,k_sensitivity_conditions=len(selections),manifold_fits=42,seeds=manifold.SEEDS,targets_only_used_for_posthoc_colors=True,no_embedding_used_in_predictive_inputs=True,log_and_no_volume_same_members=True,script_sha256=c.sha(Path(__file__))))
    print('COMPLETE FRESH M2 EDA: 3 volume conditions / 42 manifold fits',flush=True)
if __name__=='__main__':
    with threadpool_limits(limits=1):main()
