import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS']:os.environ[key]='2'
from pathlib import Path
import sys,json
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.preprocessing import RobustScaler,StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits
import umap
import core as c

def main():
    out=c.OUT/'eda';out.mkdir(exist_ok=True);n=pd.read_csv(c.OUT/'national_prices.csv',parse_dates=['경매일자']);clean=pd.read_csv(c.OUT/'clean_markets.csv',parse_dates=['경매일자'])
    summary=[];frequency=[]
    for item,g in n.groupby('품목명'):
        g=g.sort_values('경매일자');gap=(g.equal_price/g['가격_원kg']-1).abs();dates=(g['경매일자'].shift(-7)-g['경매일자']).dt.days.dropna()
        summary.append(dict(item=item,n=len(g),aggregation_gap_median=float(gap.median()),equal_above_weighted=float((g.equal_price>g['가격_원kg']).mean()),h7_calendar_median=float(dates.median()),h7_calendar_max=float(dates.max()),low_market_days=int((g['참여시장수']<20).sum())))
        for h in [3,7,14,28]:
            for threshold in [.1,.15,.2]:
                r=g['가격_원kg'].shift(-h)/g['가격_원kg']-1;y=r.dropna()>=threshold
                frequency.append(dict(item=item,h=h,threshold=threshold,n=len(y),positives=int(y.sum()),rate=float(y.mean())))
    pd.DataFrame(summary).to_csv(out/'aggregation_quality.csv',index=False,encoding='utf-8-sig');pd.DataFrame(frequency).to_csv(out/'event_frequencies.csv',index=False,encoding='utf-8-sig')
    source=c.ROOT/'model_results/m2_dimension_reduction/market_item_embeddings.csv';d=pd.read_csv(source)
    excluded={'품목명','item_en','도매시장코드','도매시장명','관측일수','PCA1','PCA2','TSNE1','TSNE2','UMAP1','UMAP2','cluster','hierarchical_cluster'};features=[x for x in d if x not in excluded]
    rows=[];fig,axes=plt.subplots(1,2,figsize=(11,4))
    with threadpool_limits(limits=2):
        for j,rep in enumerate(['original','log_volume']):
            x=d[features].copy()
            if j:x['거래량중앙값']=np.log1p(x['거래량중앙값'])
            x=RobustScaler().fit_transform(x);pca=PCA(2).fit(x);z=pca.transform(x);labels=KMeans(n_clusters=2,n_init=50,random_state=20261030).fit_predict(x);small=pd.Series(labels).value_counts().idxmin();mask=labels==small
            axes[j].scatter(*z[~mask].T,c='#bfc9d6',s=15);axes[j].scatter(*z[mask].T,c='#b25570',s=25);axes[j].set_title(rep)
            rows.append(dict(representation=rep,n=len(d),small_cluster=int(mask.sum()),explained_variance=float(pca.explained_variance_ratio_.sum()),members=d.loc[mask,['품목명','도매시장명']].to_dict('records')))
    fig.tight_layout();fig.savefig(out/'pca_cluster.pdf');plt.close(fig);c.writejson(out/'pca_cluster.json',rows)
    # Recompute the corrected, dimensionless nine profiles from the clean panel.
    profiles=[]
    for (item,code,name),g in clean.groupby(['품목명','도매시장코드','도매시장名'] if '도매시장名' in clean else ['품목명','도매시장코드','도매시장명']):
        if len(g)<365:continue
        g=g.sort_values('경매일자');p=g.set_index('경매일자')['가격_원kg'];v=g['거래물량_kg'];day=p.reindex(pd.date_range(p.index.min(),p.index.max(),freq='D'))
        row=dict(item=item,market=name,relative_iqr=(p.quantile(.75)-p.quantile(.25))/p.median(),volatility=np.log(day/day.shift(1)).std(),ret7_std=np.log(day/day.shift(7)).std(),volume_cv=v.std()/v.mean(),price_volume_corr=np.log(g['가격_원kg']).corr(np.log(v)))
        for q in range(1,5):row[f'quarter_{q}']=p[p.index.quarter==q].median()/p.median()
        profiles.append(row)
    d=pd.DataFrame(profiles);cols=[x for x in d if x not in ['item','market']];x=d[cols];x=x.clip(x.quantile(.01),x.quantile(.99),axis=1);x=StandardScaler().fit_transform(x.fillna(x.median()));d.to_csv(out/'corrected_profiles.csv',index=False,encoding='utf-8-sig')
    fig,axes=plt.subplots(2,2,figsize=(12,6));neighbor=[]
    for j,indices in enumerate([list(range(9)),list(range(5))]):
        a=x[:,indices];nn=NearestNeighbors(n_neighbors=11).fit(a).kneighbors(a,return_distance=False)[:,1:]
        neighbor.append(dict(condition=['all9','without_season5'][j],same_item_fraction=float(np.mean(d.item.to_numpy()[nn]==d.item.to_numpy()[:,None]))))
        with threadpool_limits(limits=2):zs=[TSNE(perplexity=30,init='pca',learning_rate='auto',n_iter=1000,random_state=42).fit_transform(a),umap.UMAP(n_neighbors=30,min_dist=.1,random_state=42,n_jobs=1).fit_transform(a)]
        for i,z in enumerate(zs):
            for item,color in zip(c.ITEMS,['#205493','#d89427','#6c9749','#b25570']):
                mask=d.item==item;axes[i,j].scatter(*z[mask].T,c=color,s=12,label=['Cabbage','Radish','Onion','Green onion'][c.ITEMS.index(item)])
            axes[i,j].set_title(['t-SNE','UMAP'][i]+' '+['all9','without season'][j]);axes[i,j].set_xticks([]);axes[i,j].set_yticks([])
    axes[1,1].legend(fontsize=8,loc='best');fig.tight_layout();fig.savefig(out/'seasonal_embedding_comparison.pdf');plt.close(fig)
    pd.DataFrame(neighbor).to_csv(out/'season_ablation.csv',index=False);c.writejson(out/'provenance.json',dict(clean_sha256=c.sha(c.OUT/'clean_markets.csv'),legacy_profile_sha256=c.sha(source),usage='EDA only; none of these full-period profile variables or embeddings enter prediction model inputs'))
    print('EDA COMPLETE',len(clean),len(n),len(d),neighbor,flush=True)
if __name__=='__main__':main()

