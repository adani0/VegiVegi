import sys,os
from pathlib import Path
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
ROOT=Path(r'\\wsl.localhost\Ubuntu\home\danu\codex_projects\agri_price_spike_pcs')
sys.path.insert(0,str(ROOT/'scripts'))
import run_m2_manifold_followup as m
import numpy as np,pandas as pd,json,itertools
from sklearn.manifold import TSNE,trustworthiness
from sklearn.metrics import silhouette_score
from threadpoolctl import threadpool_limits
import matplotlib.pyplot as plt
out=m.OUT
rows=[];original=[]
with threadpool_limits(limits=1):
 for name in ['market_patterns','daily_states']:
  data=pd.read_csv(out/(name+'_inputs.csv'));x=data.filter(regex='^X_').to_numpy();nn=m.neighbors(x)
  original.append(dict(view=name,n=len(data),same_item_neighbor_fraction=np.mean(data['품목명'].to_numpy()[nn]==data['품목명'].to_numpy()[:,None]),item_silhouette=silhouette_score(x,data.item_en)))
  zs={};nns={}
  for seed in m.SEEDS:
   z=TSNE(n_components=2,perplexity=30,init='random',learning_rate='auto',n_iter=1000,random_state=seed,n_jobs=1).fit_transform(x)
   zs[seed]=z;nns[seed]=m.neighbors(z)
   rows.append(dict(view=name,seed=seed,init='random',trust=trustworthiness(x,z,n_neighbors=10),neighbor_recall=m.overlap(nn,nns[seed])))
  stability=np.mean([m.overlap(nns[a],nns[b]) for a,b in itertools.combinations(m.SEEDS,2)])
  for r in rows:
   if r['view']==name:r['seed_overlap']=stability
pd.DataFrame(rows).to_csv(out/'tsne_random_init_sensitivity.csv',index=False)
pd.DataFrame(original).to_csv(out/'original_space_diagnostics.csv',index=False)
summ=pd.read_csv(out/'all_summaries.csv');daily=pd.read_csv(out/'daily_states_coordinates.csv');profile=pd.read_csv(out/'market_patterns_coordinates.csv')
pd.read_csv(out/'market_patterns_inputs.csv').groupby('item_en')[['volatility','ret7_std','relative_iqr','volume_cv','quarter_1','quarter_2','quarter_3','quarter_4']].median().to_csv(out/'crop_pattern_feature_medians.csv')
# Presentation-oriented panels use identical coordinates with explicit coloring.
fig,axes=plt.subplots(1,2,figsize=(10.4,3.3),layout='constrained')
for ax,method in zip(axes,['TSNE','UMAP']):
 for item,c in zip(m.ITEMS,m.COLORS):
  g=profile[profile['품목명']==item];ax.scatter(g[method+'_1'],g[method+'_2'],s=26,c=c,alpha=.85,label=m.EN[item],linewidths=0)
 ax.set_title('t-SNE' if method=='TSNE' else 'UMAP',fontsize=12);ax.set_xticks([]);ax.set_yticks([])
axes[0].legend(fontsize=8,frameon=False,ncol=2)
fig.savefig(out/'profile_slide.pdf');fig.savefig(out/'profile_slide.png',dpi=180);plt.close(fig)
fig,axes=plt.subplots(1,3,figsize=(11,3.3),layout='constrained')
z=daily[['UMAP_1','UMAP_2']].to_numpy()
for item,c in zip(m.ITEMS,m.COLORS):
 mask=daily['품목명'].eq(item);axes[0].scatter(*z[mask].T,s=9,c=c,alpha=.65,label=m.EN[item],linewidths=0)
axes[0].legend(fontsize=7,frameon=False);axes[0].set_title('Crop (color only)',fontsize=11)
im=axes[1].scatter(*z.T,s=9,c=daily.return_7,cmap='viridis',vmin=-.4,vmax=.4,linewidths=0);fig.colorbar(im,ax=axes[1],shrink=.7);axes[1].set_title('Past 7-observation log return',fontsize=11)
axes[2].scatter(*z.T,s=7,c='#c5cad0',alpha=.4,linewidths=0);mask=daily.label.eq(1);axes[2].scatter(*z[mask].T,s=15,c='#ae3a35',marker='x',linewidths=.65);axes[2].set_title('Future +7 / +20% (red crosses)',fontsize=11)
for ax in axes:ax.set_xticks([]);ax.set_yticks([])
fig.savefig(out/'daily_slide.pdf');fig.savefig(out/'daily_slide.png',dpi=180);plt.close(fig)
# Original raw profiles as a reference: one fixed original baseline, no target selection.
old=pd.read_csv(ROOT/'model_results/m2_dimension_reduction/market_item_embeddings.csv')
meta={'품목명','item_en','도매시장코드','도매시장명','관측일수','PCA1','PCA2','TSNE1','TSNE2','UMAP1','UMAP2','cluster','hierarchical_cluster'}
from sklearn.preprocessing import RobustScaler
oldx=RobustScaler().fit_transform(old[[c for c in old if c not in meta]])
oldrows=[]
for name,cols in [('PCA',['PCA1','PCA2']),('TSNE',['TSNE1','TSNE2']),('UMAP',['UMAP1','UMAP2'])]:
 z=old[cols].to_numpy();oldrows.append(dict(view='legacy_profiles',method=name,n=len(old),features=oldx.shape[1],trust=trustworthiness(oldx,z,n_neighbors=10),neighbor_recall=m.overlap(m.neighbors(oldx),m.neighbors(z))))
pd.DataFrame(oldrows).to_csv(out/'legacy_reference_metrics.csv',index=False)
chosen=summ[((summ.method=='PCA')|(summ.method.eq('TSNE')&summ.parameters.eq('p30'))|(summ.method.eq('UMAP')&summ.parameters.eq('n30_d0.1')))]
def table(df,cols):
 return '| '+' | '.join(cols)+' |\n| '+' | '.join(['---']*len(cols))+' |\n'+'\n'.join('| '+' | '.join(f'{r[c]:.4f}' if isinstance(r[c],(float,np.floating)) else str(r[c]) for c in cols)+' |' for _,r in df.iterrows())
report='''# t-SNE·UMAP 후속 EDA 결과 (2026-11-02)

## 질문과 변경

기존 분석은 전기간 시장·품목 125개 × 14변수로, 거래량 수준·급등비율·기상 상관이 포함되어 있었다. 이번 분석은 예측 입력의 차이를 설명할 수 있도록 두 분석 단위를 비교했다.

1. **시장·품목 패턴 125개 × 9변수**: 절대 가격·거래량, 미래 급등비율, 기상 변수를 제외. 상대 가격 IQR, 연속 1·7달력일 수익률 표준편차, 거래량 변동계수, 가격·거래량 상관, 분기별 가격 비율 사용. 휴장일을 건너뛴 변화를 1일 변화로 계산하지 않음.
2. **전국 품목·날짜 상태 1,600개 × 14변수**: 1·3·7·14관측 로그변화율, 이동평균 대비 가격, 변동성, 상대 거래량, 거래량 변화·변동, 시장 수·집중도·시장 간 가격 분산. 28관측 준비기간 후 품목당 균등 간격 400행을 추출. 미래 급등 여부와 무관하게 표본을 선택함.

시장 패턴은 전기간 기술적 요약이다. 날짜별 상태의 1·99% 절단 및 표준화 기준은 2025년 말 이전 자료에서 산출했다. 투영 자체는 전체 표본의 사후 EDA이므로 미래 예측 실험과 구분한다.

## 동일 입력에서의 차원 축소 비교

기본 그림은 t-SNE perplexity=30 / PCA 초기화, UMAP n_neighbors=30·min_dist=0.1, seed=42로 사전 고정했다. 표는 seed 42·2026·20261102의 평균이다. 품목이나 미래 정답을 분리하도록 튜닝하지 않았다.

'''+table(chosen,['view','method','trust_mean','neighbor_recall','same_item_fraction','seed_neighbor_overlap'])+'''

Trustworthiness는 투영에서 부적절한 이웃이 유입되는 정도를 평가한다(1에 가까울수록 유리). 이웃 보존율은 원래 10개 이웃 중 투영 후에도 유지되는 비율이다. 예측 정확도를 의미하지 않는다.

## 도출한 결과

- 시장 규모를 제외한 패턴에서도 품목별 근접 구조가 나타남. 품목별 계절성과 변동 특성이 시장 간 차이를 설명할 가능성을 시사함. 이웃 보존율은 PCA보다 비선형 투영에서 높음.
- 같은 품목 이웃 비율은 투영에서 확대될 수 있음. 분리된 섬이나 집단 사이의 거리만으로 독립적인 시장 유형을 확정하지 않음. 기존 원본과 피처가 다르므로 두 그림의 모양 차이를 알고리즘 개선 효과로 해석하지 않음.
- 날짜별 상태에서는 과거 모멘텀과 가격 변동의 연속적 흐름이 나타남. 미래 급등은 비급등과 중첩되어 있어, 저차원에서 명확히 분리되는 단일 급등 군집은 확인되지 않음.
- 따라서 품목별 계절·상대 변동 피처를 유지할 근거는 강화되지만, UMAP/t-SNE 좌표 자체의 예측 성능 개선은 검증하지 않음. 모델의 새로운 피처로 자동 투입하지 않음.

## 설정·초기화 민감도

t-SNE perplexity=10·30·50, UMAP (이웃 수, min_dist)=(10,0.1)·(30,0.1)·(30,0.5)를 각 3 seed로 비교했다. PCA 초기화가 고정되는 작은 표본에서 seed 반복이 사실상 동일할 수 있어, t-SNE random 초기화 3회도 별도 실행했다.

'''+table(pd.DataFrame(rows),['view','seed','trust','neighbor_recall','seed_overlap'])+'''

UMAP의 촘촘한 모양 자체를 성능으로 간주하지 않으며, 모든 설정의 결과를 parameter_grid.png에 보존했다.

## 해석상의 제한과 모델링 연결

- 125개 시장·품목 및 날짜별 이동구간은 서로 독립인 표본이 아님. 이웃에는 인접 날짜와 같은 품목이 포함될 수 있음.
- 분기별 요약은 2.5년 자료의 계절성을 반영하며 장기 일반화 근거는 아님.
- 미래 +7관측/+20% 정답은 결과 색상 표시와 기술적 Silhouette 계산에만 사용. 피처·표본 추출·설정 선택에는 사용하지 않음.
- 예측 입력으로 사용할 경우 새 학습구간별 적합 및 UMAP transform을 별도 검증해야 함. t-SNE의 일반적인 fit_transform 결과는 신규 날짜의 고정 변환기로 취급하지 않음.
- 시장별 모델은 가격 수준보다 상대 변동·계절 특성을 비교하고, 통합 모델은 품목 효과를 반영하는 비교가 적절함. 실제 성능 개선 여부는 기존 시간순·정답 확정 기준의 평가에서 확인해야 함.

## 재실행

`python scripts/run_m2_manifold_followup.py`

기본 결과는 위 코드로 재현되며 추가 초기화 비교·요약 그림 생성 스크립트도 함께 보존했다. 기존 슬라이드와 실험 파일은 변경하지 않았다.

## 방법 확인용 문서 (슬라이드에는 미표기)

- https://scikit-learn.org/stable/modules/generated/sklearn.manifold.TSNE.html
- https://umap-learn.readthedocs.io/en/latest/parameters.html
'''
(out/'RESULTS.md').write_text(report,encoding='utf-8')
print(chosen.to_string(index=False));print(pd.DataFrame(original).to_string(index=False));print(pd.DataFrame(rows).to_string(index=False));print(daily.groupby('item_en').label.agg(['count','sum']).to_string())
