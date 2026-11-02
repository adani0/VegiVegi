from pathlib import Path
import sys,os
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import run_m2_manifold_followup as m
import pandas as pd,numpy as np
from sklearn.metrics import silhouette_score
from threadpoolctl import threadpool_limits
d=pd.read_csv(m.OUT/'market_patterns_inputs.csv')
full=list(d.filter(regex='^X_').columns);rows=[]
with threadpool_limits(limits=1):
 for name,cols in [('all_9',full),('without_quarterly_ratios',[c for c in full if 'quarter_' not in c]),('quarterly_ratios_only',[c for c in full if 'quarter_' in c])]:
  x=d[cols].to_numpy();nn=m.neighbors(x)
  rows.append(dict(features=name,n_features=len(cols),original_same_item_neighbor_fraction=np.mean(d['품목명'].to_numpy()[nn]==d['품목명'].to_numpy()[:,None]),item_silhouette=silhouette_score(x,d.item_en)))
pd.DataFrame(rows).to_csv(m.OUT/'feature_ablation_original_space.csv',index=False)
report=m.OUT/'RESULTS.md'
t=report.read_text(encoding='utf-8')
t+='\n## 계절 요약 변수의 기여 확인\n\n| 입력 | 변수 수 | 원공간 동일 품목 이웃 비율 | 품목 Silhouette |\n|---|---:|---:|---:|\n'
for r in rows:t+=f"| {r['features']} | {r['n_features']} | {r['original_same_item_neighbor_fraction']:.3f} | {r['item_silhouette']:.3f} |\n"
t+='\n동일 품목 분리는 투영 모양이 아닌 원공간에서도 확인했다. 이 절제 비교는 기술적 구조 분석이며 분류·예측 성능 비교가 아니다.\n'
report.write_text(t,encoding='utf-8')
print(pd.DataFrame(rows).to_string(index=False))
