"""Report the fixed M2 hypothesis checks; never ranks/selects a new winner."""
from pathlib import Path
import json,csv,shutil,zipfile,hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'model_results/m2_eda_validation_20261126_v01'
d=pd.read_csv(OUT/'per_crop_metrics.csv');m=pd.read_csv(OUT/'macro_metrics.csv');e=pd.read_csv(OUT/'paired_effects.csv')
v=json.loads((OUT/'verification.json').read_text())
labels={'price_no_calendar':'가격 이력만','price_weekday_holiday':'가격+요일·공휴일','price_calendar':'가격+요일·공휴일+연간 계절','price_calendar_deviation':'+과거 같은 달 평균 대비 가격','plus_volume_raw':'+거래량·참여시장수','plus_volume_log':'+거래량 수준 로그변환','plus_volume_relative':'+거래량 절대수준 제외','plus_market_composition':'+시장 가격분산·점유 구성'}
bundles=list(labels)
inventory=[
['집계 방식','기존 완료','물량가중/단순평균의 차이·저거래일을 계산함','rerun_20261125_v01/eda/aggregation_quality.csv','전국 거래가격은 총금액/총물량으로 정의. 단순평균은 다른 표적이므로 AP 우열만으로 결정하지 않음'],
['PCA에서 거래 규모 지배','기존 탐색 완료 / 예측 보강','원본·로그·규모제외 PCA/군집을 재실행했고, 이번에는 거래량 입력 제거·로그변환도 비교','rerun_20261125_v02/eda/cluster_conditions.json','PCA 모양이 달라지는 것과 예측이 개선되는 것은 별개'],
['같은 품목·계절 특성','기존 탐색 완료 / 예측 대조군 누락 보강','9→5변수 이웃 비교는 있었으나 연간 계절 변수만 뺀 예측 대조군은 확인되지 않아 이번 실행','rerun_20261125_v01/eda/season_ablation.csv','연간 계절·요일/공휴일·과거 같은 달 편차를 분리'],
['품목별 대 통합','기존 일부 완료 / 조건 통일 보강','기존 품목별/통합 및 품목별 경보기준 결과는 있음. 이번 같은 입력에서 분리·통합·품목×계절 상호작용 비교','rerun_20261125_v01/pooled_per_crop_thresholds.csv','통합도 품목별 AP·F1과 품목별 OOF 경보기준으로 평가'],
['입력 추가 ablation','기존 완료 / 누락 요인 보강','기본 39/63/67개, 외부 다섯 입력은 있음. 계절과 거래량 변환을 별도 통제','paper_tables_20261126_v01/table_4_2_latest_delta_ap.csv','외부 입력은 이미 완료된 동일 조건 표를 재사용; 새 모델군 추가 안 함'],
['PCA·t-SNE·UMAP','기존 완료','42투영, seed/설정 민감도, 원공간 이웃 보존·계절 제외·군집 k2~6','rerun_20261125_v02/eda/verification.json','전체기간 군집 좌표를 예측 입력으로 쓰지 않음'],
['희소 급등·경보 기준','기존 완료','분기별 양성 원점과 OOF 경보 기준, 저시장수/저거래량 원점 필터 실험','rerun_20261125_v01/sensitivity_metrics.csv','모든 품목 같은 절차; 양파만 다른 평가법을 쓰지 않음'],
['군집과 미래 급등','기존 탐색 완료 / 과장 금지','날짜 상태 그림에서 미래 급등이 흩어짐을 확인','rerun_20261125_v02/eda/daily_states_inputs.csv','그림만으로 군집 경보가 항상 실패한다고 결론낼 수 없음. 이번 기본 예측 ablation으로 연구 설계를 검증'],
]
with (OUT/'m2_evidence_inventory.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.writer(f);w.writerow(['M2 주장','점검 결과','확인·보강 내용','기존 출처(model_results 상대경로)','해석 범위']);w.writerows(inventory)

def md(frame):
 cols=list(frame);out=['| '+' | '.join(cols)+' |','| '+' | '.join(['---']*len(cols))+' |']
 for row in frame.itertuples(index=False,name=None):out.append('| '+' | '.join(f'{x:.4f}' if isinstance(x,(float,np.floating)) else str(x) for x in row)+' |')
 return '\n'.join(out)

table=pd.DataFrame({'입력':[labels[b] for b in bundles]})
for model,title in [('LogisticRegression','로지스틱'),('HistGradientBoosting','부스팅')]:
 for s,st in [('separate','품목별'),('pooled_crop_indicator','통합')]:
  a=m[(m.model==model)&(m.structure==s)].set_index('bundle')
  table[title+' '+st]=[a.loc[b,'average_precision'] for b in bundles]
effect=e[e.question!='pooling'].groupby(['question','model','structure']).agg(평균_AP차이=('delta_ap','mean'),개선_품목수=('delta_ap',lambda x:int((x>1e-12).sum()))).reset_index()
effect.to_csv(OUT/'effects_macro.csv',index=False)
ep=e[e.question=='annual_season_calendar'][['model','structure','item','delta_ap','delta_f1']]

text="""# M2 EDA 검증 점검과 추가 실험 — 2026-11-26

원본 논문·소스·기존 실험은 보존했다. 이미지의 ‘모델이 너무 많음 / 개별 분석 뒤 계절성을 넣은 기본 비교 / ablation 확인’ 의견에 맞춰 기존 기록을 점검하고 빠진 대조군을 실행했다.

## 점검 결론

**EDA 자체와 외부 입력 ablation은 이미 실행돼 있었다. 그러나 ‘계절 변수를 넣어서 예측이 나아졌는가’를 직접 확인하는 제거 대조군은 부족했다.** 기존의 9변수→5변수 비교는 그림·원공간 이웃의 변화이며 급등 예측 성능 실험이 아니다. 품목별·통합 비교는 있었지만 입력이 풍부한 구성 중심이었고, 이번에는 같은 원점·정답으로 계절·거래량·품목 구성을 분리했다.

새 알고리즘은 추가하지 않았다. 기존 **로지스틱 회귀와 히스토그램 그래디언트 부스팅 두 종류**만 고정해 비교했다. 각 구성에서 하이퍼파라미터를 탐색하지 않았다. 34개 모형–입력–구조 블록, 136개 품목별 평가이며 시간분할을 위한 실제 학습은 총 492회다. ‘모델 492종’이 아니다.

## 1. 기존에 했던 것과 이번에 보강한 것

"""+md(pd.DataFrame(inventory,columns=['M2 주장','점검 결과','확인·보강 내용','출처','해석 범위']))+"""

## 2. 이번 비교 조건

- 전국 물량가중 가격의 **7관측일 뒤 +20%** 정답을 그대로 유지했다. 품목별 시험 148원점씩, 총 592원점이다.
- 2024Q4~2025Q4 다섯 분기의 확장 학습. 학습 정답일이 검증 시작일을 넘는 원점은 제외했다. 최종 학습 정답은 2025-12-31까지다.
- 시험 원점 2026-01-01~06-22, 정답은 06-30까지다. 모든 대안의 시험 원점·정답 동일성을 해시로 확인했다.
- 경보 기준은 **각 품목의 과거 OOF F1**으로 정했다. 통합 모델도 품목마다 같은 방식으로 기준을 정했다. AP는 네 품목 AP의 동일 비중 평균이며 서로 다른 점수를 합친 pooled AP가 아니다.
- 품목별 모델은 네 개를 따로 학습한다. 통합은 품목 지시변수를 넣고 하나를 학습한다. 통합에서는 품목별 기울기·절편을 자유롭게 두는 정도와 균형 가중치의 모집단도 달라지므로 ‘공유’의 단일 원인을 분리한 인과 실험으로 해석하지 않는다.
- 연간 계절은 year_sin/cos·월·분기다. 요일·공휴일은 별도 대조군으로 남겼다. 과거 같은 달 평균 대비 편차도 추가 효과를 따로 본다.
- 거래량 로그 대안은 원래 구성에 있던 현재 log_volume을 유지하고 원단위 시차·이동평균·표준편차에 log1p를 적용한다. 절대수준 제외는 참여시장수와 거래량 변화율·비율을 유지한다. 이들은 한 변수만 바꾼 실험이 아니라 명시한 정보 묶음 비교다.
- 날씨·수입·월보·전체기간 군집·미래 정답을 입력에 추가하지 않았다. 이미 확인한 시험 기간이므로 후향적 설명이며 새로운 미관측 기간의 일반화 검증은 아니다.

## 3. 직접 확인한 평균 시험 AP

"""+md(table)+"""

가격+연간 계절 구성은 기존 최신 표의 고정 기본 모형과 일치한다(로지스틱 0.3497, 부스팅 0.2291). 과거 같은 달 평균 대비 가격 편차만 더한 품목별 로지스틱 0.3516은 새로 관찰한 고정 구성의 값이며, 시험 결과를 보고 새 최종 모형으로 선택하지 않았다.

## 4. 무엇을 확인했는가

**연간 계절성:** 요일·공휴일을 남긴 대조군에서 연간 계절을 추가하면 품목별 로지스틱은 0.2436→0.3497(+0.1061), 부스팅은 0.1624→0.2291(+0.0667)이다. 반면 단순 통합에서는 각각 0.2988→0.2697, 0.1770→0.1739로 낮아졌다. 따라서 ‘계절성이 예측에 도움이 될 수 있고 품목별 적용 방식이 중요하다’는 해석은 보강되지만, 모든 품목·구성에서 향상됐다는 주장은 할 수 없다. 품목별 차이는 아래에 적었다.

"""+md(ep)+"""

**품목 분리·통합:** 가격+달력+같은 달 편차에서 품목별 AP는 0.3516/0.2416, 단순 통합은 0.2439/0.1668이다(로지스틱/부스팅). 통합에 품목×달력·편차 상호작용을 추가하면 0.3431/0.1942로 올라가지만 각각 품목별보다 낮다. 같은 품목끼리 모인 EDA에서 출발한 ‘품목 특성을 따로 반영하자’는 설계가 이 조건에서 지지된다. 단순 통합을 항상 열등하다고 일반화하지 않는다.

**거래량:** 품목별 가격+달력+편차에 거래량·시장수를 더하면 로지스틱 0.3516→0.2861, 부스팅 0.2416→0.2326으로 낮아졌다. 그러나 통합 부스팅에서는 0.1668→0.2132로 올랐다. 따라서 거래량 제거가 언제나 옳다는 결론은 아니다.

**로그변환:** 거래량 수준을 로그로 바꾸면 품목별 로지스틱 0.2861→0.2674로 낮아졌다. 부스팅은 원본과 예측·지표가 동일했다. 히스토그램 트리의 순위 기반 분할에서는 단조변환이 같은 분할을 만들 수 있다. PCA에서 로그변환이 규모 지배를 줄였다는 관찰을 ‘예측 성능 향상’으로 옮겨 쓰면 안 된다.

**시장 구성:** 거래량 포함 구성에 시장 가격분산·최대 점유율·HHI를 더하면 품목별 로지스틱은 0.2861→0.2787로 감소하고 부스팅은 0.2326→0.2605로 증가했다. 입력 추가 효과는 모형에 따라 달랐다.

## 5. 외부 입력 ablation은 이미 있음

최신 동일 조건 표 `paper_tables_20261126_v01/table_4_2_latest_delta_ap.csv`를 확인했다. m1_full 대비 AP 차이는 산지 과거 기상 네 모형 모두 음수, IFS 네 모형 모두 양수, 수입 네 모형 모두 음수, 월보는 두 양수·두 음수, 전체 결합은 랜덤 포레스트만 양수였다. 이 실험을 다시 늘려 돌리지 않았다. 시점 가정·작은 양성 수·같은 시험의 반복 사용 한계는 유지한다.

## 6. 논문에 남기기 좋은 범위

주 결과는 **품목별 기본 모델 → 연간 계절성 제거/추가 → 품목 통합 및 품목×계절 반영 → 거래량/시장 구성 추가 효과**로 정리할 수 있다. 외부 입력은 이미 있는 별도 ablation 표를 활용하면 된다. 다양한 추가 알고리즘은 부록으로 옮기고, PCA·t-SNE·UMAP의 모든 설정도 탐색 검증 부록으로 두는 편이 목적에 맞는다.

삽입 가능한 문장:

> M2 탐색에서 나타난 품목별 계절 차이를 예측 실험으로 확인하기 위해 두 기본 모형을 고정하고 입력 묶음을 제거·추가하였다. 요일과 공휴일을 유지한 상태에서 연간 계절 정보를 추가하자 품목별 모형의 평균 시험 AP는 두 모형 모두 높아졌으나, 단순 통합 모형에서는 낮아졌다. 통합 모형에 품목과 계절 정보의 상호작용을 추가하면 일부 성능을 회복하였다. 거래량과 시장 구성의 추가 결과는 모형 및 공유 방식에 따라 달랐다. 따라서 계절성과 품목별 이질성을 반영하는 설계의 필요성은 확인되지만, 입력 확대나 통합의 일관된 우위를 주장할 수는 없다.

이 문장은 후향적 고정 구성 비교의 기술적 요약이다. 통계적 유의성·새 기간 우위를 입증했다고 쓰지 않는다. 독립 급등 에피소드 평가나 실제 공표일 감사는 여전히 별도 과제다. 원본 논문에는 아직 이 새 실험을 덮어쓰지 않았다.

## 파일

`per_crop_metrics.csv`: 모든 품목 성능. `macro_metrics.csv`: 평균. `paired_effects.csv`: 같은 품목의 AP·OOF AP·F1 변화. `effects_macro.csv`: 평균 변화와 개선 품목 수. `runs/`: 각 구성의 OOF·시험 점수·예측·입력 목록. `protocol.json`: 실행 전 정의. `verification.json`: 날짜·정답·원본 해시 확인. `ablation_ap.png`: 설명용 비교 그림.
"""
(OUT/'RESULTS_KO.md').write_text(text,encoding='utf-8')
fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained')
english=['Price history','+ Weekday/holidays','+ Annual season','+ Past same-month deviation','+ Volume and market counts','Volume levels log1p','Remove volume levels','+ Market composition']
for ax,(model,title) in zip(axes,[('LogisticRegression','Logistic regression'),('HistGradientBoosting','Histogram gradient boosting')]):
 for s,st,offset,color in [('separate','Separate',-.18,'#245980'),('pooled_crop_indicator','Pooled',.18,'#b76b41')]:
  a=m[(m.model==model)&(m.structure==s)].set_index('bundle');ax.barh(np.arange(8)+offset,[a.loc[b,'average_precision'] for b in bundles],height=.34,label=st,color=color)
 ax.set_yticks(range(8),english);ax.invert_yaxis();ax.set_xlim(0,.42);ax.set_xlabel('Macro test AP (four crops)');ax.set_title(title);ax.legend();ax.grid(axis='x',alpha=.15)
fig.suptitle('M2 hypotheses: fixed-model input ablation / identical 2026 test origins\nRows 5-8 are alternative volume/market bundles added to row 4',fontsize=12)
fig.savefig(OUT/'ablation_ap.png',dpi=170);fig.savefig(OUT/'ablation_ap.pdf');plt.close(fig)

# Validate the prior delivery is intact, then package only this new supplement.
prior=ROOT/'deliverables/PAPER_REVIEW_20261126'
manifest=json.loads((prior/'manifest.json').read_text())
assert all(hashlib.sha256((prior/p).read_bytes()).hexdigest()==x['sha256'] for p,x in manifest['files'].items())
v['previous_paper_delivery_hashes_unchanged']=True
(OUT/'verification.json').write_text(json.dumps(v,ensure_ascii=False,indent=2))
dest=ROOT/'deliverables/M2_EDA_VALIDATION_20261126_v01';dest.mkdir(parents=True,exist_ok=True)
for p in OUT.iterdir():
 if p.is_file():shutil.copy2(p,dest/p.name)
for name in ['m2_eda_validation_20261126.py','m2_eda_validation_report_20261126.py']:shutil.copy2(Path(__file__).parent/name,dest/name)
archive=dest.with_suffix('.zip')
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
 for p in dest.iterdir():
  if p.is_file():z.write(p,p.relative_to(dest.parent))
 for p in (OUT/'runs').rglob('*'):
  if p.is_file():z.write(p,Path(dest.name)/p.relative_to(OUT))
with zipfile.ZipFile(archive) as z:assert z.testzip() is None
print(json.dumps({'status':'passed','per_crop_evaluations':len(d),'blocks':len(m),'fits':v['total_fit_count'],'zip':str(archive),'zip_bytes':archive.stat().st_size,'originals_unchanged':True}))
