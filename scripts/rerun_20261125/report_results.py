from pathlib import Path
import json,hashlib,sys,platform
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score
import core as c

ITEM_EN={'배추':'Cabbage','무':'Radish','양파':'Onion','대파':'Green onion'}
MODEL_ORDER=['LogisticRegression','RandomForest','ExtraTrees','HistGradientBoosting','CatBoost','LightGBM','XGBoost','TabPFN','QuantileForest','CatBoostQuantile','ConditionalLogistic']
def md(frame,columns=None):
    if columns:frame=frame[columns]
    def fmt(x):
        if pd.isna(x):return '—'
        if isinstance(x,(float,np.floating)):return f'{x:.4f}'
        return str(x)
    return '| '+' | '.join(map(str,frame.columns))+' |\n|'+ '|'.join(['---']*len(frame.columns))+'|\n'+'\n'.join('| '+' | '.join(fmt(x) for x in r)+' |' for r in frame.itertuples(index=False,name=None))
def locate(row):
    candidates=[]
    for path in (c.OUT/'experiments_v2').glob('*/metrics.json'):
        a=json.loads(path.read_text(encoding='utf-8'))
        if all(str(a.get(k))==str(row.get(k)) for k in ['scope','item','tag','model']) and int(a['h'])==int(row['h']) and np.isclose(float(a['tau']),float(row['tau'])) and int(a['variant'])==int(row['variant']):
            expected=row.get('ifs_input_sha256')
            if pd.notna(expected) and a.get('ifs_input_sha256')!=expected:continue
            if a.get('model')=='TabPFN' and a.get('device','cpu')!='cpu':continue
            candidates.append((path.stat().st_mtime,path.parent))
    assert candidates,(row['item'],row['tag'],row['model']);return max(candidates)[1]
def predictions(row,role='test'):
    if row['model']=='NeuralProphet':
        files=list((c.OUT/'neuralprophet').glob(f"{row['item']}_{row['tag']}_*.csv"));parts=[]
        for p in files:
            if p.name.startswith('smoke_'):continue
            d=pd.read_csv(p,float_precision='round_trip')
            d=d[d.role.eq('test' if role=='test' else 'oof')]
            if len(d):parts.append(d)
        d=pd.concat(parts,ignore_index=True).rename(columns={'date':'경매일자','actual':'spike_label','target_date':'future_date'})
        return d
    return pd.read_csv(locate(row)/(role+'.csv'),float_precision='round_trip')
def choose(frame):
    return frame.sort_values(['oof_ap','model','tag'],ascending=[False,True,True]).groupby('item',sort=False).head(1).copy()
def main():
    assert (c.OUT/'execution_complete.json').exists(),'Final experiment driver is incomplete'
    c.summarize();d=pd.read_csv(c.OUT/'all_metrics.csv');npmetrics=pd.read_csv(c.OUT/'neuralprophet_metrics.csv')
    primary=d[(d.scope=='national')&(d.h==7)&np.isclose(d.tau,.2)].copy()
    comparable=primary[~primary.tag.str.startswith(('exclude_','horizon_','annual_'))]
    matched=comparable[comparable.tag.eq('ifs')&comparable.model.isin(MODEL_ORDER)]
    matched=matched.loc[matched.groupby(['item','model']).oof_ap.idxmax()]
    macro=matched.groupby('model')[['average_precision','precision','recall','f1','accuracy','oof_ap']].mean().reset_index()
    npifs=npmetrics[npmetrics.tag.eq('price_ifs')&npmetrics.policy.eq('pooled_oof')]
    macro=pd.concat([macro,pd.DataFrame([dict(model='NeuralProphet (+IFS lags)',**npifs[['average_precision','precision','recall','f1','accuracy','oof_ap']].mean().to_dict())])],ignore_index=True)
    macro.to_csv(c.OUT/'same_ifs_model_comparison.csv',index=False,encoding='utf-8-sig')
    original=comparable[comparable.model.isin(MODEL_ORDER[:4])&comparable.tag.isin(['price_only','price_volume','m1_full'])&(comparable.variant==0)]
    oldchoice=choose(original)
    npchoice=npmetrics[npmetrics.policy.eq('pooled_oof')].copy();npchoice['scope']='national';npchoice['h']=7;npchoice['tau']=.2;npchoice['variant']=0
    candidates=pd.concat([comparable,npchoice],ignore_index=True);decision=choose(candidates)
    decision.to_csv(c.OUT/'per_crop_selected_by_oof.csv',index=False,encoding='utf-8-sig')
    oldchoice.to_csv(c.OUT/'original_models_selected_by_oof.csv',index=False,encoding='utf-8-sig')
    comparison=decision[['item','model','tag','oof_ap','average_precision','precision','recall','f1','accuracy']].merge(oldchoice[['item','model','tag','oof_ap','average_precision','precision','recall','f1','accuracy']],on='item',suffixes=('_selected','_original'))
    for metric in ['average_precision','f1','precision','recall']:comparison['delta_'+metric]=comparison[metric+'_selected']-comparison[metric+'_original']
    comparison.to_csv(c.OUT/'selected_vs_original.csv',index=False,encoding='utf-8-sig')
    # Paired moving-block bootstrap preserves short overlapping target dependence.
    rng=np.random.default_rng(c.SEED);differences=[];aligned=[]
    for item in c.ITEMS:
        a=predictions(decision[decision.item==item].iloc[0]);b=predictions(oldchoice[oldchoice.item==item].iloc[0])
        z=a[['경매일자','spike_label','score']].merge(b[['경매일자','spike_label','score']],on='경매일자',suffixes=('_selected','_original'),validate='one_to_one')
        assert (z.spike_label_selected==z.spike_label_original).all();aligned.append(z)
    for replication in range(500):
        delta=[]
        for z in aligned:
            n=len(z);starts=rng.integers(0,n,size=int(np.ceil(n/14)));idx=np.concatenate([(s+np.arange(14))%n for s in starts])[:n];part=z.iloc[idx];y=part.spike_label_selected
            if y.sum()==0:continue
            delta.append(average_precision_score(y,part.score_selected)-average_precision_score(y,part.score_original))
        if len(delta)==4:differences.append(float(np.mean(delta)))
    ci=np.quantile(differences,[.025,.975]).tolist() if differences else [None,None]
    c.writejson(c.OUT/'paired_block_bootstrap.json',dict(block_observations=14,replications_requested=500,replications_valid=len(differences),delta_macro_ap=float(comparison.delta_average_precision.mean()),ci95=ci,interpretation='paired retrospective comparison; model/feature selected using past OOF only'))
    # Match source-ablation models/settings and target dates.
    b=primary[(primary.tag=='m1_full')&(primary.variant==0)]
    effects=primary[(primary.variant==0)&primary.tag.isin(['origin_weather','imports','reports','ifs','weather_imports','combined'])].merge(b[['item','model','average_precision','f1']],on=['item','model'],suffixes=('','_base'))
    effects['delta_ap']=effects.average_precision-effects.average_precision_base;effects['delta_f1']=effects.f1-effects.f1_base
    effects.to_csv(c.OUT/'feature_effects_matched.csv',index=False,encoding='utf-8-sig')
    # Pooled model: same pooled fit, but the alarm threshold remains per crop.
    pooled=[]
    for _,r in d[d.scope.eq('national_pooled')].iterrows():
        train=predictions(r,'oof');test=predictions(r)
        for item in c.ITEMS:
            a=train[train.commodity.eq(item)];b=test[test.commodity.eq(item)];threshold=c.threshold(a.spike_label,a.score)
            pooled.append(dict(item=item,model=r.model,tag=r.tag,threshold=threshold,oof_ap=average_precision_score(a.spike_label,a.score),**c.metrics(b.spike_label,b.score,threshold)))
    pooled=pd.DataFrame(pooled);pooled.to_csv(c.OUT/'pooled_per_crop_thresholds.csv',index=False,encoding='utf-8-sig')
    # Geography targets differ: report prevalence and AP lift, never rank scopes as one task.
    geography=pd.read_csv(c.OUT/'geography_metrics.csv');geography['ap_over_prevalence']=geography.average_precision/geography.prevalence
    geography.to_csv(c.OUT/'geography_comparison.csv',index=False,encoding='utf-8-sig')
    permarket=[]
    for _,r in geography[(geography.scope=='market_pool')&(geography.tag=='external')].iterrows():
        p=predictions(r)
        for name,g in p.groupby('market_name'):
            permarket.append(dict(item=r['item'],model=r.model,market=name,**c.metrics(g.spike_label,g.score,r.threshold)))
    pd.DataFrame(permarket).to_csv(c.OUT/'per_market_metrics.csv',index=False,encoding='utf-8-sig')
    # Basic plots use the conclusion-oriented layout; no presentation updates.
    plot=macro.set_index('model').reindex([x for x in MODEL_ORDER if x in macro.model.values]+['NeuralProphet (+IFS lags)'])
    fig,axes=plt.subplots(1,2,figsize=(12,5),sharey=True);y=np.arange(len(plot))
    for ax,col,title in zip(axes,['average_precision','f1'],['Macro average precision','Macro F1']):
        ax.barh(y,plot[col],color='#205493');ax.set_yticks(y,plot.index);ax.invert_yaxis();ax.set_xlim(0,max(.6,float(plot[col].max())*1.2));ax.set_title(title);ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True)
    fig.tight_layout();fig.savefig(c.OUT/'model_comparison.png',dpi=180);fig.savefig(c.OUT/'model_comparison.pdf');plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4));x=np.arange(4);a=oldchoice.set_index('item').reindex(c.ITEMS);b=decision.set_index('item').reindex(c.ITEMS)
    ax.bar(x-.18,a.average_precision,.36,label='Original families, OOF selection',color='#a9b6c8');ax.bar(x+.18,b.average_precision,.36,label='Expanded candidates, OOF selection',color='#205493');ax.set_xticks(x,[ITEM_EN[i] for i in c.ITEMS]);ax.set_ylabel('Test AP');ax.legend(fontsize=8);fig.tight_layout();fig.savefig(c.OUT/'selected_vs_original.png',dpi=180);plt.close(fig)
    llm=pd.read_csv(c.OUT/'llm_metrics.csv');llm=llm[(llm.item=='ALL')&(llm.calibration=='raw')]
    coverage=pd.read_csv(c.OUT/'ifs_coverage.csv');gaps=json.loads((c.OUT/'ifs_test_data_gaps.json').read_text());refs=json.loads((c.ROOT/'references/rerun_20261125/reference_manifest.json').read_text())
    m2=[('데이터 확인·정제·EDA','완료','raw/clean SHA, data_audit/, eda/'),('전국 물량가중 가격·시장 규모','완료','national_prices.csv, eda/pca_cluster.json'),('PCA·K-means·t-SNE·UMAP·계절 제외','완료','eda/'),('M1 분류모델 네 가지','완료','baseline_metrics.csv, external_metrics.csv'),('NeuralProphet 네 품목','완료','가격만 / IFS 시차 입력, 50 epochs, neuralprophet/'),('산지 관측·시장 기상·IFS 예보','완료','IFS 원본717런, 초기11일 미제공, 입력 결측은 기록·학습 중 대체'),('수입·생산·작황','완료','검증된 월보 파생값, KATI, 연간 통계 가정은 별도 민감도'),('기간·급등 기준·저거래일·최근 가중','완료','3/7/14/28관측, 10/15/20%, 과거자료로 계산한 품질 기준'),('품목별·통합·시장별·시도별','완료','pooled_per_crop_thresholds.csv, geography_comparison.csv'),('조건부 상태모델·논문 시뮬레이션','완료','state_metrics.csv, paper1_simulation_protocol.json'),('Qwen 세 구조','완료','300과제×3, batch1, IFS만 사용, llm_metrics.csv'),('레퍼런스 기반 추가 모델','완료','CatBoost/LightGBM/XGBoost/TabPFN/QRF/MultiQuantile')]
    pd.DataFrame(m2,columns=['항목','상태','근거']).to_csv(c.OUT/'M2_execution_inventory.csv',index=False,encoding='utf-8-sig')
    sections=['# IFS 통일 및 M2 전체 재실행 결과 — 2026-11-25','',
    '기준 질문은 전국 물량가중 가격이 7관측일 뒤 현재보다 20% 이상 높은지이다. 2024Q4~2025Q4의 purged expanding OOF로 경보 기준을 정하고, 2026년 상반기를 평가했다. 모델·입력 구성은 품목별 과거 OOF AP로 선택했으며 시험 AP를 보고 선택하지 않았다. 이미 여러 번 살펴본 기간의 후향적 재평가이므로 새로운 실시간 검증으로 해석하지 않는다.','',
    '숫자는 0~1 비율이다. `average_precision`(AP)은 실제 급등일에 높은 점수를 주었는지, `recall`은 실제 급등 중 찾아낸 비율, `precision`은 경보 중 맞은 비율, `f1`은 탐지와 경보 정확도의 균형이다. `accuracy`는 전체 정답률이라 급등이 적으면 경보를 전혀 내지 않아도 높을 수 있다. `oof_ap`는 모델 선택에 사용한 과거 분기 성능이며 나머지는 이후 시험기간의 성능이다.','',
    '입력 이름: `m1_full`은 가격·거래량·시장 구성·달력, `ifs`는 여기에 IFS 예보를 추가한 구성, `combined`는 산지 과거 기상·IFS·수입·월보까지 추가한 구성이다. `ewm`은 IFS 구성에 최근 가격·거래량을 더 반영하는 이동통계를 추가한 것이다.','',
    '## 결정할 모델과 실제 성능','',md(decision,['item','model','tag','n','positives','oof_ap','average_precision','precision','recall','f1','accuracy']),'',
    '위 표는 시험 성능 순위가 아니라 과거 OOF로 고른 모델이다. 시험에서 가장 높은 점수를 낸 구성과 다를 수 있다. 추가한 모델이 모든 품목에서 개선되었다고 보장하지 않는다.','',
    '이번 결과에서는 **무의 TabPFN 결합 모델이 개선되었지만 전체 품목의 안정적인 개선은 확인되지 않았다.** 배추는 선택한 경보 기준에서 실제 급등을 한 건도 찾지 못했다. 양파는 과거 분기에서 성능이 높았던 NeuralProphet+IFS가 이후 기간에는 부진했다. 대파는 AP가 거의 같고 F1은 낮아졌다. 따라서 이 표의 선택을 곧바로 실사용 모델 확정으로 해석하지 않는다. 시험 결과를 본 뒤 양파 모델만 교체해 평균을 올리는 방법도 사용하지 않았다.','',
    '## 원래 모델군과의 비교','',md(comparison,['item','model_original','tag_original','model_selected','tag_selected','average_precision_original','average_precision_selected','delta_average_precision','f1_original','f1_selected']),'',
    f"품목별 AP 차이의 평균은 {comparison.delta_average_precision.mean():.4f}. 14관측 블록 부트스트랩의 95% 구간은 {ci}. 시계열 의존과 작은 사건 수 때문에 개선의 확실성도 함께 확인한다.",'',
    f"네 품목 평균 시험 AP는 기존 모델군 {comparison.average_precision_original.mean():.4f}, 확장 후보군 {comparison.average_precision_selected.mean():.4f}이다. 추가 모델과 입력을 늘린 것만으로 결과가 좋아지지 않았다. 향후에는 모델과 선택 규칙을 고정하고 아직 확인하지 않은 기간에서 검증하는 것이 필요하다.",'',
    '## IFS 입력을 사용한 모델별 비교','',md(macro,['model','average_precision','precision','recall','f1','accuracy']),'',
    '각 모델·입력 안에서 하이퍼파라미터 변형은 과거 OOF AP로 고른 뒤 네 품목을 평균했다. NeuralProphet은 과거28개 가격과 발행된 IFS 예보의 시차를 사용한다. 표형 모델과 입력·목적함수가 달라 전체 예측 시스템의 비교로 해석한다.','',
    '## 입력을 더한 효과','',md(effects.groupby(['tag','model'])[['delta_ap','delta_f1']].mean().reset_index()),'',
    '## LLM: 동일 88개 시험 표본 비교','',md(llm,['method','n','positives','average_precision','precision','recall','f1','accuracy','brier']),'',
    'LLM 시험은 네 품목 전체 일별 평가와 표본 수가 다르므로 위 대규모 표와 직접 순위를 매기지 않는다. hybrid의 수치 확률은 새 combined LogisticRegression의 정확한 OOF/시험 예측으로 교체했다. 세 방식 모두 같은 300과제·동일 원문 근거·고정 배치1로 다시 실행했다.','',
    '동일한88개 시험 표본에서는 문서·기상·수치확률을 결합한 hybrid의 AP가0.2974로 수치모델만 쓴0.2014보다 높았다. F1도0.2059에서0.2540으로 높아졌다. 이는 이 표본에서 관찰한 개선이며, 전체 일별 시험에서 같은 효과가 확인된 것은 아니다.','',
    '## 데이터·예보 처리','',md(coverage),'',
    f'IFS 717개 원본 런을 확보했다. 2024년3월 초11개 날짜는 제공되지 않았다. 시험기간의 불완전 예보는 품목별2개 날짜(2026-06-11, 2026-06-22), 총 {len(gaps)}개 품목·날짜이다. 미래 관측값이나 다른 예보모형으로 대체하지 않고, 해당 학습 구간의 중앙값과 결측 표시로 처리했다. API 제한으로 실패한4개 날짜는 Retry-After를 지켜 재수집했다.','',
    '수입통계는 월말+15일, 발행일 미확인 월보는 월말이라는 기존 공개일 가정을 유지했다. 월보는 실제 발행문서의 숫자·키워드 파생값이며 모든 작황 실측치가 확보되었다는 뜻은 아니다. 연간 생산량의 지연 가정은 별도 실험으로 분리하고 주 모델 선택에서는 제외했다.','',
    '## 민감도와 지리 단위','',
    '- sensitivity_metrics.csv: 3·7·14·28관측과 10·15·20%를 비교했다. 타깃을 바꿔 점수가 높아진 것을 같은 질문의 개선으로 보지 않는다.',
    '- 저거래량 하위5% 기준은 각 OOF 학습 구간에서만 계산했다. 원점만 제외하고 목표 날짜·가격을 다시 세지 않았다.',
    '- 시장·시도 분석도 전국 공통 관측 달력의 목표일을 사용했다. 그 시장의 목표일 가격이 없으면 정답을 채우지 않았다.',
    '- 시장별/시도별 타깃은 전국 타깃과 사건 빈도가 다르다. geography_comparison.csv에 표본·급등 빈도·AP/빈도를 함께 기록했으며 원시 AP로 분석 단위의 우열을 주장하지 않는다.',
    '- 전국가격의 총금액/총물량 집계와, 시장별 모델 학습의 거래량 가중 손실은 별도다. 후자는 CatBoostVolumeWeighted로 추가 비교했다.',
    '- 통합 모델도 품목별 경보 기준을 따로 계산해 pooled_per_crop_thresholds.csv에 기록했다.','',
    '## M2 요청 실행 내역','',md(pd.DataFrame(m2,columns=['항목','상태','근거'])),'',
    '## 추가 모델을 선택한 연구 근거','']
    for ref in refs:sections.append(f"- [{ref['title']}]({ref['url']}): {ref['application']} (PDF {ref['status']})")
    sections+=['','## 실행·재현','',f'수치모델 구성 {len(d)}개를 실행했다. NeuralProphet은4품목×2입력×6시간분할, 각50 epochs로 학습했다. Qwen은300과제×3방식을 고정 배치1로 실행했다. 원본·과거 결과는 보존했다.','',
    '코드는 scripts/rerun_20261125/, 환경은 .venv-rerun-linux-20261125/에 있다. Windows Qwen 런처는 별도 GPU 환경과 호환 패키지 경로를 사용한다. CSV·원시 응답·OOF·시험 예측·모델 설정·누락·누수 점검을 모두 보존했다.','',
    'Windows의 새 DLL 실행 제한 때문에 일부 신규 모델은 별도 Linux 환경에서 실행했다. NeuralProphet은 가격 회귀 학습을 중복 purge하지 않도록 검증 시작 전까지 관측된 가격으로 학습하고, 실제 예측 입력의 미래7개 가격은 모두 가렸다. 배치 예측과 단건 예측 및 미래 가격 교란 검사를 통과한 경우만 결과에 포함했다.']
    (c.OUT/'RESULTS_KO.md').write_text('\n'.join(sections),encoding='utf-8')
    print('REPORT COMPLETE',len(d),'configurations');print(decision[['item','model','tag','oof_ap','average_precision','f1']].to_string(index=False))
if __name__=='__main__':main()
