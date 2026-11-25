"""Consolidate both rounds and audit the new predictions before reporting."""
import json
import hashlib
import importlib.metadata
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import core as c
from report_results import locate, predictions, md, choose

SOURCE=c.OUT;OUT=SOURCE.with_name('rerun_20261125_v02')

def path_for(row):
    if row['round']=='v01':return locate(row)
    if row['stage']=='ensemble':return OUT/'ensembles'/f"{row['item']}_{row['tag']}_{row['model']}_{int(row['variant'])}"
    identity={k:row[k] for k in ['tag','model','item','scope']};identity.update(variant=int(row['variant']),h=int(row['h']),tau=float(row['tau']))
    if pd.notna(row.get('ifs_input_sha256')):identity['ifs_input_sha256']=row['ifs_input_sha256']
    key=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:16]
    return OUT/'experiments_v2'/key

def pred(row,role='oof'):
    if row['model']=='NeuralProphet':
        a=predictions(row,role)
        if role=='oof':a['fold_start']=a.fold.str.replace('oof_','',regex=False)
    else:a=pd.read_csv(path_for(row)/(role+'.csv'),float_precision='round_trip')
    for column in ['경매일자','future_date']:
        a[column]=pd.to_datetime(a[column])
    return a

def paired_interval(left,right,metric='average_precision'):
    rng=np.random.default_rng(c.SEED);pairs=[]
    for item in c.ITEMS:
        a=pred(left[left['item']==item].iloc[0],'test');b=pred(right[right['item']==item].iloc[0],'test')
        z=a[['경매일자','spike_label','score']].merge(b[['경매일자','spike_label','score']],on='경매일자',suffixes=('_a','_b'),validate='one_to_one')
        assert len(z)==len(a)==len(b);assert (z.spike_label_a==z.spike_label_b).all()
        pairs.append((z,float(left[left['item']==item].iloc[0].threshold),float(right[right['item']==item].iloc[0].threshold)))
    delta=[]
    for _ in range(500):
        diffs=[]
        for z,ta,tb in pairs:
            n=len(z);starts=rng.integers(n,size=int(np.ceil(n/14)));ix=np.concatenate([(s+np.arange(14))%n for s in starts])[:n];b=z.iloc[ix]
            if metric=='f1':diffs.append(c.f1_score(b.spike_label_a,b.score_a>=ta,zero_division=0)-c.f1_score(b.spike_label_a,b.score_b>=tb,zero_division=0))
            elif b.spike_label_a.sum():diffs.append(c.average_precision_score(b.spike_label_a,b.score_a)-c.average_precision_score(b.spike_label_a,b.score_b))
        if len(diffs)==4:delta.append(np.mean(diffs))
    return dict(metric=metric,replications=len(delta),block_observations=14,mean_delta=float(left[metric].mean()-right[metric].mean()),ci95=np.quantile(delta,[.025,.975]).tolist())

def main():
    eda=json.loads((OUT/'eda/verification.json').read_text());assert eda['status']=='passed' and eda['manifold_fits']==42
    for name in ['market_patterns','daily_states']:
        protocol=json.loads((OUT/'eda'/(name+'_feature_protocol.json')).read_text())
        assert not any('future' in value or value=='label' for value in protocol['features'])
    # Original whole-period profiles replicate the M2 descriptive event-rate
    # feature. Only the corrected manifold inputs exclude outcome variables.
    eda.pop('targets_only_used_for_posthoc_colors',None)
    eda['manifold_outcomes_only_used_for_posthoc_colors']=True
    eda['original_profiles_include_descriptive_event_rate']='급등비율' in pd.read_csv(OUT/'eda/fresh_original_profiles.csv').columns
    eda['implementation_sha256']={str(p.relative_to(c.ROOT)):c.sha(p) for p in [c.ROOT/'scripts/run_m2_dimension_reduction.py',c.ROOT/'scripts/run_m2_manifold_followup.py',c.ROOT/'.deps/umap/umap_.py']}
    c.writejson(OUT/'eda/verification.json',eda)
    original=pd.read_csv(SOURCE/'all_metrics.csv');original['round']='v01';original['stage']='original'
    newer=[]
    for stage,expected in [('sequence',48),('rolling',48),('ensemble',40)]:
        a=pd.read_csv(OUT/(stage+'_metrics.csv'));assert len(a)==expected,(stage,len(a));a['round']='v02';a['stage']=stage;newer.append(a)
    new=pd.concat(newer,ignore_index=True)
    allrows=pd.concat([original,new],ignore_index=True)
    allrows.to_csv(OUT/'all_numerical_metrics.csv',index=False,encoding='utf-8-sig')
    npmetrics=pd.read_csv(SOURCE/'neuralprophet_metrics.csv');npmetrics=npmetrics[npmetrics.policy=='pooled_oof'].copy();npmetrics['round']='v01';npmetrics['stage']='neuralprophet';npmetrics['h']=7;npmetrics['tau']=.2;npmetrics['variant']=0;npmetrics['scope']='national'
    primary=allrows[(allrows.scope=='national')&(allrows.h==7)&np.isclose(allrows.tau,.2)&~allrows.tag.str.startswith(('exclude_','horizon_','annual_'))]
    candidates=pd.concat([primary,npmetrics],ignore_index=True)
    f,_=c.data(True);audits=[];folds=[]
    for _,row in candidates.iterrows():
        v=pred(row);t=pred(row,'test')
        for start,g in v.groupby('fold_start'):
            ap=float(c.average_precision_score(g.spike_label,g.score)) if g.spike_label.sum() else 0.
            folds.append(dict(round=row['round'],item=row['item'],model=row['model'],tag=row['tag'],variant=int(row['variant']),fold_start=start,n=len(g),positives=int(g.spike_label.sum()),ap=ap))
        if row['round']!='v02':continue
        target=f[f['item']==row['item']][['경매일자','future_date','spike_label']]
        for role,a in [('oof',v),('test',t)]:
            z=a.merge(target,on='경매일자',suffixes=('','_expected'),validate='one_to_one');assert len(z)==len(a)
            assert (z.future_date==z.future_date_expected).all();assert (z.spike_label==z.spike_label_expected).all()
            assert np.isfinite(a.score).all() and a.score.between(0,1).all()
            if role=='oof':
                assert (pd.to_datetime(a.train_max_target)<a['경매일자']).all()
                assert a['경매일자'].max()<pd.Timestamp('2026-01-01')
            else:
                assert ((a.score>=float(row.threshold)).astype(int)==a.predicted).all()
        metric=c.metrics(t.spike_label,t.score,float(row.threshold))
        for name,value in metric.items():
            if value is not None:assert np.isclose(value,float(row[name]),atol=1e-12),(row['item'],row.model,name)
        assert np.isclose(c.threshold(v.spike_label,v.score),row.threshold)
        audits.append(dict(item=row['item'],model=row.model,tag=row.tag,variant=int(row.variant),artifact=str(path_for(row).relative_to(OUT)),n=len(t),positives=int(t.spike_label.sum())))
    quarters=pd.DataFrame(folds);quarters.to_csv(OUT/'oof_per_quarter.csv',index=False,encoding='utf-8-sig')
    group=['round','item','model','tag','variant'];summary=quarters.groupby(group,as_index=False).agg(mean_quarter_ap=('ap','mean'),quarter_ap_std=('ap','std'),quarters=('ap','size'))
    candidates=candidates.merge(summary,on=group,how='left',validate='one_to_one')
    candidates.to_csv(OUT/'primary_candidates_with_quarter_scores.csv',index=False,encoding='utf-8-sig')
    chosen=choose(candidates);chosen.to_csv(OUT/'selected_by_pooled_oof.csv',index=False,encoding='utf-8-sig')
    quarter_choice=candidates.sort_values(['mean_quarter_ap','oof_ap','model'],ascending=[False,False,True]).groupby('item',sort=False).head(1)
    quarter_choice.to_csv(OUT/'selected_by_mean_quarter_ap.csv',index=False,encoding='utf-8-sig')
    old=pd.read_csv(SOURCE/'original_models_selected_by_oof.csv');old['round']='v01';old['stage']='original'
    prior=pd.read_csv(SOURCE/'per_crop_selected_by_oof.csv');prior['round']='v01';prior['stage']='original'
    comparison=[]
    for name,a in [('Original families',old),('Round 1 expanded',prior),('Round 2 pooled OOF selection',chosen),('Round 2 mean-quarter sensitivity',quarter_choice)]:comparison.append(dict(strategy=name,macro_ap=float(a.average_precision.mean()),macro_f1=float(a.f1.mean()),macro_precision=float(a.precision.mean()),macro_recall=float(a.recall.mean())))
    comparison=pd.DataFrame(comparison);comparison.to_csv(OUT/'selection_strategy_comparison.csv',index=False,encoding='utf-8-sig')
    interval=paired_interval(chosen,old);c.writejson(OUT/'paired_block_bootstrap.json',interval)
    family=[]
    def family_name(name):
        for prefix in ['MiniRocket','TCN_XGB','TCN','RollingLogistic','RollingCatBoost']:
            if name.startswith(prefix):return prefix
        return name
    new['family']=new.model.map(family_name)
    for name,sub in new.groupby('family'):
        selected=choose(sub);family.append(dict(family=name,macro_oof_ap=float(selected.oof_ap.mean()),macro_test_ap=float(selected.average_precision.mean()),macro_test_f1=float(selected.f1.mean()),selected_configs='; '.join(f"{r['item']}:{r['model']}/{r['tag']}/v{int(r['variant'])}" for _,r in selected.iterrows())))
    family=pd.DataFrame(family);family.to_csv(OUT/'new_family_comparison.csv',index=False,encoding='utf-8-sig')
    m2=[(2,'연구 질문·범위','전국 가격 +7관측/+20%; 기간·기준 민감도','v01/sensitivity_metrics.csv'),(3,'M1 질문·답변 반영','기간·IFS·수입·품목별/통합·전국/시장/시도·LLM 모두 실행','v01/M2_execution_inventory.csv'),(4,'데이터 정제','92,243→92,239행; 전국3,110행','v01/data_audit/; data_manifest.json'),(5,'극단가격·저거래일','원본 대조 및 원점 저시장수/저물량 제외 비교; 목표일 유지','v01/sensitivity_metrics.csv'),(6,'외생자료와 시점','산지/시장 과거기상, IFS, KATI, KREI; 미제공·가용일 가정 기록','v01/ifs_protocol.json; ifs_test_data_gaps.json'),(7,'전국가격 집계','단순/물량가중 차이 재계산','v01/eda/aggregation_quality.csv'),(8,'품목·분기 급등 빈도','빈도·희소사건 및 시간 분할 평가','v01/eda/event_frequencies.csv; v02/oof_per_quarter.csv'),(9,'거래량과 군집','원본/로그 거래량 PCA·KMeans 재적용','v01/eda/pca_cluster.json'),(10,'계절 특성과 품목 구분','9변수와 계절 제외5변수 t-SNE/UMAP·이웃 비율','v01/eda/season_ablation.csv'),(11,'비교 모델·기준선','기존4종·NP·조건부·Qwen·무경보/변화율 규칙 + 추가9계열','v01/all_metrics.csv; v01/rule_baselines.csv; v02/all_numerical_metrics.csv'),(12,'경보·평가 절차','과거5분기 OOF F1 기준; 고정 후2026H1 재평가','v01/verification.json; v02/verification.json'),(13,'설계 반영','집계·품목 특성·희소사건 반영; 성능 개선 여부 판정','v02/RESULTS_KO.md')]
    pd.DataFrame(m2,columns=['M2_page','주제','수행 내용','결과 근거']).to_csv(OUT/'M2_page_execution_mapping.csv',index=False,encoding='utf-8-sig')
    fitrecords=[json.loads(line) for line in (OUT/'fit_records.jsonl').read_text().splitlines()]
    for record in fitrecords:assert pd.Timestamp(record['train_target_max'])<pd.Timestamp(record['valid_min'])
    for path in (OUT/'ensembles').glob('*/protocol.json'):
        p=json.loads(path.read_text())
        for check in p.get('checks',[]):
            if 'meta_train_target_max' in check:assert pd.Timestamp(check['meta_train_target_max'])<pd.Timestamp(check['current_min'])
    pd.DataFrame(audits).to_csv(OUT/'verified_followup_index.csv',index=False,encoding='utf-8-sig')
    fig,ax=plt.subplots(figsize=(9,4));x=np.arange(4)
    for offset,frame,label,color in [(-.25,old,'Original families','#a9b6c8'),(0,prior,'Round 1','#6a9ac2'),(.25,chosen,'Round 2, past OOF selection','#205493')]:
        a=frame.set_index('item').reindex(c.ITEMS);ax.bar(x+offset,a.average_precision,.25,label=label,color=color)
    ax.set_xticks(x,['Cabbage','Radish','Onion','Green onion']);ax.set_ylabel('2026 H1 retrospective AP');ax.legend(fontsize=8);fig.tight_layout();fig.savefig(OUT/'two_round_comparison.png',dpi=180);plt.close(fig)
    blend=choose(new[new.model=='MeanFive'])
    blend.to_csv(OUT/'balanced_alarm_candidate.csv',index=False,encoding='utf-8-sig')
    blend_interval=paired_interval(blend,old,'f1');c.writejson(OUT/'blend_f1_block_bootstrap.json',blend_interval)
    fig,axes=plt.subplots(1,2,figsize=(8,3.5))
    for ax,metric,title in zip(axes,['average_precision','f1'],['Macro AP','Macro F1']):
        values=[old[metric].mean(),blend[metric].mean()];ax.bar([0,1],values,color=['#a9b6c8','#205493']);ax.set_xticks([0,1],['Original selection','Fixed mean blend'],fontsize=9);ax.set_title(title);ax.set_ylim(0,.5)
        for i,value in enumerate(values):ax.text(i,value+.008,f'{value:.3f}',ha='center')
    fig.tight_layout();fig.savefig(OUT/'blend_tradeoff.png',dpi=180);plt.close(fig)
    text=['# M2 재실행 및 성능 개선 후속 실험 — 2차 결과','',
    '1차에서 끝내지 않고 시간순 패턴 학습, 최근 구간 재학습, 모델 결합을 추가했다. 기존385개에 새136개 구성을 더해 수치모델/결합521개를 평가했다. NeuralProphet48회 학습·Qwen900회 추론은1차의 실제 결과를 그대로 연결했다. 시험 결과가 낮다고 지우거나 시험 점수로 모델을 골라 보고하지 않았다.','',
    '## 확인한 결론과 다음 검증 후보','',
    f"추가136개를 실행해도 주 선택 규칙의 평균 시험 AP는 {chosen.average_precision.mean():.4f}로, 기존 모델군 {old.average_precision.mean():.4f}보다 낮았다. **모델을 늘리는 것만으로 전체 성능을 개선하지 못했다.** 무의 TabPFN 결합 모델은 AP0.5528·F1 0.5556으로 기존 대비 개선된 후보로 남았다.",'',
    f"경보의 탐지·정확도 균형을 보면, 고정 평균 결합(MeanFive)은 평균 F1이 기존 {old.f1.mean():.4f}에서 {blend.f1.mean():.4f}로 높았다. 다만 AP는 {old.average_precision.mean():.4f}에서 {blend.average_precision.mean():.4f}로 낮았다. 따라서 모든 지표가 좋아졌다는 결론은 아니다. AP 우선의 전면 교체 근거는 없으며, 무의 TabPFN과 F1 개선을 보인 고정 결합을 각각 후속 검증 후보로 정리했다.",'',
    f"고정 결합의 평균 F1 차이에 대한14관측 블록 재표집95%구간은 {blend_interval['ci95']}다. 관찰한 개선과 개선의 확실성을 구분한다.",'',
    '고정 결합은 LogisticRegression·ExtraTrees·CatBoost·LightGBM·TabPFN의 확률을 같은 비중으로 평균한다. 입력 구성은 이 결합 방식 안에서 과거 OOF AP로 선택했고 네 품목 모두 combined가 선택됐다. 시험 점수를 보고 구성요소나 가중치를 조절하지 않았다.','',
    md(blend,['item','tag','oof_ap','average_precision','precision','recall','f1']),'',
    '## 기존과 달리 추가로 실행한 내용','',
    '- MiniRocket: 가격·거래량의 최근28/56관측 패턴을 직접 분류. 시계열만/IFS 구성 추가, 규제2값. 총32구성.',
    '- TCN·TCN-XGBoost: 과거 방향으로만 연결되는 합성곱 특징을 학습. 28/56관측, 각시간분할에서2개시드×48epochs. 총16구성, 인코더96회 학습. 가격 회귀 논문의 구조를 급등 분류로 바꾼 적용이며 논문의 원실험 재현은 아니다.',
    '- 최근180/365/540달력일 Logistic/CatBoost: 오래된 관계가 이후 기간과 다를 가능성을 점검. IFS/통합 외생 입력. 총48구성.',
    '- 고정 평균·시간순 스태킹: 기존5개 모델의 예측을 결합. 스태킹의 과거 예측은 그보다 앞선 분기의 OOF 정답으로만 학습. 첫 분기는 고정 평균. 총40구성.','',
    '## 과거 성능으로 선택한 최종 후보','',md(chosen,['item','round','model','tag','variant','oof_ap','average_precision','precision','recall','f1']),'',
    '주 선택 기준은 이전과 동일한 전체 과거 OOF AP다. 다음 표의 분기평균 기준은 특정 분기의 점수 범위가 전체 순위를 좌우하는지 확인하는 추가 민감도이며, 시험 결과를 보고 주 기준을 바꾼 것은 아니다.','',
    md(comparison),'',f"주 선택의 기존 대비 평균 AP 변화는 {interval['mean_delta']:.4f}, 14관측 블록 재표집95%구간은 {interval['ci95']}다.",'',
    '## 분기별 성능을 같은 비중으로 본 선택 — 민감도','',md(quarter_choice,['item','model','tag','mean_quarter_ap','oof_ap','average_precision','f1']),'',
    '각 분기의 AP를 계산한 뒤5분기 평균으로 선택했다. 급등이 없는 분기는 AP를0으로 기록하고 사건 수를 별도 보존했다. 과거 분기를 합친 AP와 달리 분기별 점수의 절대 수준 변화가 순위를 크게 좌우하지 않는 비교다.','',
    '## 새 모델군별 결과','',md(family,['family','macro_oof_ap','macro_test_ap','macro_test_f1']),'',
    '모델군별 내부 구성도 과거 OOF AP로 선택했다. 한 구성의 높은 시험 점수만 뽑아 개선이라고 주장하지 않는다. AP는 실제 급등에 높은 점수를 주는 정도, Precision은 경보 중 맞은 비율, Recall은 실제 급등을 찾은 비율, F1은 두 비율의 균형이다.','',
    '## M2 페이지별 수행 대조','',md(pd.DataFrame(m2,columns=['M2_page','주제','수행 내용','결과 근거'])),'',
    '대조 과정에서1차에 빠졌던 거래량 수준 제외 조건과 이전 M2의 날짜별 상태 임베딩 설정·시드 민감도를 추가 실행했다. v02/eda에는 새 정제 패널로 계산한 원본/로그/거래량 제외 군집3조건, K-means·계층군집 k=2~6, 시장·품목 패턴과 날짜별 상태의 PCA·t-SNE·UMAP42회가 있다. 전체기간 탐색 결과이며 예측 입력으로 넣지 않는다.','',
    '원래 M2 프로필에는 전체기간 급등비율도 들어 있다. 이 원래 프로필의 재분석은 기술적 탐색이다. 반면9변수 시장패턴·14변수 날짜상태의 t-SNE/UMAP 입력에서는 미래 정답을 제외하고, 정답 색은 그림을 만든 뒤에만 표시했다. 두 분석의 범위를 구분한다.','',
    '표지와Q&A는 실험이 아니어서 대조표에서 제외했다. 1차의 품목별·통합·시장·시도·외생변수·정제·예측기간 실험은 반복 실행하지 않고 검증된 결과를 유지했다. 시장별 모델은 시장별 독립 학습이 아니라 시장 정보를 넣은 품목별 pooled 모델이다.','',
    '## 참고문헌과 이번 적용','',
    '- [MiniRocket, Dempster et al.](https://arxiv.org/abs/2012.08791): 소규모 시계열 분류에서 입력의 모양을 학습하는 변환을 적용. sktime0.35.0 공식 구현,1680kernels, 학습 구간에서만 변환과 정규화 학습.',
    '- [TCN, Bai et al.](https://arxiv.org/abs/1803.01271): 과거 방향의 팽창 합성곱과 잔차 연결. 미래 위치를 바꿔도 앞선 출력이 변하지 않는지 검사.',
    '- [농산물 TCN-XGBoost, Zhao et al., PLOS ONE2025](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0322496): 시간 특징 추출+트리 결합을 참고. 우리 데이터의7관측/+20% 분류로 바꿔 적용했으며 논문의 회귀 성능을 가져오지 않음.',
    '- [Agribusiness ensembles, Applied Soft Computing2020](https://doi.org/10.1016/j.asoc.2019.105837): 농산물 가격의 결합 모델 비교를 참고. 무작위 교차검증 대신 시간순 메타학습으로 적용.','',
    '## 데이터·검증 범위','',
    '질문·원자료·IFS·목표일·시험날짜는1차와 같다. 예보가 비어 있는8개 품목·시험원점도 남겨 두고 학습 구간 중앙값과 결측 표시로 처리한다. 원본1차 결과는 수정하지 않았다. 2026년 상반기는 이미 확인했던 후향적 평가기간이며 이번 추가 실험의 설계도 그 결과를 본 뒤 이루어졌다. 독립적인 새기간 검증으로 해석하지 않는다.','',
    '후속 전구성의 목표일·정답·OOF 경계·점수·경보기준·지표를 다시 확인했다. 시계열 입력은 원점 뒤 값을 바꾸어도 변하지 않음을 검사했다. 체크포인트, 메타모델, OOF·시험 예측, 실제 학습 기간은 모두 보존했다.','',
    '파일: all_numerical_metrics.csv(521구성), selected_by_pooled_oof.csv, selected_by_mean_quarter_ap.csv, new_family_comparison.csv, oof_per_quarter.csv, M2_page_execution_mapping.csv. 1차 전체 설명은 ../rerun_20261125_v01/RESULTS_KO.md.']
    (OUT/'RESULTS_KO.md').write_text('\n'.join(text),encoding='utf-8')
    c.writejson(OUT/'verification.json',dict(status='passed',new_configurations=len(new),total_numerical_configurations=len(allrows),new_encoder_fits=sum('causal_convolution_checked' in r for r in fitrecords)*2,checks=['independent target/label join','all new AP/F1/precision/recall recomputed','OOF thresholds recomputed','training target before prediction','causal input perturbation','stacking meta target cutoff'],source_input_sha256=c.sha(SOURCE/'national_ifs.csv'),packages={p:importlib.metadata.version(p) for p in ['sktime','torch','scikit-learn','xgboost','catboost','joblib']},script_sha256={p.name:c.sha(p) for p in Path(__file__).parent.glob('followup_*.py')}))
    print('FOLLOWUP VERIFIED',len(new),'new /',len(allrows),'total');print(comparison.to_string(index=False));print(chosen[['item','model','tag','oof_ap','average_precision','f1']].to_string(index=False))
if __name__=='__main__':main()
