"""Independent target checks, saved-model replay, and all-results reporting."""
import json
import hashlib
import importlib.metadata
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from scipy.special import expit
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import directions_v03 as d
import core as c
import followup_report as previous
from report_results import choose,md

OUT=d.OUT
OLD_PRED=previous.pred

def artifact(row):
    if pd.notna(row.get('artifact')):return OUT/'experiments_v2'/str(row['artifact'])
    identity={key:row[key] for key in ['tag','model','item','scope']}
    identity.update(variant=int(row['variant']),h=int(row['h']),tau=float(row['tau']))
    if pd.notna(row.get('ifs_input_sha256')):identity['ifs_input_sha256']=row['ifs_input_sha256']
    return OUT/'experiments_v2'/hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:16]

def pred(row,role='oof'):
    if row['round']!='v03':return OLD_PRED(row,role)
    name='test_'+row['item']+'.csv' if role=='test' and row.scope=='cross_crop_relative' else role+'.csv'
    a=pd.read_csv(artifact(row)/name,float_precision='round_trip')
    if row.scope=='cross_crop_relative':a=a[a.commodity==row['item']].copy()
    for col in ['경매일자','future_date']:a[col]=pd.to_datetime(a[col])
    return a

def targets():
    n=pd.read_csv(d.SOURCE/'national_prices.csv',parse_dates=['경매일자']);frames=[]
    for item,g in n.groupby('품목명'):
        g=g.sort_values('경매일자');a=pd.DataFrame(dict(경매일자=g['경매일자'],future_date=g['경매일자'].shift(-7),spike_label=(g['가격_원kg'].shift(-7)/g['가격_원kg']-1>=.2).astype(int),commodity=item))
        frames.append(a[a.future_date.notna()])
    return pd.concat(frames,ignore_index=True)

def audit_predictions(row,expected):
    v=pred(row);t=pred(row,'test');target=expected[expected.commodity==row['item']]
    for role,a in [('oof',v),('test',t)]:
        z=a.merge(target.drop(columns='commodity'),on='경매일자',suffixes=('','_expected'),validate='one_to_one')
        assert len(z)==len(a);assert (z.future_date==z.future_date_expected).all();assert (z.spike_label==z.spike_label_expected).all()
        assert np.isfinite(a.score).all()
        if row.model!='SVM_RBF':assert a.score.between(0,1).all()
        if role=='oof':
            assert (pd.to_datetime(a.train_max_target)<a['경매일자']).all()
            for start,end in c.FOLDS:
                wanted=target[(target['경매일자']>=start)&(target.future_date<=end)]
                observed=a[a.fold_start==start];assert set(observed['경매일자'])==set(wanted['경매일자'])
        else:assert set(a['경매일자'])==set(target.loc[target['경매일자']>='2026-01-01','경매일자'])
    threshold=float(row.threshold)
    assert np.isclose(threshold,c.threshold(v.spike_label,v.score),atol=1e-12)
    assert ((t.score>=threshold).astype(int)==t.predicted).all()
    for key,value in c.metrics(t.spike_label,t.score,threshold).items():
        if value is not None:assert np.isclose(value,float(row[key]),atol=1e-12),(row['item'],row.model,key)
    return dict(item=row['item'],model=row.model,tag=row.tag,variant=int(row.variant),scope=row.scope,artifact=artifact(row).name,test_n=len(t),test_positives=int(t.spike_label.sum()))

def audit_fits():
    f,_=d.features();pooled=f.copy();pooled['commodity']=pooled['item']
    for item in c.ITEMS:pooled['crop_'+item]=(pooled['item']==item).astype(int)
    pooled['item']='ALL';pooled=pooled.sort_values(['경매일자','commodity']).reset_index(drop=True)
    checks=[];replayed=set();records=[]
    for path in sorted((OUT/'fits').glob('*/fit_protocol.json')):
        record=json.loads(path.read_text());data=pooled if record['item']=='ALL' else f[f['item']==record['item']]
        boundary=pd.Timestamp(record['valid_min']).to_period('Q').start_time
        train=data[data.spike_label.notna()&(data['경매일자']<boundary)&(data.future_date<boundary)]
        assert len(train)==record['train_n'] and int(train.spike_label.sum())==record['train_positive']
        assert train.future_date.max()==pd.Timestamp(record['train_target_max'])
        digest=hashlib.sha256(pd.util.hash_pandas_object(train[record['features']+['spike_label','future_price']],index=True).values.tobytes()).hexdigest()
        assert digest==record['training_sha256'],path
        assert (path.parent/'complete.json').exists() or (path.parent/'constant.json').exists(),path
        assert not set(record['features'])&{'future_price','future_date','future_return','spike_label','label','actual','observation_index'}
        records.append(record)
        key=(record['model'],record['item']=='ALL')
        if pd.Timestamp(record['valid_min'])<pd.Timestamp('2026-01-01') or key in replayed:continue
        valid=data[data.spike_label.notna()&(data['경매일자']>=record['valid_min'])&(data['경매일자']<=record['valid_max'])]
        cols=record['features'];name=record['model'];folder=path.parent
        if name=='EBM':score=joblib.load(folder/'model.joblib').predict_proba(valid[cols])[:,1]
        else:
            z=joblib.load(folder/'preprocessing.joblib').transform(valid[cols])
            if name=='XGBoostFocal':
                import xgboost as xgb
                est=xgb.Booster();est.load_model(folder/'model.ubj');score=expit(est.predict(xgb.DMatrix(z),output_margin=True))
            else:
                est=joblib.load(folder/'model.joblib')
                if name=='SVM_RBF':score=est.decision_function(z)
                elif name in ['NGBoostNormal','NGBoostStudentT3']:score=est.pred_dist(z).sf(np.log(1.2))
                else:score=est.predict_proba(z)[:,1]
        identity=dict(tag=record['tag'],model=name,variant=record['variant'],item=record['item'],h=7,tau=.2,scope='cross_crop_relative' if record['item']=='ALL' else 'national')
        if any(x.startswith('ifs_') for x in cols):identity['ifs_input_sha256']=hashlib.sha256(data[[x for x in cols if x.startswith('ifs_')]].to_numpy(dtype=float).tobytes()).hexdigest()
        actual=pd.read_csv(artifact(pd.Series(identity))/'test.csv',float_precision='round_trip')
        assert len(score)==len(actual)
        error=float(np.max(np.abs(score-actual.score.to_numpy())));assert error<1e-7,(key,error)
        checks.append(dict(model=name,pooled=key[1],item=record['item'],max_prediction_replay_error=error));replayed.add(key)
    c.writejson(OUT/'saved_model_replay.json',checks)
    assert len(records)==828, len(records)
    return len(records),checks

def main():
    protocol=json.loads((OUT/'frozen_protocol.json').read_text())
    assert c.sha(d.SOURCE/'national_ifs.csv')==protocol['source_sha256']
    assert c.sha(c.ROOT/'data/processed/target_items_daily_market.csv')==protocol['raw_sha256']
    assert c.sha(Path(d.__file__))==protocol['runner_sha256']
    all_stages=[]
    for stage,expected in [('ebm',24),('kernel',36),('gp',16),('distribution',24),('focal',24)]:
        a=pd.read_csv(OUT/(stage+'_metrics.csv'),float_precision='round_trip');assert len(a)==expected
        assert json.loads((OUT/(stage+'_failures.json')).read_text())==[];all_stages.append(a)
    separate=pd.concat(all_stages,ignore_index=True);assert len(separate)==len(protocol['planned_configurations'])==124
    observed=set(tuple(row[k] for k in ['item','stage','model','tag','variant']) for _,row in separate.iterrows())
    planned=set(tuple(row[k] for k in ['item','stage','model','tag','variant']) for row in protocol['planned_configurations']);assert observed==planned
    shared_config=pd.read_csv(OUT/'cross_crop_metrics.csv');shared=pd.read_csv(OUT/'cross_crop_per_crop_metrics.csv',float_precision='round_trip');assert len(shared_config)==16 and len(shared)==64
    addendum=json.loads((OUT/'cross_crop_frozen_protocol.json').read_text());assert len(addendum['planned_configurations'])==16 and addendum['runner_sha256']==c.sha(Path(__file__).with_name('directions_v03_pooled.py'))
    assert json.loads((OUT/'cross_crop_failures.json').read_text())==[]
    configs=pd.concat([separate,shared_config],ignore_index=True);configs.to_csv(OUT/'all_configuration_metrics.csv',index=False,encoding='utf-8-sig')
    evaluations=pd.concat([separate,shared],ignore_index=True);evaluations['round']='v03'
    for i,row in evaluations.iterrows():evaluations.loc[i,'artifact']=artifact(row).name
    evaluations['family']=evaluations.model+np.where(evaluations.scope.eq('cross_crop_relative'),' (shared)','')
    evaluations.to_csv(OUT/'all_per_crop_evaluations.csv',index=False,encoding='utf-8-sig')
    expected=targets();audits=[audit_predictions(row,expected) for _,row in evaluations.iterrows()]
    pd.DataFrame(audits).to_csv(OUT/'verified_prediction_index.csv',index=False,encoding='utf-8-sig')
    fit_count,replay=audit_fits()
    family=[];selected=[]
    for label,g in evaluations.groupby('family'):
        chosen=choose(g);assert len(chosen)==4;selected.append(chosen)
        family.append(dict(family=label,macro_oof_ap=float(chosen.oof_ap.mean()),macro_test_ap=float(chosen.average_precision.mean()),macro_test_precision=float(chosen.precision.mean()),macro_test_recall=float(chosen.recall.mean()),macro_test_f1=float(chosen.f1.mean())))
    family=pd.DataFrame(family).sort_values('macro_oof_ap',ascending=False);family.to_csv(OUT/'family_comparison.csv',index=False,encoding='utf-8-sig');pd.concat(selected).to_csv(OUT/'selected_within_family_by_oof.csv',index=False,encoding='utf-8-sig')
    prior=pd.read_csv(previous.OUT/'primary_candidates_with_quarter_scores.csv');all_candidates=pd.concat([prior,evaluations],ignore_index=True);chosen=choose(all_candidates)
    chosen.to_csv(OUT/'selected_across_all_rounds_by_oof.csv',index=False,encoding='utf-8-sig');all_candidates.to_csv(OUT/'all_primary_candidates.csv',index=False,encoding='utf-8-sig')
    fresh=choose(evaluations);fresh.to_csv(OUT/'selected_within_v03_by_oof.csv',index=False,encoding='utf-8-sig')
    old=pd.read_csv(d.SOURCE/'original_models_selected_by_oof.csv');old['round']='v01';old['stage']='original'
    previous.pred=pred
    interval=previous.paired_interval(chosen,old);c.writejson(OUT/'paired_block_bootstrap.json',interval)
    focal=separate[separate.model=='XGBoostFocal'];control=focal[focal.variant==0]
    matched=focal.merge(control[['item','tag','average_precision','f1']],on=['item','tag'],suffixes=('','_gamma0'))
    matched['delta_ap_vs_gamma0']=matched.average_precision-matched.average_precision_gamma0;matched['delta_f1_vs_gamma0']=matched.f1-matched.f1_gamma0
    matched.to_csv(OUT/'focal_loss_matched.csv',index=False,encoding='utf-8-sig')
    same=[]
    original=pd.read_csv(d.SOURCE/'all_metrics.csv')
    for model,g in separate[separate.tag=='full_ifs'].groupby('model'):
        a=choose(g);same.append(dict(model=model,macro_ap=float(a.average_precision.mean()),macro_f1=float(a.f1.mean())))
    for model,g in original[(original.scope=='national')&(original.h==7)&np.isclose(original.tau,.2)&(original.tag=='ifs')&(original.variant==0)&original.model.isin(['LogisticRegression','ExtraTrees','RandomForest','HistGradientBoosting'])].groupby('model'):
        same.append(dict(model='Original '+model,macro_ap=float(g.average_precision.mean()),macro_f1=float(g.f1.mean())))
    pd.DataFrame(same).to_csv(OUT/'matched_full_ifs_comparison.csv',index=False,encoding='utf-8-sig')
    fig,axes=plt.subplots(1,2,figsize=(12,6),sharey=True);names=family.family.to_list();y=np.arange(len(names))
    for ax,column,base,title in zip(axes,['macro_test_ap','macro_test_f1'],[old.average_precision.mean(),old.f1.mean()],['Test AP','Test F1']):
        ax.barh(y,family[column],color='#205493');ax.axvline(base,color='#b25570',linestyle='--',label='Original OOF-selected baseline');ax.set_yticks(y,names);ax.set_xlim(0,.6);ax.set_title(title);ax.legend(fontsize=7)
    axes[0].invert_yaxis();fig.tight_layout();fig.savefig(OUT/'new_directions_comparison.png',dpi=180);plt.close(fig)
    refs=json.loads((c.ROOT/'references/rerun_20261125_v03/reference_manifest.json').read_text())
    failures=json.loads((OUT/'distribution_failures.initial.json').read_text());assert len(failures)==8
    initial_classifier_error='NGBClassifier.__init__() got an unexpected keyword argument'
    assert all(initial_classifier_error in item['error'] for item in failures)
    svm=family[family.family=='SVM_RBF'].iloc[0]
    text=['# 다른 방향의 모델 수정 실험 — 3차','',
    f"사전에 고정한 품목별124개 구성과 별도 고정한 통합16개 구성을 실행했다. 총140개 구성, 통합 모델을 품목별로 나누어188개 평가행이다. 기존521개를 포함하면661개 수치모델·결합 구성이다. 통합 모델16개를64개 독립 학습으로 세지 않는다.",'',
    '## 이번 결과의 결론','',
    f"같은 과거 OOF 선택 기준을 유지한 전체 후보의 평균 시험 AP는 직전2차 {pd.read_csv(previous.OUT/'selected_by_pooled_oof.csv').average_precision.mean():.4f}에서 이번 {chosen.average_precision.mean():.4f}로 높아졌다. 배추에서 SVM이 새로 선택된 효과다. 그러나 최초 기존 모델군의 {old.average_precision.mean():.4f}보다 낮아 **전체 성능 개선을 달성했다고 결론 내릴 수 없다.**",'',
    '배추 SVM의 AP는 직전0.1387에서0.2612로 높아졌지만, 고정 경보기준에서는 실제 급등7건 중1건만 찾았다(Recall14.3%, F1 0.25). EBM·가우시안 프로세스·분포 예측·자료 공유에서도 일관된 개선은 확인하지 못했다. 낮은 점수와 실패한 방향도 전부 남겼다.','',
    '양파 SVM의 시험 AP0.3404가 이전 NeuralProphet의0.0937보다 높아도, 전체 선택표에서 시험 점수를 보고 교체하지 않았다. 과거 OOF AP는 NeuralProphet이 더 높아 기존 규칙으로는 여전히 선택된다. 이는 이 평가기간에서 관찰된 선택 규칙의 한계도 함께 드러낸다.','',
    '## 무엇을 바꾸었나','',
    '- EBM: 변수별 비선형 효과를 더하는 가산 구조로 복잡도를 제한. 상호작용0개/3개.',
    '- SVM: 작은 표본에서 RBF 커널로 비선형 경계를 학습. C0.1/1/10. 점수는 확률이 아닌 결정함수 값이다.',
    '- 가우시안 프로세스: 부드러운 확률함수라는 가정으로 RBF/Matérn 커널 비교. 커널 길이 사전 고정, 시험 최적화 없음.',
    '- NGBoost: 이진 급등 정답만 학습하는 대신 미래 로그변화율의 전체 분포를 학습하고log(1.2)를 넘는 확률 계산. 정규분포/자유도3의Student-t 및 Bernoulli 직접분류 대조.',
    '- Focal loss: 기존 XGBoost 학습의 손실만 수정. gamma0의 일반 교차엔트로피 대조와 gamma1/2 비교. 부스팅을 위한 Hessian 최솟값1e-6 적용, 미분 수치검사 보존.',
    '- 품목 간 자료 공유: 절대 가격·거래량을 뺀 상대 특성과 품목 표시로 네 품목을 함께 학습. 품목별 경보 기준은 과거 OOF에서 따로 계산.','',
    'compact는 상대 변화·변동성·거래량 변화·집중도·주기19변수, compact_ifs는 예보7변수를 더한26변수, full_ifs는 기존과 같은74변수다. 새로운 상대변수도 원점까지 관측한 이동통계로만 계산했다. 합성자료·증강·표본 복제는 사용하지 않았다.','',
    '## 모델군별 결과 — 구성은 과거 OOF AP로 선택','',md(family),'',
    f"SVM의 평균 시험 AP는 {svm.macro_test_ap:.4f}, F1은 {svm.macro_test_f1:.4f}다. 같은 시험기간의 기존 선택 모델은 평균 AP {old.average_precision.mean():.4f}, F1 {old.f1.mean():.4f}다. 표의 다른 모델군도 시험 점수로 최선 구성을 뽑지 않고 과거 OOF AP로 선택했다.",'',
    '## 새 방향 안에서 고른 품목별 모델','',md(fresh,['item','family','tag','variant','oof_ap','average_precision','precision','recall','f1']),'',
    '## 기존 실험까지 합친 선택 — 이전 기준 유지','',md(chosen,['item','round','model','scope','tag','oof_ap','average_precision','precision','recall','f1']),'',
    f"전체 후보에서 동일한 과거 OOF AP 기준으로 고른 평균 시험 AP는 {chosen.average_precision.mean():.4f}, F1은 {chosen.f1.mean():.4f}다. 기존 모델군 대비 AP 차이는 {interval['mean_delta']:.4f},14관측 블록 재표집95%구간은 {interval['ci95']}다. 높아 보이는 개별 시험 결과만 골라 전체 개선이라고 주장하지 않는다.",'',
    '## 입력을 맞춘 비교','',md(pd.DataFrame(same)),'',
    '위 비교는 기존 IFS 구성과 같은74변수다. compact의 결과에는 모델 구조와 입력 축소 효과가 함께 있으므로 구조만의 효과라고 단정하지 않는다. 전체 원본 행렬과 Focal gamma0 대비 변화는 CSV로 보존했다.','',
    'XGBoostFocal 비교군에는 gamma0의 일반 교차엔트로피 대조도 포함된다. 과거 성능으로 고르면 양파·대파에서는 gamma0가 선택되었다. 이 비교군의 점수를 모두 Focal 수정의 효과라고 해석하면 안 된다.','',
    '## 원자료·정답·평가를 유지한 근거','',
    '- frozen_protocol.json: 첫 모델 실행 전에124개 설정·입력·평가·소스 해시를 고정. cross_crop_frozen_protocol.json: 추가 통합16개 설정도 그 실행 전에 별도 고정.',
    '- 원자료와 IFS 입력의SHA256을 실행 전후 대조. 정답은 별도 전국가격 파일에서7관측일 뒤 값을 다시 계산해188개 평가행 모두 확인.',
    '- 품목별 시험148일과 급등 건수를 유지. 불리한 기간·급등일·결측 예보 날짜를 삭제하지 않음.',
    '- 원점 뒤 목표일이 학습에 들어가지 않았는지, 모든 OOF 경보 기준과 모든 지표를 다시 계산해 확인.',
    f'- 실제 학습 기록{fit_count}개에서 입력·정답의 학습 해시를 재구성. 모델 종류·통합 여부별 저장된 모델{len(replay)}개를 다시 불러 예측을 재현.',
    '- 실패한 결과를 숨기지 않음: NGBoost 분류기8개는 라이브러리의 지원하지 않는None 인자로 초기 실패. 원래 오류·코드를 보존하고 인자를 생략하는 호환 래퍼로 재실행. 학습 설정·정답·기간은 바꾸지 않았고 최종 실패0개.',
    '- EBM은 무작위 검증을 사용하지 않음. validation_size=0이므로 outer_bags=4는 독립 검증4회가 아니며 그처럼 계산하지 않음. 결측값 효과는 모델의 별도 결측 구간에 남김.','',
    '**2026년 상반기는 이미 확인한 후향적 평가기간이다. 이번 실험 설계 역시 앞선 결과를 본 뒤 이루어졌으므로 독립적인 새 시험 성능으로 표현하지 않는다.** 모델별 설정 선택은 과거 OOF만 사용했지만 반복 실험 자체의 적응성까지 없어지는 것은 아니다.','',
    '## 참고한 원문과 적용 범위','']
    for ref in refs:text.append(f"- [{ref['title']}]({ref['url']}): {ref['application']} ({ref['status']})")
    text+=['','이 문헌들의 원래 벤치마크 점수를 우리 실험 결과로 가져오지 않았다. 가산모형·커널·확률분포·불균형 손실·관련 품목의 자료 공유라는 원리를 이 연구에 맞춰 적용한 것이다.','',
    '파일: all_configuration_metrics.csv(140구성), all_per_crop_evaluations.csv(188평가), selected_within_family_by_oof.csv, selected_across_all_rounds_by_oof.csv, matched_full_ifs_comparison.csv, focal_loss_matched.csv, verified_prediction_index.csv, saved_model_replay.json, fits/ 및 experiments_v2/.']
    (OUT/'RESULTS_KO.md').write_text('\n'.join(text),encoding='utf-8')
    c.writejson(OUT/'verification.json',dict(status='passed',new_configurations=len(configs),per_crop_evaluations=len(evaluations),successful_recorded_fits=fit_count,model_replay_checks=len(replay),all_planned_configurations_completed=True,initial_software_failures_preserved=8,final_failures=0,raw_hash_unchanged=True,input_hash_unchanged=True,targets_independently_recomputed=True,test_dates_unchanged=True,thresholds_and_metrics_recomputed=True,protocol_sha256=c.sha(OUT/'frozen_protocol.json'),addendum_sha256=c.sha(OUT/'cross_crop_frozen_protocol.json'),script_sha256={p.name:c.sha(p) for p in Path(__file__).parent.glob('directions_v03*.py')},packages={p:importlib.metadata.version(p) for p in ['numpy','pandas','scikit-learn','torch','xgboost','ngboost','interpret-core']}))
    print('VERIFIED',len(configs),'configurations,',len(evaluations),'evaluations,',fit_count,'recorded fits,',len(replay),'model replays');print(family.to_string(index=False));print(chosen[['item','round','model','scope','oof_ap','average_precision','f1']].to_string(index=False))
if __name__=='__main__':main()
