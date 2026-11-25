"""Evaluate paper-inspired implementations with explicit provenance and limits."""
from pathlib import Path
import json,os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.special import expit,logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score,precision_score,recall_score,f1_score,accuracy_score,brier_score_loss,log_loss
import run_m1_ordered as m
ROOT=m.ROOT;OUT=ROOT/os.environ.get('AGRI_CURRENT_OUT','model_results/current_session')

def simulation():
    rng=np.random.default_rng(20261031);rows=[]
    true=np.array([.2,.8,.4]);hidden=(1-true[2])*true[0]+true[2]*true[1]
    cases=[((.1,.1,.2),(.2,.2,.4)),((.2,.2,.4),(.2,.2,.4)),((.4,.4,.4),(.4,.4,.4))]
    ns=[1,2,5,10,20,50,100,200,500,1000]
    fig,axes=plt.subplots(1,3,figsize=(14,4),layout='constrained')
    for case,(biased,unbiased) in enumerate(cases):
        # Appendix A writes N(sigma_biased^2, sigma_unbiased^2).
        # Interpret the two arguments as mean and variance; probability noise
        # is implemented in log-odds space and documented as an assumption.
        noise=rng.normal(np.square(biased),unbiased,size=(1500,1000,3))
        estimated=expit(logit(true)+noise)
        state=rng.random((1500,1000))<true[2]
        m0=(1-estimated[:,:,2])*estimated[:,:,0]+estimated[:,:,2]*estimated[:,:,1]
        m1=np.where(state,estimated[:,:,1],estimated[:,:,0])
        outcome=rng.random(state.shape)<np.where(state,true[1],true[0])
        for name,values in [('m0',m0),('m1',m1),('outcome',outcome)]:
            cum=np.cumsum(values,axis=1)
            for n in ns:
                error=(cum[:,n-1]/n-hidden)**2
                rows.append(dict(case=case+1,estimator=name,n=n,error_mean=error.mean(),
                    monte_carlo_se=error.std(ddof=1)/np.sqrt(len(error))))
            y=[r['error_mean'] for r in rows if r['case']==case+1 and r['estimator']==name]
            axes[case].plot(ns,y,label=name)
        axes[case].set(xscale='log',yscale='log',xlabel='Number of comparable events',ylabel='Squared error vs hidden probability',title=f'Noise case {case+1}')
        axes[case].legend()
    fig.suptitle('arXiv:2507.19477 Appendix A equations: independent implementation')
    fig.savefig(OUT/'paper1_bayesian_simulation.png',dpi=170);plt.close(fig)
    pd.DataFrame(rows).to_csv(OUT/'paper1_bayesian_simulation.csv',index=False)
    (OUT/'paper1_simulation_protocol.json').write_text(json.dumps(dict(source='https://arxiv.org/html/2507.19477v1#A1',
        equations='P_hidden=(1-pi)*alpha+pi*beta; m0=(1-pi_hat)*alpha_hat+pi_hat*beta_hat; m1=(1-state)*alpha_hat+state*beta_hat; outcome~Bernoulli((1-state)*alpha+state*beta)',
        true_parameters=true.tolist(),noise_cases=cases,replications=1500,seed=20261031,
        assumptions=['true alpha,beta,pi not specified in available Appendix; use .2,.8,.4',
                     'addNoise log-probability wording implemented as log-odds Gaussian noise',
                     'normal arguments interpreted as mean and variance',
                     'not a pixel-identical reproduction or a large-scale LLM training experiment']),indent=2),encoding='utf-8')

def calc(y,p,threshold):
    pred=p>=threshold
    return dict(n=len(y),positives=int(sum(y)),average_precision=average_precision_score(y,p),
        precision=precision_score(y,pred,zero_division=0),recall=recall_score(y,pred,zero_division=0),
        f1=f1_score(y,pred,zero_division=0),accuracy=accuracy_score(y,pred),brier=brier_score_loss(y,p),
        log_loss=log_loss(y,np.clip(p,1e-6,1-1e-6),labels=[0,1]),alerts=int(sum(pred)))

def llm_results():
    tasks=pd.DataFrame(json.loads((OUT/'llm_tasks.json').read_text(encoding='utf-8')))
    meta=json.loads((OUT/'llm_run_manifest.json').read_text())
    inference=pd.read_json(OUT/meta.get('inference_log','llm_inference.jsonl'),lines=True).drop_duplicates(['task_id','mode'],keep='last')
    modes=['standalone','retrieval','hybrid']
    wide=inference.pivot(index='task_id',columns='mode',values='probability')
    d=tasks.merge(wide,on='task_id',how='left')
    invalid=d[modes].isna().any(axis=1)
    d['common_complete']=~invalid
    d.to_csv(OUT/'llm_predictions.csv',index=False,encoding='utf-8-sig')
    good=d[~invalid].copy();val=good[good.role=='validation'];test=good[good.role=='test']
    assert len(val)>0 and val.actual.nunique()==2
    rows=[];cal=[]
    for method in ['numerical_probability',*modes]:
        rawv=val[method].to_numpy();rawt=test[method].to_numpy()
        for calibration in ['raw','validation_platt']:
            if calibration=='validation_platt':
                model=LogisticRegression(C=1,max_iter=2000,random_state=20261031)
                model.fit(logit(np.clip(rawv,1e-5,1-1e-5)).reshape(-1,1),val.actual)
                v=model.predict_proba(logit(np.clip(rawv,1e-5,1-1e-5)).reshape(-1,1))[:,1]
                t=model.predict_proba(logit(np.clip(rawt,1e-5,1-1e-5)).reshape(-1,1))[:,1]
            else:v,t=rawv,rawt
            threshold=m.old.choose_threshold(val.actual.to_numpy(),v)
            rows.append(dict(method=method,calibration=calibration,item='ALL',threshold=threshold,**calc(test.actual.to_numpy(),t,threshold)))
            for item in m.old.ITEMS:
                mask=test.item.eq(item).to_numpy();rows.append(dict(method=method,calibration=calibration,item=item,threshold=threshold,**calc(test.actual.to_numpy()[mask],t[mask],threshold)))
            for a,b in zip(np.linspace(0,1,6)[:-1],np.linspace(0,1,6)[1:]):
                mask=(t>=a)&(t<=b if b==1 else t<b)
                if mask.any():cal.append(dict(method=method,calibration=calibration,lower=a,upper=b,n=int(mask.sum()),mean_probability=t[mask].mean(),event_rate=test.actual.to_numpy()[mask].mean()))
    pd.DataFrame(rows).to_csv(OUT/'llm_metrics.csv',index=False,encoding='utf-8-sig')
    if 'evidence_status' in test:
        available=test.evidence_status.eq('ok')
        subset=[]
        for method in ['numerical_probability',*modes]:
            th=next(r['threshold'] for r in rows if r['method']==method and r['calibration']=='raw' and r['item']=='ALL')
            subset.append(dict(method=method,subset='same_test_with_valid_evidence',threshold=th,
                **calc(test.loc[available,'actual'].to_numpy(),test.loc[available,method].to_numpy(),th)))
        pd.DataFrame(subset).to_csv(OUT/'llm_evidence_available_metrics.csv',index=False,encoding='utf-8-sig')
        test.loc[~available,['task_id','item','date','evidence_status']].to_csv(OUT/'llm_missing_evidence.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(cal).to_csv(OUT/'llm_calibration.csv',index=False)
    cost=inference.groupby('mode').agg(calls=('task_id','size'),input_tokens=('input_tokens','sum'),
        inference_seconds=('amortized_seconds','sum'),invalid=('probability',lambda x:int(x.isna().sum()))).reset_index()
    cost.to_csv(OUT/'llm_costs.csv',index=False)
    (OUT/'llm_sample_diagnostics.json').write_text(json.dumps(dict(tasks=len(d),validation=len(val),test=len(test),
        excluded_parse_failure=int(invalid.sum()),test_positive=int(test.actual.sum()),
        threshold_selection='F1 pooled over expanding-quarter OOF predictions across commodities; no test tuning',
        calibration='Platt fit on the same small validation set; exploratory, not independent calibration validation',
        validation_f1_optimism='Threshold and Platt parameters share the small validation sample; test results are descriptive'),indent=2),encoding='utf-8')
    return pd.DataFrame(rows)

def report(llm):
    metrics=pd.read_csv(OUT/'new_sources_metrics.csv')
    summary=metrics.groupby('feature_set')[['average_precision','precision','recall','f1']].mean()
    coverage=pd.read_csv(OUT/'coverage.csv')
    docs=pd.read_csv(ROOT/'data/current_session/krei/documents.csv')
    source_docs=[dict(path=str(p.relative_to(ROOT)),bytes=p.stat().st_size) for p in (ROOT/'data/current_session').rglob('*') if p.is_file()]
    (OUT/'source_inventory.json').write_text(json.dumps(source_docs,ensure_ascii=False,indent=2),encoding='utf-8')
    lines=['# 이번 차시 추가 구현·실행 결과', '',
        '이번 차시에 산지 기상, 과거 예보, 생산·작황 자료 결합 및 두 arXiv 논문에 근거한 구현을 실제 실행했다.',
        '전국 타깃은 +7관측/+20%, 기존 M1 시간분할·경계 purge 유지. 원본 자료와 기존 결과는 보존한다.', '',
        '## 확보·결합 범위', '',
        f'- KREI 2023~2026년 6월 월보 {len(docs)}개, 발행일 확인 {int((docs.availability_basis=="PDF imprint").sum())}개. 나머지는 월말 가용 가정.',
        '- 산지 날씨: 8개 대표 지역의 t-3~t-1 기온·강수·습도·풍속·토양수분. 품목별 대표지역 동일가중이며 실제 출하지 점유율이 아니다.',
        '- 과거 예보: GFS fixed-lead 1/2/3일 예보. 00~17시 값만 사용해 6시간 공개 지연 여유를 둔 가용시점 근사다. 고정된 개별 모델런의 정확한 발표시각을 보증하지 않는다.',
        '- LLM 표본 날짜에는 ECMWF IFS 00UTC 개별 모델런도 실제 내려받아 다음 1/2/3일 예보를 추가했다. run 초기화 시각, 원본 응답, 모델 버전을 보존한다. 원시 배포 이력의 독립 검증과 hindcast 여부 확인은 별개의 한계다.',
        '- 생산·작황: 발간된 월보의 품목별 생산량·면적·단수·출하량 증감 표현과 작황 텍스트를 추출·결합. 추출 인용문은 crop_report_features.csv에 보존.',
        '- 공식 연간 면적·생산량: 배추·무·양파는 2년 지연 가정의 별도 민감도. 대파는 농식품부 2022년 실적 원문 PDF 60쪽에서 10,550ha·324,056톤을 직접 확인했다. 대파+쪽파 합계와 구분한다.',
        '- 대파 2022년 자료는 2023년 11월 인쇄가 확인되어 2023-12-01부터 이용 가능하다고 보수적으로 처리했다. 분석기간에는 연간 값이 하나로 고정되어 추가 시계열 정보가 없다는 제약이 있다.', '',
        '## 자료별 결합 건수', '', '| item | days | origin weather complete | forecast complete | report available | annual production available |', '|---|---:|---:|---:|---:|---:|']
    for row in coverage.itertuples(index=False):lines.append('| '+' | '.join(map(str,row))+' |')
    lines+=['', '## 신규 자료와 베이지안 상태모델 비교', '', '| 방법 | AP | Precision | Recall | F1 |', '|---|---:|---:|---:|---:|']
    for name,r in summary.iterrows():lines.append('| '+name+' | '+' | '.join(f'{v:.4f}' for v in r)+' |')
    lines+=['', '## arXiv 2507.19477', '',
        '- 원문: https://arxiv.org/abs/2507.19477',
        '- 구현 1: Appendix A의 사건 상태 전이·전확률 수식과 Figure 2의 세 잡음 패턴으로 시뮬레이션. 공개되지 않은 실제 파라미터/잡음 해석은 protocol에 명시한다.',
        '- 구현 2: 농산물에서 중간 상태를 +3관측 가격 방향으로 정의. 학습자료에서 pi·alpha·beta를 추정하고 시험에서는 중간 상태를 관측하지 않고 전확률로 적분한다.',
        '- 이 논문은 position paper다. 대규모 LLM 강화학습의 재현 가능한 단일 알고리즘·학습셋·하이퍼파라미터를 제공하지 않아 그 전체를 재현했다고 주장하지 않는다.', '',
        '## arXiv 2608.23058', '',
        '- 원문: https://arxiv.org/abs/2608.23058',
        '- survey의 세 구조를 실제 로컬 Qwen2.5-3B로 구현: 시계열 단독 / 날짜를 제한한 월보 검색+기상 / 검색+통계모델 확률 결합.',
        '- 같은 주간 표본에서 LLM 제거 ablation(수치모델)을 함께 비교. AP·F1·Accuracy 외 Brier·Log loss·calibration·토큰·시간을 기록.',
        '- 조사 논문의 구조를 농산물에 적용한 독립 구현이다. 특정 원문 벤치마크나 모든 인용 알고리즘의 재현이 아니다.', '',
        '- 최초 프롬프트의 숫자 예시를 모델이 반복하는 문제가 발견되어 예시 숫자를 제거한 v2를 별도 실행했다. 초기 로그도 보존하며, 프롬프트 수정까지 포함한 후향적 파일럿이다.', '',
        '## LLM 비교: 같은 시험 표본, raw probability', '', '| 방법 | 표본 | 양성 | AP | Recall | F1 | Brier | Log loss |', '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in llm[(llm.item=='ALL')&(llm.calibration=='raw')].itertuples():
        lines.append(f'| {r.method} | {r.n} | {r.positives} | {r.average_precision:.4f} | {r.recall:.4f} | {r.f1:.4f} | {r.brier:.4f} | {r.log_loss:.4f} |')
    lines+=['', '## 해석 범위', '',
        '- 모든 새 방법은 실제 실행 결과이다. 향후 과제를 완료로 바꾼 문서상의 치환이 아니다.',
        '- 이미 확인한 2026년 자료를 반복 평가하는 후향적 실험이다. 독립적인 실시간 성능 입증이 아니다.',
        '- 약한 지역 대표성·발표일 근사·초소형 LLM 표본·모델 사전학습 오염 가능성을 구분해 보고한다.',
        '- 월보 생산/작황 키워드·증감률은 원문 기반 파생 피처다. 모든 품목의 정확한 연간 생산량이나 포장 실측 원자료를 확보한 것과 다르다.',
        '- 점수 향상이 없으면 그대로 보고하며 시험결과로 임계값·모델을 다시 고르지 않는다.', '']
    lines += ['', '## 수치 비교 시 유의점', '',
        '- annual_levels_lag2_assumption은 배추·무·양파의 2년 지연 가정과 대파의 공개된 2022년 실적 고정값을 사용한다. 품목마다 통계 연도와 가용성 근거가 다르다.',
        '- paper1_bayesian_state는 ConditionalLogistic 1개 모형이고 다른 피처 묶음은 Logistic/ExtraTrees 2개 모형 평균이다.',
        '- 품목·모델을 맞춘 차이는 new_sources_paired_effects.csv, 전체 행은 new_sources_metrics.csv에서 확인한다.', '']
    base=metrics[metrics.feature_set=='baseline']
    paired=metrics[~metrics.feature_set.isin(['baseline','paper1_bayesian_state'])].merge(base,on=['item','model'],suffixes=('','_baseline'))
    for c in ['average_precision','recall','f1','accuracy']:
        paired['delta_'+c]=paired[c]-paired[c+'_baseline']
    paired.to_csv(OUT/'new_sources_paired_effects.csv',index=False,encoding='utf-8-sig')
    (OUT/'CURRENT_SESSION_REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    print(summary.round(4).to_string());print(llm[(llm.item=='ALL')&(llm.calibration=='raw')].round(4).to_string(index=False))

def main():
    simulation();llm=llm_results();report(llm)

if __name__=='__main__':main()


