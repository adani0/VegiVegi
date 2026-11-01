"""Compare fixed-data and OOF interventions on identical retrospective tests."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score,f1_score
import run_m1_ordered as m
ROOT=m.ROOT
OLD=ROOT/'model_results/audit_before_20261101/results'
FIX=ROOT/'model_results/audit_fixed_data_single_quarter'
NEW=ROOT/'model_results/audit_fixed_data_oof'
KEY=['item','feature_set','model']
MET=['average_precision','precision','recall','f1','accuracy','alerts','threshold']

def main():
    NEW.mkdir(exist_ok=True)
    protocol=json.loads((NEW/'frozen_protocol.json').read_text(encoding='utf-8'))
    for path,expected in protocol['locked_sha256'].items():
        assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==expected,path
    frames={name:pd.read_csv(folder/'new_sources_metrics.csv') for name,folder in
        [('before',OLD),('data_fixed',FIX),('data_fixed_oof',NEW)]}
    changes=frames['before'][KEY+MET].copy()
    changes=changes.rename(columns={c:c+'_before' for c in MET})
    for name in ['data_fixed','data_fixed_oof']:
        changes=changes.merge(frames[name][KEY+MET].rename(columns={c:c+'_'+name for c in MET}),on=KEY,validate='one_to_one')
    for c in MET:
        changes[c+'_data_effect']=changes[c+'_data_fixed']-changes[c+'_before']
        changes[c+'_oof_effect']=changes[c+'_data_fixed_oof']-changes[c+'_data_fixed']
        changes[c+'_total_effect']=changes[c+'_data_fixed_oof']-changes[c+'_before']
    changes.to_csv(NEW/'before_after_comparison.csv',index=False,encoding='utf-8-sig')
    fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
    sets=['baseline','production_condition_reports','combined'];x=np.arange(len(sets))
    for i,(name,df) in enumerate(frames.items()):
        avg=df[df.feature_set.isin(sets)].groupby('feature_set')[['average_precision','f1']].mean().reindex(sets)
        for ax,col in zip(axes,['average_precision','f1']):ax.bar(x+(i-1)*.24,avg[col],width=.24,label=name)
    for ax,title in zip(axes,['Average precision','F1 at validation-selected threshold']):
        ax.set_xticks(x,['Baseline','Crop reports','Combined']);ax.set_title(title)
        ax.set_ylim(0,ax.get_ylim()[1]*1.35);ax.legend(fontsize=8,loc='upper right')
    fig.suptitle('Same retrospective test: macro average across 4 crops and 2 models')
    fig.savefig(NEW/'audit_before_after.png',dpi=180);plt.close(fig)
    # Changing the threshold must not change the fitted test probabilities.
    a=pd.read_csv(FIX/'new_sources_predictions.csv')
    b=pd.read_csv(NEW/'new_sources_predictions.csv')
    parity=a.merge(b,on=KEY+['경매일자'],suffixes=('_a','_b'),validate='one_to_one')
    assert len(parity)==len(a)==len(b)
    assert np.allclose(parity.score_a,parity.score_b,atol=1e-12)
    assert np.allclose(changes.average_precision_oof_effect,0,atol=1e-12)
    oldp=pd.read_csv(OLD/'new_sources_predictions.csv')
    base=oldp[oldp.feature_set=='baseline'].merge(b[b.feature_set=='baseline'],on=KEY+['경매일자'],suffixes=('_old','_new'),validate='one_to_one')
    assert np.allclose(base.score_old,base.score_new,atol=1e-12)
    # Every OOF score is generated before its validation origin and target end.
    oof=pd.read_csv(NEW/'threshold_oof_predictions.csv',parse_dates=['경매일자','future_date','fold_start','fold_end','train_max_target'])
    assert (oof.train_max_target<oof.fold_start).all()
    assert (oof['경매일자']>=oof.fold_start).all()
    assert (oof.future_date<=oof.fold_end).all()
    for key,g in oof.groupby(KEY):
        assert g.fold_start.nunique()==5 and g.spike_label.nunique()==2
        row=frames['data_fixed_oof'].set_index(KEY).loc[key]
        assert np.isclose(row.threshold,m.old.choose_threshold(g.spike_label.to_numpy(),g.score.to_numpy()))
        assert row.valid_positive==g.spike_label.sum()
    assert frames['data_fixed_oof'].threshold_identifiable.all()
    for key,g in b.groupby(KEY):
        r=frames['data_fixed_oof'].set_index(KEY).loc[key]
        assert np.isclose(average_precision_score(g.spike_label,g.score),r.average_precision)
        assert np.isclose(f1_score(g.spike_label,g.predicted,zero_division=0),r.f1)
    qa=pd.read_csv(ROOT/'data/current_session/krei/page_quality_audit.csv')
    ev=pd.read_json(ROOT/'data/current_session/krei/evidence_pages.jsonl',lines=True)
    assert ev.apply(lambda r:r['item'] in ({'배추','무'} if r.category=='leaf_root' else {'양파','대파'}),axis=1).all()
    # Real audit counterexamples, not just synthetic string tests.
    known_bad=[('leaf_root_202307.pdf',11),('seasoning_202308.pdf',7),('seasoning_202408.pdf',7),
        ('seasoning_202510.pdf',7),('seasoning_202311.pdf',10),('seasoning_202511.pdf',10)]
    for doc,page in known_bad:assert not ((ev.document==doc)&(ev.page==page)).any(),(doc,page)
    tasks=json.loads((NEW/'llm_tasks.json').read_text(encoding='utf-8'))
    original_tasks=json.loads((OLD/'llm_tasks.json').read_text(encoding='utf-8'))
    original_ids={t['task_id'] for t in original_tasks}
    matched=[t for t in tasks if t['task_id'] in original_ids]
    assert len(matched)==len(original_tasks)==128
    retrieval_quality=[]
    for label,ts in [('before',original_tasks),('after_same_128',matched)]:
        for role in ['validation','test']:
            subset=[t for t in ts if t['role']==role]
            wrong=empty=stale=0
            for t in subset:
                expected='leaf_root_' if t['item'] in ['배추','무'] else 'seasoning_'
                doc=t.get('report_document') or ''
                wrong+=bool(doc) and not doc.startswith(expected)
                empty+=not bool(t.get('evidence','').strip())
                available=t.get('report_available_date')
                stale+=bool(available) and (pd.Timestamp(t['date'])-pd.Timestamp(available)).days>100
            retrieval_quality.append(dict(stage=label,role=role,n=len(subset),wrong_category=wrong,empty_evidence=empty,older_than_100_days=stale))
    pd.DataFrame(retrieval_quality).to_csv(NEW/'retrieval_before_after.csv',index=False,encoding='utf-8-sig')
    for t in tasks:
        if t['evidence_status']=='ok':
            assert t['evidence'].strip() and t['report_available_date']<=t['date'] and t['report_age_days']<=100
            source=ev[(ev.item==t['item'])&(ev.document==t['report_document'])&ev.page.isin(t['report_pages'])]
            assert len(source)==len(t['report_pages'])
        else:assert not t['evidence'] and t['report_document'] is None
    report=['# OCR·품목 분류·검색 근거·OOF 수정 전후 비교','',
        '세 단계는 같은 2026년 상반기 시험 날짜·품목·타깃(+7관측/+20%)·모델 설정을 사용한다.',
        '수정 전 → 자료 처리 수정(기존 단일 분기 임계값 유지) → 같은 자료·확률에 OOF 임계값 적용 순서다.',
        '이미 반복 확인한 시험 구간을 사용하는 후향적 재검증이며 독립적인 새 홀드아웃 검증이 아니다.','',
        '## 실제 자료 검증','',
        f'- 원본 68개 PDF 유지. 전체 {len(qa)}페이지 중 OCR 채택 {int(qa.method.eq("ocr").sum())}페이지.',
        f'- 품목별 근거 {len(ev)}페이지 / {ev.document.nunique()}개 문서. 알려진 오분류 6페이지가 모두 제외되는지 실제 자료로 검사.',
        '- 원래 발행일/월말 가용 가정은 유지. OCR 숫자 오독과 월말 가정의 한계가 사라졌다고 주장하지 않는다.',
        '- 근거는 같은 자료 범주·품목·과거 공개일·100일 이내 조건을 모두 확인. 빈 문서를 건너뛰고, 끝내 없으면 missing_or_stale로 기록.',
        '- OOF: 2024Q4~2025Q4 5개 확장 구간, 학습 정답 종료일 purge, 품목·모델별 pooled F1 임계값. 최종 모델은 기존처럼 2025년 말까지 재학습.',
        '- 전체 52개 비교의 OOF 양성 존재·경계·임계값 재계산 확인. 자료 수정 단계와 OOF 단계의 시험 확률 및 AP 동일성, 원본 기준선 확률 재현 확인.','',
        '## 같은 128개 검색 과제의 품질 비교','',
        '| 단계 / 구간 | 과제 수 | 다른 자료 범주 | 빈 근거 | 100일 초과 |','|---|---:|---:|---:|---:|']
    for r in retrieval_quality:report.append(f"| {r['stage']} / {r['role']} | {r['n']} | {r['wrong_category']} | {r['empty_evidence']} | {r['older_than_100_days']} |")
    report+=['','## 품목·모델 매크로 평균','',
        '| 단계 / 피처 | AP | Precision | Recall | F1 | Accuracy |','|---|---:|---:|---:|---:|---:|']
    for name,df in frames.items():
        for fs in ['baseline','production_condition_reports','combined','paper1_bayesian_state']:
            avg=df[df.feature_set==fs][MET[:5]].mean()
            report.append('| '+name+' / '+fs+' | '+' | '.join(f'{x:.4f}' for x in avg)+' |')
    report+=['','## 양파: 품목별 임계값 문제 수정','',
        '| 단계 / 모델 | 검증 양성 | 임계값 | 알림 수 | AP | Recall | F1 | Accuracy |','|---|---:|---:|---:|---:|---:|---:|---:|']
    for name,df in frames.items():
        for r in df[(df.item=='양파')&(df.feature_set=='baseline')].itertuples():
            report.append(f'| {name} / {r.model} | {r.valid_positive} | {r.threshold:.4f} | {r.alerts} | {r.average_precision:.4f} | {r.recall:.4f} | {r.f1:.4f} | {r.accuracy:.4f} |')
    if (NEW/'llm_metrics.csv').exists():
        assert {(t['task_id'],t['date'],t['actual']) for t in original_tasks if t['role']=='test'}=={(t['task_id'],t['date'],t['actual']) for t in tasks if t['role']=='test'}
        llm_pred=pd.read_csv(NEW/'llm_predictions.csv')
        assert llm_pred[llm_pred.role=='test'].common_complete.all()
        meta=json.loads((NEW/'llm_run_manifest.json').read_text(encoding='utf-8'))
        assert meta['batch_size']==1
        logs=pd.read_json(NEW/meta['inference_log'],lines=True).drop_duplicates(['task_id','mode'],keep='last')
        assert len(logs)==len(tasks)*3 and logs.probability.notna().all()
        for r in logs.itertuples():
            obj=json.loads(r.response)
            assert set(obj)=={'p'} and not isinstance(obj['p'],bool) and np.isfinite(obj['p']) and 0<=obj['p']<=1
            assert np.isclose(obj['p'],r.probability)
            assert hashlib.sha256(r.prompt.encode()).hexdigest()==r.prompt_sha256
            assert '"actual"' not in r.prompt and '"target_date"' not in r.prompt
        combined=b[(b.feature_set=='combined')&(b.model=='ExtraTrees')].copy()
        combined_oof=oof[(oof.feature_set=='combined')&(oof.model=='ExtraTrees')].copy()
        for t in tasks:
            date=pd.Timestamp(t['date'])
            if t['role']=='test':
                saved=combined[(combined.item==t['item'])&(combined['경매일자']==t['date'])]
            else:
                assert pd.Timestamp(t['target_date'])<m.old.TEST_START
                saved=combined_oof[(combined_oof.item==t['item'])&(combined_oof['경매일자']==date)]
            assert len(saved)==1,t['task_id']
            assert np.isclose(saved.iloc[0].score,t['numerical_probability'],atol=1e-12)
        checks_llm=dict(unique_calls=len(logs),validation_tasks=sum(t['role']=='validation' for t in tasks),test_tasks=sum(t['role']=='test' for t in tasks),batch_size=1,all_strict_json_and_prompts_verified=True,all_numeric_test_and_OOF_comparators_verified=True)
        probe=pd.read_json(NEW/'llm_batch_reproducibility.json')
        reference=probe[(probe.batch_size==1)&(probe.replicate==0)]
        repeated=probe[(probe.batch_size==1)&(probe.replicate==1)]
        pair=reference.merge(repeated,on='task_id',suffixes=('_a','_b'))
        assert len(pair)==12 and pair.probability_a.eq(pair.probability_b).all()
        replay=reference.merge(logs[logs['mode']=='standalone'],on='task_id',suffixes=('_probe','_final'))
        assert len(replay)==12 and replay.probability_probe.eq(replay.probability_final).all()
        checks_llm['12_fixed_batch_probabilities_reproduced_in_separate_run']=True
        (NEW/'llm_semantic_verification.json').write_text(json.dumps(checks_llm,indent=2),encoding='utf-8')
        report+=['','## LLM: 동일 시험 88건의 비교','',
            'LLM은 추가된 과거 분기 OOF 표본을 포함해 pooled 임계값을 정한다. 검증 표본 수 변화와 자료 수정 효과가 함께 반영된다.',
            '| 단계 / 모델 | n | AP | Recall | F1 | Accuracy | Brier |','|---|---:|---:|---:|---:|---:|---:|']
        for name,folder in [('before',OLD),('data_fixed_oof',NEW)]:
            lm=pd.read_csv(folder/'llm_metrics.csv')
            for r in lm[(lm.item=='ALL')&(lm.calibration=='raw')].itertuples():
                report.append(f'| {name} / {r.method} | {r.n} | {r.average_precision:.4f} | {r.recall:.4f} | {r.f1:.4f} | {r.accuracy:.4f} | {r.brier:.4f} |')
        test=[t for t in tasks if t['role']=='test'];missing=sum(t['evidence_status']!='ok' for t in test)
        report.append(f'\nLLM 시험 {len(test)}건 중 근거 누락/오래됨 {missing}건. 전체 retrieval/hybrid 지표는 명시적 fallback을 포함한다. 누락된 날짜는 llm_missing_evidence.csv에 남긴다.')
        if (NEW/'llm_evidence_available_metrics.csv').exists():
            report+=['','### 근거가 확보된 동일 시험 표본만 비교','',
                '전체 OOF에서 정한 임계값을 유지하고, 모든 방법을 같은 근거 확보 표본에서 평가했다.',
                '| 방법 | n | AP | Recall | F1 | Accuracy | Brier |','|---|---:|---:|---:|---:|---:|---:|']
            for r in pd.read_csv(NEW/'llm_evidence_available_metrics.csv').itertuples():
                report.append(f'| {r.method} | {r.n} | {r.average_precision:.4f} | {r.recall:.4f} | {r.f1:.4f} | {r.accuracy:.4f} | {r.brier:.4f} |')
    report+=['','## 남아 있는 해석 제한','',
        '- 월보의 자동 추출 피처는 키워드 수·명시적 증감률이다. 본문의 모든 수치 표를 정밀 복원하거나 작황을 측정한 데이터와 같지 않다.',
        '- AP의 자료 수정 효과와 F1/Recall의 임계값 변경 효과를 분리해 해석해야 한다. 알림 감소 자체가 성능 개선을 뜻하지 않는다.',
        '- Bayesian/기준선의 백본과 가중치, 수치모델/LLM의 입력 정보량 차이는 이번 수정으로 통제되지 않았다. 구조 자체의 우열은 결론 내리지 않는다.',
        '- 단일 연간 대파 값, 지역 대리변수, 예보 가용성 근사, 작은 LLM 시험 사건 수와 프롬프트 수정 이력의 제약은 남아 있다.','']
    report+=['','## LLM 배치 재현성 점검과 추가 수정','',
        '- 같은 프롬프트 88개 중 수정 전/배치8 재실행의 확률이 다른 경우 10개, 최대 차이 0.50을 확인했다.',
        '- 별도 12개 사례에서 배치1을 두 번 반복하면 모두 같았지만, 배치1과 배치8 사이에는 7개가 달랐고 최대 차이는 0.70이었다. 모델이 출력한 숫자 자체의 배치 구성 민감성이다.',
        '- 재현성 표본은 앞서 변동한 10개와 대조 2개로 골랐으므로 7/12를 전체 발생 비율로 해석하지 않는다.',
        '- 따라서 배치8 결과는 audit_fixed_data_oof_batch8에 보존하고, 최종 LLM 전체 300과제×3방법을 배치1로 다시 실행했다. 해당 변경은 frozen_protocol의 amendment와 이전 manifest에 남겼다.',
        '- 수정 전 LLM은 배치8이므로, 이전 점수와 최종 점수의 차이는 OCR·OOF·추론 배치 변경이 함께 반영된다. 이를 OCR 단독 개선이나 구조의 인과적 효과로 주장하지 않는다.','']
    (NEW/'AUDIT_RERUN_COMPARISON.md').write_text('\n'.join(report),encoding='utf-8')
    checks=dict(baseline_probabilities_reproduced=True,threshold_only_AP_and_scores_unchanged=True,
        frozen_input_and_scoring_code_unchanged=True,
        all_52_OOF_groups_purged_and_two_class=True,known_six_wrong_pages_excluded=True,
        all_52_saved_metric_groups_recomputed=True,
        all_selected_evidence_asof_correct_crop_nonempty_or_explicit_missing=True)
    (NEW/'audit_verification.json').write_text(json.dumps(checks,indent=2),encoding='utf-8')
    paths=[ROOT/'scripts'/n for n in ['repair_crop_reports.py','audit_temporal_oof.py','run_current_session_models.py',
        'run_local_event_forecasting_llm.py','evaluate_current_session.py','compare_audit_reruns.py','run_audit_reruns.py']]
    (NEW/'audit_code_hashes.json').write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},indent=2),encoding='utf-8')
    print('\n'.join(report),flush=True)

if __name__=='__main__':main()
