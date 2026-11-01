"""Map M1 questions to actual experiments, evidence, unresolved limits and reruns."""
import argparse,subprocess,sys
import pandas as pd
from workflow_common import ROOT,stage_dir,write_csv,write_json,write_text,copy_artifact,cached_audit_status

LATEST=ROOT/'model_results/audit_fixed_data_oof'

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--rerun-audit',action='store_true',help='Run the expensive corrected national-source and local-LLM experiments, not just collect evidence.')
    p.add_argument('--llm-python',default=r'C:\Users\USER\anaconda3\envs\torch_gpu\python.exe')
    args=p.parse_args(argv);out=stage_dir('07_feedback')
    if args.rerun_audit:
        subprocess.run([sys.executable,str(ROOT/'scripts/run_audit_reruns.py'),'--llm-python',args.llm_python],cwd=ROOT,check=True)
    provenance=cached_audit_status();write_json(out/'cached_audit_provenance.json',provenance)
    entries=[
        ('7관측을 택한 이유·태풍 영향','3/7/14관측×10/15/20%와 관측/과거 예보 비교','model_results/m1_ordered/04_sensitivity_metrics.csv','historical_single_quarter','민감도는 타깃이 달라짐. 과거 예보의 공개시점·hindcast 한계'),
        ('수입산 영향','KATI 월별 수입량·단가 추가','model_results/m1_ordered/06_market_external/metrics.csv','historical_market_single_quarter','월말+15일 가용 가정. 실제 공개일 미확인, 시장별 임계값 OOF 미적용'),
        ('품목별 모델인가 통합 모델인가','네 품목 별도 학습','model_results/audit_fixed_data_oof/new_sources_metrics.csv','verified_national_oof','통합 모델과의 최신 동조건 비교는 완료로 표시하지 않음'),
        ('전국과 시장별·가중치','전국 총금액/총물량; 시장별 공통 목표일 및 가중 loss','model_results/m1_ordered/06_market_external/common_calendar_coverage.csv','historical_market_single_quarter','전국가격 집계와 시장별 학습 가중치는 별개. 시장별 경보 지표는 이전 분기 임계값'),
        ('event forecasting·논문 두 편','베이지안 수식/상태모델 및 LLM 단독/검색/수치모델 결합','model_results/audit_fixed_data_oof/AUDIT_RERUN_COMPARISON.md','verified_national_oof','position paper·survey의 독립 적용. 원문 전체 학습 재현이 아님'),
        ('OCR·품목 분류·빈 근거','한국어 OCR, 공동 품목 제외, as-of 검색과 명시적 누락','model_results/audit_fixed_data_oof/retrieval_before_after.csv','verified_ingestion','자동 수치 복원은 완전하지 않음. 근거 미확보 시험 2건은 따로 평가'),
        ('양파 검증 급등 0건','5분기 OOF 임계값, 품목별 비교','model_results/audit_fixed_data_oof/threshold_oof_predictions.csv','verified_national_oof','Recall·F1·오경보를 함께 비교. 과잉 경보가 완전히 해소된 것은 아님'),
        ('LLM 재현성','배치1 고정 재추론 및 독립 반복 비교','model_results/audit_fixed_data_oof/llm_semantic_verification.json','verified_fixed_batch','작은 88건 시험과 프롬프트 수정 이력. 기존 배치8과의 차이를 OCR 효과로 단정하지 않음')]
    rows=[];artifacts=[]
    for i,(question,action,path,tier,limit) in enumerate(entries,1):
        source=ROOT/path
        status='available' if source.is_file() else 'missing'
        if tier.startswith('verified') and not provenance['verified']:
            tier='cached_unverified_current_input';status='stale_or_unverified' if source.is_file() else 'missing'
        rows.append(dict(order=i,feedback=question,implemented=action,evidence=path,
            status=status,evidence_tier=tier,remaining_limit=limit))
    write_csv(out/'feedback_matrix.csv',pd.DataFrame(rows))
    names=['AUDIT_RERUN_COMPARISON.md','before_after_comparison.csv','retrieval_before_after.csv',
        'new_sources_metrics.csv','llm_metrics.csv','llm_evidence_available_metrics.csv','llm_missing_evidence.csv',
        'audit_verification.json','llm_semantic_verification.json','audit_before_after.png']
    cache_folder='latest_verified' if provenance['verified'] else 'cached_unverified'
    for name in names:artifacts.append(copy_artifact(LATEST/name,out/cache_folder/name))
    for label,path in [('m1_sensitivity','model_results/m1_ordered/04_sensitivity_metrics.csv'),
        ('market_import','model_results/m1_ordered/06_market_external/metrics.csv')]:
        artifacts.append(copy_artifact(ROOT/path,out/'historical_supplemental'/(label+'.csv')))
    write_json(out/'artifact_inventory.json',artifacts)
    write_json(out/'external_source_inventory.json',[
        dict(role=role,path=str(path.relative_to(ROOT)),available=path.is_file()) for role,path in [
            ('OCR page decisions',ROOT/'data/current_session/krei/page_quality_audit.csv'),
            ('crop evidence',ROOT/'data/current_session/krei/evidence_pages.jsonl'),
            ('origin observed weather',ROOT/'data/current_session/weather/region_observed.csv'),
            ('archived forecasts',ROOT/'data/current_session/weather/region_forecasts.csv'),
            ('annual production assumptions',ROOT/'data/current_session/production/annual_production.csv')]])
    write_text(out/'report.md','''# 07 M1 피드백 반영

feedback_matrix.csv에서 질문 → 수행한 실험 → 실제 파일 → 남은 한계를 연결한다.

- latest_verified는 수정 후 전국 OOF·고정 배치 LLM 결과다. historical_supplemental은 이전 분기 임계값의 시장·수입·기간 비교다.
- 이전 시장·수입 실험에 전국 OOF 수정이 자동 적용됐다고 표현하지 않는다.
- 기본 실행은 검증된 결과와 근거를 모은다. 새 자료 수집·OCR·모델 학습을 다시 수행하지 않는다.
- 전체 수정 실험을 재실행하려면 `python scripts/m2_steps/07_feedback.py --rerun-audit`. OCR→단일분기 대조→OOF→고정배치 LLM→검증 순서이며 시간이 걸린다.
- 분리한 06 학습·평가의 실행 상태와 NeuralProphet 결과는 06_train_evaluate에서 확인한다. 코드 연결과 전체 실험 완료를 구분한다.
- 통합 모델 비교, 실제 공표일 확인, 정확한 출하지 비중 등 미완료 범위를 별도로 남긴다.
- 추가 변수·복잡한 모델이 개선됐다는 가정 없이 같은 조건의 수치 차이를 보고한다.
''')
    print(f'07 feedback: {out}; rerun={args.rerun_audit}',flush=True)

if __name__=='__main__':main()
