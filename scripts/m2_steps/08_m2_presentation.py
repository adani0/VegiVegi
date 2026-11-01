"""Package the separated eight-step workflow into a 10-minute M2 evidence set.

No slide editing, model fitting, or inference takes place here. Prior audited
results and the current training run are explicitly different evidence sets.
"""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
import pandas as pd
from workflow_common import ROOT,OUT,stage_dir,write_csv,write_json,write_text,copy_artifact,cached_audit_status

LATEST=ROOT/'model_results/audit_fixed_data_oof'
STEPS=['01_data_check','02_eda','03_cleaning','04_features_targets','05_model_inputs','06_train_evaluate','07_feedback']

def relative(path):
    try:return Path(path).relative_to(ROOT).as_posix()
    except ValueError:return str(path)

def load_json(path):
    return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {}

def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    out=stage_dir('08_m2_presentation');tables=out/'assets/tables';figures=out/'assets/figures'
    tables.mkdir(parents=True,exist_ok=True);figures.mkdir(parents=True,exist_ok=True)
    cache=cached_audit_status();write_json(out/'cached_audit_status.json',cache)
    inventory=[]
    def add(source,requirement,role,destination=None,note=''):
        source=Path(source);exists=source.is_file()
        if exists and destination is not None:copy_artifact(source,destination)
        inventory.append(dict(requirement=requirement,role=role,source=relative(source),
            status='available' if exists else 'missing',bytes=source.stat().st_size if exists else None,
            sha256=hashlib.sha256(source.read_bytes()).hexdigest() if exists else None,
            packet_copy=relative(destination) if exists and destination else '',note=note))
    for step in STEPS:
        folder=OUT/step
        files=sorted(p for p in folder.rglob('*') if p.is_file()) if folder.is_dir() else []
        if not files:
            add(folder,step,'ordered_workflow',note='선행 단계 산출물이 없음')
        for path in files:
            if path.suffix.lower() not in {'.csv','.json','.md','.txt','.png','.npz'}:continue
            legacy='auxiliary_legacy_eda' in path.parts
            destination=None
            packet_name=path.relative_to(folder).as_posix().replace('/','__')
            if path.suffix.lower()=='.png':destination=figures/f'{step}__{packet_name}'
            elif path.suffix.lower()=='.csv' and path.stat().st_size<=1_000_000:
                destination=tables/f'{step}__{packet_name}'
            add(path,step,'historical_descriptive_only' if legacy else 'ordered_workflow',destination,
                '과거 전 기간 시장 프로필. 예측 입력·성능 근거가 아님' if legacy else '')
    add(ROOT/'slides/M1_agri_price_spike_PCS_basic.pdf','문제 정의·진행 상황','M1_reference')
    add(ROOT/'docs/M1_EXECUTION_ORDER.md','문제 정의·진행 상황','M1_plan')
    dimension=ROOT/'model_results/m2_dimension_reduction'
    for name in ['pca_variance.csv','pca_loadings.csv','cluster_selection.csv','cluster_profiles.csv']:
        add(dimension/name,'차원 축소·군집화','historical_descriptive_only',tables/name,
            '전기간 급등비율·희소 시장 행 시차·기존 기상 표준화를 포함한 보조 EDA. 예측 피처로 사용하지 않음')
    for name in ['pca_market_item.png','tsne_market_item.png','umap_market_item.png']:
        add(dimension/name,'차원 축소·군집화','historical_descriptive_only',figures/name,
            '기존 임베딩을 다시 실행한 것으로 표현하지 않음')
    add(dimension/'alternatives/alternative_cluster_scores.csv','차원 축소·군집화','historical_descriptive_only',tables/'alternative_cluster_scores.csv')
    check=load_json(LATEST/'audit_verification.json');semantic=load_json(LATEST/'llm_semantic_verification.json');llm_run=load_json(LATEST/'llm_run_manifest.json')
    national_verified=cache.get('verified') is True and bool(check) and all(v is True for v in check.values())
    llm_verified=(national_verified and semantic.get('all_strict_json_and_prompts_verified') is True
        and semantic.get('all_numeric_test_and_OOF_comparators_verified') is True and llm_run.get('batch_size')==1)
    for name in ['new_sources_metrics.csv','before_after_comparison.csv','retrieval_before_after.csv','llm_metrics.csv','llm_evidence_available_metrics.csv','llm_missing_evidence.csv']:
        approved=llm_verified if name.startswith('llm_') else national_verified
        add(LATEST/name,'이전 검증 실험','previously_verified_audit' if approved else 'cached_unverified_archived',tables/name,
            '이번 06단계에서 새로 실행한 결과와 구분' if approved else '현재 입력/코드 또는 검증이력과 불일치; 현재 성능으로 제시하지 않음')
    add(LATEST/'audit_before_after.png','피드백 반영','previously_verified_audit' if national_verified else 'cached_unverified_archived',figures/'audit_before_after.png')
    add(LATEST/'AUDIT_RERUN_COMPARISON.md','피드백 반영','audit_report')
    add(ROOT/'model_results/m1_ordered/06_market_external/metrics.csv','시장·수입 피드백','legacy_market_import_exploration',note='단일 검증 분기 임계값의 과거 보조 실험. 최신 전국 OOF 검증과 구분')
    ml_columns=['feature_set','model','average_precision','precision','recall','f1','accuracy','aggregation']
    ml=pd.DataFrame(columns=ml_columns)
    if national_verified and (LATEST/'new_sources_metrics.csv').is_file():
        old=pd.read_csv(LATEST/'new_sources_metrics.csv')
        if not old.threshold_method.eq('pooled_oof').all() or not old.threshold_identifiable.all():raise ValueError('Cached national threshold validation is incomplete')
        ml=old.groupby(['feature_set','model'],as_index=False)[['average_precision','precision','recall','f1','accuracy']].mean()
        ml['aggregation']='macro_mean_across_four_commodities; previous_audit_run'
    write_csv(out/'approved_model_summary.csv',ml)
    llm=pd.DataFrame(columns=['method','n','average_precision','recall','f1','accuracy'])
    if llm_verified and (LATEST/'llm_metrics.csv').is_file():
        old=pd.read_csv(LATEST/'llm_metrics.csv');llm=old[(old.item=='ALL')&(old.calibration=='raw')].copy()
    write_csv(out/'llm_summary.csv',llm)
    # Current training is inventoried; file existence is not a claim of fitting.
    train_dir=OUT/'06_train_evaluate';plan=load_json(train_dir/'plan/modeling_plan.json')
    stored_runs=[];current_fit=pd.DataFrame();smoke=pd.DataFrame()
    for kind in ['fit','smoke']:
        folder=train_dir/kind;manifest_path=folder/'training_run_manifest.json';manifest=load_json(manifest_path)
        input_hashes=manifest.get('input_sha256',{})
        hash_matches=bool(input_hashes) and all((OUT/'05_model_inputs'/name).is_file() and
            hashlib.sha256((OUT/'05_model_inputs'/name).read_bytes()).hexdigest()==expected
            for name,expected in input_hashes.items())
        completed=manifest.get('status')=='completed' and manifest.get('fit_executed') is True
        eligible=bool(completed and kind=='fit' and manifest.get('run_type')=='full'
            and manifest.get('benchmark_eligible') is True and hash_matches and (folder/'metrics.csv').is_file())
        stored_runs.append(dict(directory=relative(folder),manifest=relative(manifest_path),
            status=manifest.get('status','missing'),run_type=manifest.get('run_type',kind),
            fit_executed=manifest.get('fit_executed') is True,input_hash_matches=hash_matches,
            metrics_present=(folder/'metrics.csv').is_file(),benchmark_eligible=eligible,
            model_names=manifest.get('models',[]),items=manifest.get('items',[]),epochs=manifest.get('epochs'),
            completed_utc=manifest.get('completed_utc'),neuralprophet_connected=manifest.get('neuralprophet_connected') is True))
        if eligible:current_fit=pd.read_csv(folder/'metrics.csv')
        if kind=='smoke' and completed and hash_matches and (folder/'metrics.csv').is_file():
            smoke=pd.read_csv(folder/'metrics.csv');smoke['presentation_use']='integration_check_only_not_benchmark'
    benchmark_available=any(r['benchmark_eligible'] for r in stored_runs)
    if current_fit.empty:current_fit=pd.DataFrame(columns=['item','model','policy','n','average_precision','f1','run_type'])
    if smoke.empty:smoke=pd.DataFrame(columns=['item','model','policy','n','run_type','presentation_use'])
    write_csv(out/'current_full_fit_summary.csv',current_fit)
    write_csv(out/'integration_smoke_summary.csv',smoke)
    current_run=dict(plan_available=bool(plan),latest_invocation_fit_requested=plan.get('fit_requested') is True,
        latest_invocation_run_type=plan.get('run_type'),
        input_contract_available=(OUT/'05_model_inputs/input_contract.json').is_file(),
        neuralprophet_series_available=(OUT/'05_model_inputs/neuralprophet_series.csv').is_file(),
        stored_training_runs=stored_runs,full_fit_benchmark_available=benchmark_available,
        smoke_is_benchmark=False,
        interpretation='Latest plan-only invocation does not refit prior stored results. Only completed full fits with matching current input hashes are benchmark-eligible. Smoke is integration evidence only. NeuralProphet return scores are not event probabilities.')
    write_json(out/'current_training_status.json',current_run)
    required={
        '문제 정의와 진행 상황':[OUT/'01_data_check/data_check.json',OUT/'07_feedback/feedback_matrix.csv'],
        '데이터 정제':[OUT/'03_cleaning/01_cleaning_counts.csv',OUT/'03_cleaning/cleaning_protocol.json'],
        '탐색 결과':[OUT/'02_eda/findings.csv',OUT/'02_eda/event_rates_m1_grid.csv',OUT/'02_eda/quarter_event_availability.csv'],
        '차원 축소와 군집화':[dimension/'pca_variance.csv',dimension/'cluster_selection.csv',dimension/'alternatives/alternative_cluster_scores.csv'],
        '모델링 계획':[OUT/'04_features_targets/feature_manifest.json',OUT/'05_model_inputs/input_contract.json',train_dir/'plan/modeling_plan.json',train_dir/'plan/oof_fold_counts.csv']}
    requirement_rows=[]
    for name,paths in required.items():
        missing=[p for p in paths if not p.is_file()]
        requirement_rows.append(dict(requirement=name,status='available' if not missing else 'missing',
            expected_files='; '.join(relative(p) for p in paths),missing_files='; '.join(relative(p) for p in missing)))
    write_csv(out/'requirement_evidence.csv',pd.DataFrame(requirement_rows))
    pages=[
        (1,'문제 정의와 M1 이후 진행',30,'전국 네 품목의 미래 가격 급등을 예측한다.','다음 7번째 관측일 +20% 사건을 유지하며 7달력일과 구분한다.'),
        (2,'M1 피드백과 반영 범위',45,'예측기간·수입·품목·시장·event forecasting 질문을 근거와 연결했다.','수행한 실험과 미확인 부분을 구분한다. 통합모델 비교를 완료했다고 표현하지 않는다.'),
        (3,'데이터 표본과 분석 단위',40,'한 행의 의미와 전국가격 계산을 먼저 설명한다.','날짜×시장×품목의 집계 행이며 전국가격은 총금액/총물량이다.'),
        (4,'정제와 피처·정답 생성',55,'행을 고치는 처리와 예측문제를 만드는 처리를 분리했다.','03은 비양수·키·가격 정제, 04는 과거 입력·미래 정답·시간분할이다. 정제 전후 건수와 제외 이유를 제시한다.'),
        (5,'EDA: 관측 간격과 사건 확보',55,'7관측의 달력 간격과 분기별 사건 수가 검증 설계에 영향을 준다.','분기 말까지 정답이 확정되는 사건을 구분하고 양파의 사건 부족을 OOF 설계에 연결한다.'),
        (6,'EDA: 시장 규모와 전국가격',50,'단순 평균과 물량가중 가격은 다른 통계량이다.','시장별 가중 학습과 전국가격 집계를 구분하고 차이가 큰 날짜의 시장 구성을 점검한다.'),
        (7,'PCA와 군집화: 보조 EDA',70,'프로필의 군집은 거래량 표현에 민감하다.','PCA 적재량·군집 대안을 중심으로, t-SNE·UMAP은 보조 그림으로 사용한다. 과거 프로필을 예측 입력으로 쓰지 않는다.'),
        (8,'모델별 입력 변환과 학습·평가',65,'같은 정답에 대해 모델에 필요한 형태로만 입력을 바꾼다.','05에서 ML의 X/y와 NeuralProphet의 ds/y를 분리한다. 합성 관측 인덱스의 하루는 달력 하루가 아니다. 06은 학습 구간 내 결측·스케일링과 OOF, NeuralProphet 가격→급등 변환을 수행한다. 예측 수익률을 사건 확률로 부르지 않는다.'),
        (9,'외생자료와 문헌 피드백',45,'입력 가용 시점과 비교 범위를 명확히 한다.','산지 기상·과거 예보·월보 OCR와 실제 공개일 가정을 구분한다. 논문은 공개 수식/구조의 독립 적용이다.'),
        (10,'재검증 결과와 새 학습 실행 상태',65,'이전 검증 결과와 이번 학습 결과를 섞지 않는다.','기존 OOF 검증과 실제 06단계 manifest를 나눠 제시한다. NeuralProphet 연결·시험 실행·전체 실험을 구분하고 다른 목적함수·입력정보의 한계를 설명한다.'),
        (11,'남은 불확실성과 다음 분석',50,'새 기간에서 검증할 설계가 필요하다.','반복 확인한 시험기간, OCR 수치·발표일 근사, 실제 산지 비중, 작은 LLM 사건 수, 모델별 정보량 차이를 남긴다.'),
        (12,'결론과 질의응답',30,'M2의 중심은 정제·EDA·차원 축소·군집화의 실제 근거다.','복잡한 보강의 우월성을 가정하지 않고, 질문별 관측 결과와 다음 비교 조건을 말한다.')]
    assert sum(p[2] for p in pages)==600
    sources={
        1:[OUT/'01_data_check/data_check.json',ROOT/'slides/M1_agri_price_spike_PCS_basic.pdf'],
        2:[OUT/'07_feedback/feedback_matrix.csv'],3:[OUT/'01_data_check/panel_head.csv',OUT/'01_data_check/panel_schema.csv'],
        4:[OUT/'03_cleaning/01_cleaning_counts.csv',OUT/'03_cleaning/cleaning_protocol.json',OUT/'04_features_targets/feature_protocol.json'],
        5:[OUT/'02_eda/quarter_completed_event_counts.png',OUT/'02_eda/findings.csv'],
        6:[OUT/'02_eda/national_aggregation_comparison.png',OUT/'02_eda/market_volume_influence.csv'],
        7:[dimension/'pca_loadings.csv',dimension/'pca_variance.csv',dimension/'alternatives/alternative_cluster_scores.csv'],
        8:[OUT/'05_model_inputs/input_contract.json',train_dir/'plan/modeling_plan.json',train_dir/'plan/oof_fold_counts.csv'],
        9:[OUT/'07_feedback/feedback_matrix.csv',LATEST/'retrieval_before_after.csv'],
        10:[out/'current_training_status.json',out/'approved_model_summary.csv',out/'llm_summary.csv'],
        11:[OUT/'07_feedback/external_source_inventory.json',LATEST/'AUDIT_RERUN_COMPARISON.md'],12:[out/'requirement_evidence.csv']}
    pages=[(*p,'; '.join(relative(s) for s in sources[p[0]])) for p in pages]
    write_csv(out/'page_plan.csv',pd.DataFrame(pages,columns=['page','title','seconds','message','speaker_notes','evidence']))
    write_csv(out/'presentation_source_status.csv',pd.DataFrame([dict(page=i,source=relative(p),status='available' if p.is_file() else 'missing') for i,paths in sources.items() for p in paths]))
    write_csv(out/'evidence_inventory.csv',pd.DataFrame(inventory))
    lines=['# M2 발표 준비: 분리한 8단계 코드와 10분 구성','',
        '슬라이드 작성용 구성안이다. 기존 TeX·PDF를 편집하거나 모델을 학습하지 않는다.','',
        '## 처리 순서','',
        '데이터 확인 → EDA → 정제 → 피처·정답 생성 → 모델별 입력 변환 → 학습·평가 → 피드백 반영 → M2 발표.','',
        '## 필수 내용과 근거','', '| 항목 | 상태 | 근거 |','|---|---|---|']
    for r in requirement_rows:lines.append(f"| {r['requirement']} | {r['status']} | {r['expected_files']} |")
    lines+=['','## 페이지별 구성','', '발화 시간 합계 600초. 실제 연습에서 전환 시간을 고려한다.','']
    for number,title,seconds,message,notes,evidence in pages:
        lines += [f'### {number}. {title} ({seconds}초)','',message,'',notes,'',f'근거: {evidence}','']
    lines+=['## 실행·해석 구분','',
        '- 03은 정제만, 04는 피처·정답과 분할, 05는 모델 입력 형식, 06은 학습·평가를 담당한다.',
        '- NeuralProphet은 실제 관측 순서에 합성 ds를 붙여 +7관측을 보존한다. 이 ds로 달력 계절성을 해석하지 않는다.',
        '- NeuralProphet은 가격 회귀 후 급등으로 변환하는 비교 모델이다. 예측 수익률을 사건 확률로 보고 Brier/Log loss를 적용하지 않는다.',
        '- 모델 입력 파일·코드가 있다는 사실은 전체 학습이 완료됐다는 뜻이 아니다. current_training_status.json과 06의 실제 실행 manifest를 확인한다.',
        f"- 현재 입력과 일치하는 전체 학습 결과: {'있음; current_full_fit_summary.csv' if benchmark_available else '없음; 계획 또는 통합 확인 결과를 성능 비교로 사용하지 않음'}.",
        '- 06/smoke는 소수 원점·낮은 epoch의 연결 확인이다. integration_smoke_summary.csv는 성능표나 최종 우열 판단에 사용하지 않는다.',
        '- 06/fit은 현재 입력 해시·완료 상태·benchmark_eligible이 모두 맞을 때만 current_full_fit_summary.csv로 연결한다. 계획만 다시 출력해도 이전 fit/smoke를 이번에 재실행했다고 표현하지 않는다.',
        f"- 이전 전국 감사 결과의 현재 입력/코드 해시 일치: {'통과' if national_verified else '미확인 또는 불일치; 현재 성능으로 제시하지 않음'}.",
        f"- 이전 LLM 감사 결과: {'배치1·응답·수치모델 연결 검증' if llm_verified else '미확인 또는 누락; 현재 성능으로 제시하지 않음'}.",
        '- approved_model_summary.csv와 llm_summary.csv는 이전 감사 실행의 결과다. 이번 분리한 학습 실행과 출처를 구분한다.',
        '- 기존 시장·수입 실험은 단일 검증 분기의 보조 결과다. 최신 전국 OOF와 동일 검증을 완료했다고 말하지 않는다.',
        '- PCA·군집·t-SNE·UMAP은 과거 기술적 보조 EDA이며 현재 모델 입력이 아니다.','']
    write_text(out/'presentation_outline.md','\n'.join(lines))
    write_json(out/'packet_manifest.json',dict(stage='08_m2_presentation',presentation_seconds=600,pages=len(pages),
        national_metrics_verified=national_verified,llm_metrics_verified=llm_verified,cached_audit_status=cache,
        evidence_available=sum(r['status']=='available' for r in inventory),evidence_missing=sum(r['status']=='missing' for r in inventory),
        latest_result_root=relative(LATEST),current_training_status=relative(out/'current_training_status.json'),
        current_full_fit_benchmark_available=benchmark_available,
        slides_modified=False,model_training_run=False,historical_embeddings_predictive_inputs=False))
    print(f'08 M2 evidence packet: {out}',flush=True)

if __name__=='__main__':main()
