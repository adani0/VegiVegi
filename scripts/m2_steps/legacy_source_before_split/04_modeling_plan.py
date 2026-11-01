"""Export input/target/baselines/OOF/metrics, with optional explicit baseline fits."""
import argparse,json
import pandas as pd
from workflow_common import ROOT,OUT,stage_dir,write_csv,write_json,write_text,copy_artifact,require,load_legacy,cached_audit_status

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fit',action='store_true',help='Actually fit the selected M1 classifiers using pooled OOF. Default exports the plan only.')
    p.add_argument('--models',nargs='+',choices=['LogisticRegression','RandomForest','ExtraTrees','HistGradientBoosting'],default=['LogisticRegression','ExtraTrees'])
    args=p.parse_args(argv);out=stage_dir('04_modeling_plan');prep=OUT/'03_preprocessing'
    require(prep/'feature_panel.csv','03');m=load_legacy()
    f=pd.read_csv(prep/'feature_panel.csv',parse_dates=['경매일자','future_date'])
    groups=json.loads((prep/'feature_manifest.json').read_text(encoding='utf-8'))
    models=m.nat.model_definitions()
    write_json(out/'modeling_plan.json',dict(
        task='commodity-specific binary event forecasting (not detection of an already observed anomaly)',
        target='Y(t)=1 if P(t+7 observed dates)/P(t)-1 >= .20, otherwise 0',
        prediction_time='after origin trading day close; future realization excluded',
        input_groups=groups,models={k:repr(v) for k,v in models.items()},
        simple_references=['never issue alert','alert if observed past7 return >=.20'],
        validation='2024Q4..2025Q4 expanding quarterly OOF; purge train label end; pooled F1 threshold per item/model',
        final_fit='all eligible observations with target date<=2025-12-31',test='2026 H1, previously inspected retrospective period',
        metrics=['average_precision','precision','recall','f1','accuracy','alerts','false_alerts'],
        sensitivity='horizon3/7/14 x threshold10/15/20 percent; changed target, not a single-task leaderboard',
        extra_horizons='14/28-observation/import variants remain supplemental existing evidence; not redefine M1 baseline',
        selected_fit_models=args.models,fit_executed=args.fit,integrated_model='not assumed completed; item models are the primary scope',
        neuralprophet='legacy price-regression-to-alarm comparator; not a directly comparable current event classifier'))
    rows=[]
    import audit_temporal_oof as temporal
    for item in m.old.ITEMS:
        frame=f[f.item==item].copy();frame['spike_label']=frame.spike_label.astype('Int64')
        for start,end,train,valid in temporal.folds(frame):
            rows.append(dict(item=item,fold_start=str(start.date()),fold_end=str(end.date()),train_n=len(train),
                train_positive=int(train.spike_label.sum()),valid_n=len(valid),valid_positive=int(valid.spike_label.sum()),
                train_latest_target=str(train.future_date.max().date()),fold_has_both_classes=valid.spike_label.nunique()==2))
    write_csv(out/'oof_fold_counts.csv',pd.DataFrame(rows))
    feature_rows=[dict(item=item,feature_set=config,feature=col) for item,configs in groups.items() for config,cols in configs.items() for col in cols]
    write_csv(out/'input_feature_dictionary.csv',pd.DataFrame(feature_rows))
    verified=ROOT/'model_results/audit_fixed_data_oof/new_sources_metrics.csv'
    provenance=cached_audit_status();write_json(out/'cached_audit_provenance.json',provenance)
    if verified.exists():
        v=pd.read_csv(verified);reference=v[v.feature_set=='baseline'] if provenance['verified'] else v.iloc[:0]
        write_csv(out/'previously_verified_baselines.csv',reference)
    if args.fit:
        metrics=[];predictions=[];temporal.OOF.clear()
        for item in m.old.ITEMS:
            frame=f[f.item==item].copy();frame['spike_label']=frame.spike_label.astype('Int64')
            for name in args.models:
                print('FIT',item,name,flush=True)
                row,pred=temporal.experiment(frame,groups[item]['m1_full'],name,models[name],dict(item=item,feature_set='m1_full'),method='pooled_oof')
                metrics.append(row);predictions.append(pred)
        write_csv(out/'fitted_metrics.csv',pd.DataFrame(metrics))
        write_csv(out/'fitted_predictions.csv',pd.concat(predictions,ignore_index=True))
        write_csv(out/'fitted_oof_predictions.csv',pd.concat(temporal.OOF,ignore_index=True))
    write_text(out/'report.md','''# 04 모델링 계획

기본 실행은 계획과 검증 구간만 출력한다. 이번 정리에서 새 모델을 학습한 것으로 표현하지 않는다.

- M1 입력 비교: 가격 → 가격+물량 → 달력·계절·시장 구성 추가. 실제 열은 input_feature_dictionary.csv.
- 네 품목은 별도로 학습. 무경보/과거 변화율 규칙, Logistic/RandomForest/ExtraTrees/HistGradientBoosting과 비교.
- AP·Recall 중심, Precision·F1·Accuracy·알림 수 동시 보고. AP는 PR곡선의 사다리꼴 면적과 구분.
- 단일 검증 분기에 사건이 없어도 임계값을 임의 선택하지 않는다. 5분기 OOF를 모아 품목·모델별 F1로 결정한다.
- 시험일을 보고 모델·임계값을 고르지 않는다. 이미 본 2026년 시험 구간이므로 후향적 실험이다.
- previously_verified_baselines.csv는 이전에 실제 실행·검증한 최신 결과의 사본이다.
- 현재 입력·코드가 frozen_protocol의 해시와 맞을 때만 검증 결과를 연결한다. 불일치하면 사본은 빈 표로 두고 cached_audit_provenance.json에 이유를 기록한다.
- 새 학습은 `python scripts/m2_steps/04_modeling_plan.py --fit`로 명시한다. 기본 Logistic/ExtraTrees, --models로 M1 네 모델 중 선택 가능.
- 신규 자료·논문·수입·시장 실험은 05 피드백 단계에서 기존/최신 여부를 구분한다.
''')
    print(f'04 modeling plan; fit={args.fit}: {out}',flush=True)

if __name__=='__main__':main()
