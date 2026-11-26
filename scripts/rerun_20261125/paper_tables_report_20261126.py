"""Verify and export complete, matched paper tables without altering old runs."""
from pathlib import Path
import json,hashlib,shutil,zipfile
import numpy as np
import pandas as pd
import joblib
import core as c
import paper_tables_20261126 as p
from report_results import locate,md,choose

OUT=p.OUT;SOURCE=p.SOURCE
M=['average_precision','precision','recall','f1','accuracy','oof_ap']
def read(path):return pd.read_csv(path,float_precision='round_trip')
def load(path):return json.loads(Path(path).read_text(encoding='utf-8'))

def main():
    protocol=load(OUT/'protocol.json');assert protocol['script_sha256']==c.sha(p.__file__)
    for key,path in [('source_sha256',SOURCE/'national_ifs.csv'),('groups_sha256',SOURCE/'groups.json'),('existing_metrics_sha256',SOURCE/'all_metrics.csv')]:assert protocol[key]==c.sha(path)
    base=read(SOURCE/'all_metrics.csv')
    base=base[(base.scope=='national')&(base.h==7)&np.isclose(base.tau,.2)&(base.variant==0)&base.model.isin(p.MODELS)&base.tag.isin(p.TAGS)].copy()
    assert len(base)==88
    base['artifact_path']=[str(locate(row).relative_to(c.ROOT)) for _,row in base.iterrows()];base['origin']='reused_v01'
    added=[]
    for path in (OUT/'experiments_v2').glob('*/metrics.json'):
        r=load(path);r.update(artifact_path=str(path.parent.relative_to(c.ROOT)),origin='completed_20261126');added.append(r)
    assert len(added)==40
    allrows=pd.concat([base,pd.DataFrame(added)],ignore_index=True)
    assert len(allrows)==128 and not allrows.duplicated(['item','model','tag']).any()
    f=pd.read_csv(SOURCE/'national_ifs.csv',parse_dates=['경매일자','future_date'])
    for item in c.ITEMS:
        g=f[f.item==item].sort_values('경매일자');assert np.allclose(g.future_price,g['가격_원kg'].shift(-7),equal_nan=True)
        assert g.future_date.equals(g['경매일자'].shift(-7))
        known=g.future_price.notna();assert np.array_equal(g.loc[known,'spike_label'],(g.loc[known,'future_price']/g.loc[known,'가격_원kg']-1>=.2).astype(int))
    for _,r in allrows.iterrows():
        folder=c.ROOT/r.artifact_path;v=read(folder/'oof.csv');t=read(folder/'test.csv')
        assert len(t)==148 and len(v)==(353 if r['item']=='양파' else 354)
        assert (pd.to_datetime(v.train_max_target)<pd.to_datetime(v['경매일자'])).all()
        target=f[f.item==r['item']][['경매일자','future_date','spike_label']]
        for data in [v,t]:
            data['경매일자']=pd.to_datetime(data['경매일자']);z=data.merge(target,on='경매일자',suffixes=('','_expected'),validate='one_to_one')
            assert len(z)==len(data) and (pd.to_datetime(z.future_date)==z.future_date_expected).all() and (z.spike_label==z.spike_label_expected).all()
        threshold=c.threshold(v.spike_label,v.score);assert np.isclose(threshold,r.threshold)
        assert all(np.isclose(c.metrics(t.spike_label,t.score,threshold)[key],r[key]) for key in M if key!='oof_ap')
        assert np.isclose(c.metrics(v.spike_label,v.score,threshold)['average_precision'],r.oof_ap)
    replay=[];hashes=0
    for path in (OUT/'fits').glob('*/record.json'):
        r=load(path);assert c.sha(path.parent/'model.joblib')==r['model_sha256'];hashes+=1
        boundary=pd.Timestamp(r['valid_min']).to_period('Q').start_time
        g=f[f.item==r['config']['item']];train=g[g.spike_label.notna()&(g['경매일자']<boundary)&(g.future_date<boundary)]
        assert len(train)==r['train_n'] and str(train.future_date.max())==r['train_max_target']
        digest=hashlib.sha256(pd.util.hash_pandas_object(train[r['cols']+['spike_label']],index=False).values.tobytes()).hexdigest();assert digest==r['training_sha256']
        if boundary>=pd.Timestamp('2026-01-01'):
            test=g[g.spike_label.notna()&(g['경매일자']>=r['valid_min'])&(g['경매일자']<=r['valid_max'])]
            est=joblib.load(path.parent/'model.joblib');score=est.predict_proba(test[r['cols']])[:,1];saved=np.load(path.parent/'predictions.npy')
            assert np.allclose(score,saved,atol=1e-10)
            replay.append(dict(config=r['config'],max_error=float(np.max(np.abs(score-saved)))))
    assert hashes==240 and len(replay)==40
    allrows.to_csv(OUT/'all_matched_per_crop_metrics.csv',index=False)
    macro=allrows.groupby(['tag','model'],as_index=False)[M].mean();counts=allrows.groupby(['tag','model']).item.nunique();assert counts.eq(4).all()
    table1=macro[macro.tag.isin(p.TAGS[:3])].pivot(index='tag',columns='model',values='average_precision').reindex(index=p.TAGS[:3],columns=p.MODELS)
    table1.to_csv(OUT/'table_4_1_latest_macro_ap.csv')
    reference=allrows[allrows.tag=='m1_full'][['item','model','average_precision']].rename(columns={'average_precision':'base_ap'})
    effects=allrows[allrows.tag.isin(p.TAGS[3:])].merge(reference,on=['item','model'],validate='many_to_one');effects['delta_ap']=effects.average_precision-effects.base_ap
    effects.to_csv(OUT/'table_4_2_per_crop_differences.csv',index=False)
    table2=effects.groupby(['tag','model'],as_index=False).agg(AP=('average_precision','mean'),delta_AP=('delta_ap','mean'),items=('item','nunique'))
    table2.to_csv(OUT/'table_4_2_latest_macro_and_delta.csv',index=False)
    wide2=table2.pivot(index='tag',columns='model',values='AP').reindex(index=p.TAGS[3:],columns=p.MODELS)
    delta2=table2.pivot(index='tag',columns='model',values='delta_AP').reindex(index=p.TAGS[3:],columns=p.MODELS)
    wide2.to_csv(OUT/'table_4_2_latest_macro_ap.csv');delta2.to_csv(OUT/'table_4_2_latest_delta_ap.csv')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['pdf.fonttype']=42
    fig,ax=plt.subplots(figsize=(7.4,3.5))
    lim=float(np.max(np.abs(delta2.to_numpy())))
    im=ax.imshow(delta2.to_numpy(),cmap='RdBu',vmin=-lim,vmax=lim,aspect='auto')
    ax.set_xticks(range(4),['Logistic regression','Random forest','ExtraTrees','Histogram GB'])
    ax.set_yticks(range(5),['Production-area weather','Archived IFS forecasts','Monthly imports','Crop-condition reports','All external inputs'])
    ax.tick_params(axis='both',labelsize=8,length=0)
    for i in range(5):
        for j in range(4):
            value=delta2.iloc[i,j];ax.text(j,i,f'{value:+.4f}',ha='center',va='center',fontsize=8,color='white' if abs(value)>lim*.6 else 'black')
    fig.colorbar(im,ax=ax,label='Change in mean test AP vs. m1_full',fraction=.04,pad=.025)
    fig.tight_layout();fig.savefig(OUT/'figure_4_1_latest_delta_ap.pdf');fig.savefig(OUT/'figure_4_1_latest_delta_ap.png',dpi=180);plt.close(fig)
    # Historical values have separate definitions and estimator/threshold settings.
    historical=read(c.ROOT/'model_results/audit_fixed_data_oof/new_sources_metrics.csv')
    hist=historical.groupby(['feature_set','model'],as_index=False).agg(AP=('average_precision','mean'),items=('item','nunique'))
    hist.to_csv(OUT/'historical_table_4_2_provenance.csv',index=False)
    original=choose(allrows[allrows.tag.isin(p.TAGS[:3])]);original.to_csv(OUT/'completed_original_family_selected_by_oof.csv',index=False)
    current=read(c.ROOT/'model_results/event_extensions_20261125_v04/selected_across_all_rounds_by_oof.csv')
    complete=choose(pd.concat([current,pd.DataFrame(added)],ignore_index=True));complete.to_csv(OUT/'current_candidates_plus_completions_selected_by_oof.csv',index=False)
    stages=[]
    for label,path in [('旧最初の保存基準',SOURCE/'original_models_selected_by_oof.csv'),('1次保存候補',SOURCE/'per_crop_selected_by_oof.csv'),('2次保存候補',c.ROOT/'model_results/rerun_20261125_v02/selected_by_pooled_oof.csv'),('3次保存候補',c.ROOT/'model_results/rerun_20261125_v03/selected_across_all_rounds_by_oof.csv'),('STL保存候補',c.ROOT/'model_results/stl_baselines_20261125_v01/selected_across_all_rounds_by_oof.csv'),('4次保存候補',c.ROOT/'model_results/event_extensions_20261125_v04/selected_across_all_rounds_by_oof.csv')]:
        z=read(path);new=choose(pd.concat([z,allrows[allrows.tag.isin(p.TAGS[:3])] if label.startswith('旧') else pd.DataFrame(added)],ignore_index=True))
        stages.append(dict(stage=label,preserved_AP=z.average_precision.mean(),completed_AP=new.average_precision.mean(),preserved_F1=z.f1.mean(),completed_F1=new.f1.mean()))
    # Labels are Korean in delivery; keep machine-friendly source selection above.
    for row,name in zip(stages,['최초 모형군','1차 확장','2차 확장','3차 확장','STL 추가','4차 추가']):row['stage']=name
    pd.DataFrame(stages).to_csv(OUT/'stage_comparisons_preserved_and_completed.csv',index=False)
    verification=dict(completed_configurations=40,new_temporal_fits=240,reused_configurations=88,table_configurations=128,table_cells=32,crops_per_cell=4,test_rows_per_crop=148,new_checkpoint_hashes=hashes,new_training_hashes=hashes,new_saved_test_replays=40,source_unchanged=True,checks=replay)
    c.writejson(OUT/'verification.json',verification)
    # Same source/target controls; none of these differences selects on test AP.
    main_diff=table1.loc['m1_full']-table1.loc['price_only'];negative=int((main_diff<0).sum())
    sign_opposite=[m for m in p.MODELS if delta2.loc['origin_weather',m]*delta2.loc['ifs',m]<0]
    lines=['# 원고 표 4.1·4.2 통일 비교 — 2026-11-26','',
        '원자료·표적·평가 원점과 variant=0 설정을 고정하고 빠진 40개 구성을 추가 실행했다. 기존 88개 결과는 원본 예측을 검증한 뒤 재사용했다. 총 128개 품목별 구성은 4모형×8입력×4품목이며, 32개 표 셀 각각은 네 품목 동일 비중 AP 평균이다. 기존 파일·과거 원고 표는 수정하지 않았다.','',
        '## 최신 표 4.1 — 전체 셀 교체 가능','',md(table1.reset_index()),'',
        f'price_only 대비 m1_full의 AP는 네 모형 중 **{negative}개**에서 감소했다. 이 비교는 거래량·시장 구성·계절 편차 등 거래 데이터 파생 입력의 비교이며 날씨·수입 추가 효과가 아니다. price_only에도 달력 정보가 들어 있다.','',
        '과거 표의 로지스틱 회귀 0.3453을 한 셀만 바꾸는 대신 위 표 전체를 최신 공통 절차의 표로 사용할 수 있다. 과거 단일 검증 분기 표는 보존 결과로 별도 제시한다.','',
        '## 최신 표 4.2 — 외부 입력 다섯 구성','',
        '기준은 항상 같은 품목·모형의 m1_full이다. 모두 고정 variant=0 비교이며 시험 점수로 설정을 고르지 않았다.','',md(wide2.reset_index()),'',
        '### 기준 대비 AP 변화','',md(delta2.reset_index()),'',
        f'산지 과거기상과 IFS 예보의 변화 부호가 반대인 모형은 {len(sign_opposite)}개: '+(', '.join(sign_opposite) if sign_opposite else '없음')+'. 옛 표의 문장을 그대로 유지하지 말고 이 새 비교를 기준으로 서술한다.','',
        '**원고 문장 교체:** “산지 날씨와 과거 예보의 효과는 모형에 따라 부호가 반대”라고 쓰지 않는다. 최신 고정 설정의 결과는 “산지 과거기상 추가는 네 모형 모두에서 평균 시험 AP를 낮추었고, IFS 예보 추가는 네 모형 모두에서 높였다”이다. 즉 같은 정보군 안에서 모형마다 부호가 바뀐 결과가 아니라 정보군 사이의 방향이 달랐다. 이 부호만으로 통계적 유의성·실시간 인과효과를 주장하지 않는다.','',
        '입력 정의: origin_weather=67+8=75열, ifs=67+7=74열, imports=67+6=73열, reports=67+11=78열, combined=67+32=99열. 결측 지시변수 추가 전 열 수다.','',
        '## 옛 표 4.2의 구성과 출처','',
        '| 옛 구성 | 의미 | 최신 구성과의 관계 |','|---|---|---|',
        '| past_forecasts | GFS previous-day 계열의 고정 리드 1·2·3일 강수·기온 과거 예보. 유효일 00~17시의 18시간 집계를 사용 | 최신 full-KST 24시간 IFS 통일 묶음과 동일하지 않음. 당시 별도 IFS single-run 교체는 LLM 표본에 적용한 것이며 이 수치모형 묶음과 구분 |',
        '| production_condition_reports | m1_full + KREI 월보의 문서별 언급·전년 대비 파생값. 품목·가용일로 과거 연결, 100일 초과 문서 무효 | 최신 reports와 같은 자료 범주지만 가용 표시 열과 저장 단계가 같다고 간주하지 않음 |',
        '| annual_levels_lag2_assumption | m1_full + 연간 재배면적·생산량 두 열. 연도 y 자료를 y+2년 1월 1일부터 쓸 수 있다고 둔 민감도 가정 | 최신 다섯 구성에 포함하지 않는 별도 보조 실험 |','',
        '숫자의 출처는 model_results/audit_fixed_data_oof/new_sources_metrics.csv, 고정 절차는 같은 폴더의 frozen_protocol.json이다. 원본 코드의 blocks 정의는 scripts/run_current_session_models.py와 보존본 scripts/rerun_20261125/legacy/run_current_session_models.py에서 확인했다. 이 과거 표도 네 품목 평균임을 확인했다.','',
        '옛 평가는 2024Q4~2025Q4의 정답 종료일을 제거한 expanding OOF F1 경보기준과 2026H1 시험을 사용한다. 다만 당시 m1_full·추정기 구현·기상 자료 단계와 동률 처리까지 최신과 동일하다고 간주해서는 안 된다. 과거 임계값 함수는 F1 최대의 첫 후보를 택하고 최신은 동률 중 높은 기준을 택한다.','',
        '## 시장 소재지 날씨·가뭄지표','',
        '실제로 실행한 별도 실험이 있다. scripts/run_market_weather_event_models.py와 model_results/market_weather_events/는 시장 소재지의 직전 3일 강수와 토양수분 부족 표준화 지표를 사용한다. scripts/run_m1_external_followup.py와 model_results/m1_ordered/06_market_external/report.md는 학습 구간 안에서만 가뭄 표준화를 다시 적합한 시장별 후속 비교다.','',
        '이 실험의 표적은 시장별 가격이고 분석 단위도 현재의 전국 합산 품목-일과 다르다. 현재 원고의 핵심 전국가격 입력 67·75·74·73·78·99열에는 이 시장 소재지 가뭄지표가 들어 있지 않다. 따라서 현 본문에서 식을 뺀 것은 타당하다. 본문에 다시 넣는다면 전국가격 실험이 아닌 별도 보조 분석으로 구분해야 한다.','',
        '## 기준선과 이후 표·그림의 일관성','',
        f'기존 보존된 최초 모형군 선택의 평균 AP 0.3401은 당시 실행한 구성 범위의 값이다. 이번에 완성한 12개 기본 입력×모형 조합 안에서 품목별 OOF AP로 다시 선택한 평균 시험 AP는 **{original.average_precision.mean():.4f}**, F1은 {original.f1.mean():.4f}이다. 새 기준선으로 바꾸면 표 4.4의 비교 문장도 함께 바꿔야 한다.','',
        f'기존 최신 후보의 품목별 최선 OOF 구성과 추가 40개를 합쳐 재선택한 평균 시험 AP는 **{complete.average_precision.mean():.4f}**이다. 모델 선택은 계속 과거 OOF만 사용했다. 이 값이 기존 0.3230보다 낮아도 시험 점수를 보고 원래 구성을 선택하는 식으로 바꾸지 않는다.','',
        '**기존 결론의 필수 수정:** 완성된 최초 후보군을 기준으로 하면 확장 후보의 평균 시험 AP가 더 높으므로 “모든 모형 확장이 최초 모형군을 넘지 못했다”는 문장을 유지할 수 없다. 과거 0.3401은 보존 실험 범위의 참고값으로만 구분한다. 기본 후보를 보완했더니 과거 OOF로 고른 품목별 모델이 바뀌고 시험 AP가 낮아졌다는 사실은 선택 규칙의 후보 범위 민감성을 보여준다.','',
        f'비교 단위도 구분한다. 고정된 price_only 로지스틱 회귀의 네 품목 평균 AP는 {table1.loc["price_only","LogisticRegression"]:.4f}이고, 품목별 과거 OOF로 여러 기본 후보 중 고르는 절차의 AP는 {original.average_precision.mean():.4f}다. 이 둘은 다른 선택 절차의 성능이므로 혼용하지 않는다.','',
        md(pd.DataFrame(stages)), '',
        'completed_AP 열은 누락 보완 구성을 각 단계의 보존 후보에 합쳐 다시 선택한 후향적 참고값이다. 실제로 각 과거 시점에 이 추가 실험을 완료했다는 뜻이 아니다. 논문에서는 preserved와 completed 중 어느 비교 범위를 쓰는지 일관되게 선택한다.','',
        '## 평가 절차와 검증','',
        '모든 신규 실험은 2024Q4~2025Q4 5분기 expanding OOF, 학습 정답일 < 검증 시작일, 검증 정답일 ≤ 분기 말, 최종 학습 정답일 ≤ 2025-12-31, 2026H1 148원점/품목을 사용했다. 경보기준은 합친 과거 OOF F1 최대이며 동률이면 높은 기준이다. 같은 시계열 시험기간을 이미 반복 확인했으므로 독립적인 새 홀드아웃 증거가 아니다.','',
        '128개 구성의 정답·원점·AP·F1·경보 기준을 검증했다. 신규 모델 240개의 학습·체크포인트 해시와 40개 저장 시험 모델의 예측 재생을 확인했다. 소스 자료·기존 수치 파일의 SHA256 불변을 확인했다.','',
        '원고 반영 범위: 표 4.1·4.2를 최신 표로 교체하면 4.1절의 과거 단일 검증 분기 예외를 제거하고 3.5절의 공통 5분기 OOF 절차를 적용할 수 있다. 초록의 기본 로지스틱 회귀 수치는 0.3497로 교체한다. Figure 4.1은 새 차이값으로 교체해야 하므로 PDF·PNG를 함께 제공한다. 표 4.4는 completed_AP 기준으로 갱신하고 최초 후보군 미달 주장은 수정한다. 표 4.7의 현재 선택 네 모델은 이번 보완에서 변하지 않았다. Figure 4.2의 기존 IFS 12군·STL 8군 점 자체는 이 보완으로 바뀌지 않는다.','',
        '관련 CSV: table_4_1_latest_macro_ap.csv, table_4_2_latest_macro_ap.csv, table_4_2_latest_delta_ap.csv, table_4_2_per_crop_differences.csv, historical_table_4_2_provenance.csv, stage_comparisons_preserved_and_completed.csv.']
    (OUT/'RESULTS_KO.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    # Standalone tables + notes; no checkpoints or source datasets in delivery.
    delivery=c.ROOT/'deliverables/PAPER_TABLES_4_1_4_2_20261126';delivery.mkdir(parents=True,exist_ok=True)
    for name in ['RESULTS_KO.md','table_4_1_latest_macro_ap.csv','table_4_2_latest_macro_ap.csv','table_4_2_latest_delta_ap.csv','table_4_2_latest_macro_and_delta.csv','table_4_2_per_crop_differences.csv','historical_table_4_2_provenance.csv','stage_comparisons_preserved_and_completed.csv','completed_original_family_selected_by_oof.csv','current_candidates_plus_completions_selected_by_oof.csv','verification.json','protocol.json','figure_4_1_latest_delta_ap.pdf','figure_4_1_latest_delta_ap.png']:
        shutil.copyfile(OUT/name,delivery/name)
    with zipfile.ZipFile(delivery.with_suffix('.zip'),'w',zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(delivery.iterdir()):archive.write(path,path.name)
    print(json.dumps(dict(new_configurations=40,table1=table1.to_dict(),negative_models=negative,opposite_weather_models=sign_opposite,completed_original_AP=float(original.average_precision.mean()),completed_all_candidates_AP=float(complete.average_precision.mean()),delivery=str(delivery)),ensure_ascii=False))

if __name__=='__main__':main()
