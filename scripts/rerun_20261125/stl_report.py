"""Aggregate completed, immutable STL experiments, including unstable controls."""
from pathlib import Path
import json, re, hashlib
import numpy as np
import pandas as pd
import core as c
from stl_baselines import OUT,SOURCE,specs,SEEDS

M=['average_precision','precision','recall','f1','accuracy']
def read(p):return pd.read_csv(p,float_precision='round_trip')
def load(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,obj):c.writejson(p,obj)
def choose(f):return f.sort_values(['oof_ap','model'],ascending=[False,True]).groupby('item',sort=False).head(1)
def family(s):
    return ('STL_' if s.period else 'Raw_')+s.model
def table(f,cols):
    names=dict(item='품목',family='모델군',model='모델',tag='입력 구성',start='기간 시작',prevalence='급등 비율',false_alerts='오경보',period='STL 주기(일)',width='은닉 수',oof_ap='과거 OOF AP',average_precision='시험 AP',precision='Precision',recall='Recall',f1='F1',accuracy='Accuracy',price_mae='가격 MAE',price_rmse='가격 RMSE',price_mape='가격 MAPE',status='상태',n='표본',positives='급등',alerts='경보')
    a=f[cols].rename(columns=names)
    def fmt(x):
        if pd.isna(x):return '—'
        if isinstance(x,(float,np.floating)):return f'{x:.4f}' if np.isfinite(x) else '계산 불안정'
        return str(x).replace('|','\\|')
    return '| '+' | '.join(a.columns)+' |\n|'+'|'.join(['---']*len(a.columns))+'|\n'+'\n'.join('| '+' | '.join(fmt(x) for x in row)+' |' for row in a.itertuples(index=False,name=None))

def main():
    folders=sorted((OUT/'experiments').glob('*/metrics.json'));assert len(folders)==len(specs())==60
    rows=[];audits=[];unstable=[]
    for path in folders:
        row=load(path);folder=path.parent;oof=read(folder/'oof.csv');test=read(folder/'test.csv')
        assert len(test)==148 and len(oof)>0
        assert np.isfinite(oof.score).all() and np.isfinite(test.score).all()
        threshold=c.threshold(oof.spike_label,oof.score);assert np.isclose(threshold,row['threshold'])
        recomputed=c.metrics(test.spike_label,test.score,threshold)
        assert all(np.isclose(recomputed[k],row[k]) for k in M)
        valid=np.isfinite([row['price_mae'],row['price_rmse'],row['price_mape']]).all()
        valid=bool(valid and np.isfinite(oof.predicted_price).all() and np.isfinite(test.predicted_price).all())
        row['status']='ok' if valid else 'invalid_price_numerics'
        row['key']=folder.name;row['family']=family(pd.Series(row));rows.append(row)
        if not valid:
            model=__import__('joblib').load(folder/'test.joblib')
            unstable.append(dict(key=folder.name,item=row['item'],model=row['model'],period=row['period'],
                reason='Non-finite original-unit price error; no clipping or retry; retained, excluded from candidate selection',
                test_logreturn_min=float(test.score.min()),test_logreturn_max=float(test.score.max()),
                train_component_min_scales=[float(m['scaler'].scale_.min()) for m in model['payload'][0]['models']]))
        fits=load(folder/'fits.json');assert len(fits)==6
        for fit in fits:
            assert pd.Timestamp(fit['max_training_target'])<pd.Timestamp(fit['min_prediction_origin'])
            assert c.sha(folder/(fit['fold']+'.joblib'))==fit['checkpoint_sha256']
        verification=load(folder/'verification.json');assert verification['source_unchanged'] and verification['replay_max_abs_error']<1e-7
        audits.append(dict(key=folder.name,checkpoint_hashes_checked=6,**verification))
    a=pd.DataFrame(rows).sort_values(['item','family','period','width'])
    a.to_csv(OUT/'all_metrics.csv',index=False,encoding='utf-8-sig')
    write(OUT/'numerical_diagnostics.json',unstable)
    valid=a[a.status=='ok'];selected=choose(valid);selected.to_csv(OUT/'selected_stl_round_by_oof.csv',index=False)
    families=[];periods=[]
    for fam,g in valid.groupby('family'):
        chosen=choose(g);assert chosen.item.nunique()==4
        families.append(dict(family=fam,**chosen[M+['oof_ap']].mean().to_dict()))
    for (fam,period),g in valid.groupby(['family','period']):
        chosen=choose(g);assert chosen.item.nunique()==4
        periods.append(dict(family=fam,period=period,**chosen[M+['oof_ap']].mean().to_dict()))
    fam=pd.DataFrame(families).sort_values('oof_ap',ascending=False)
    per=pd.DataFrame(periods).sort_values(['family','period'])
    fam.to_csv(OUT/'family_comparison.csv',index=False);per.to_csv(OUT/'period_comparison.csv',index=False)
    prior=read(c.ROOT/'model_results/rerun_20261125_v03/selected_across_all_rounds_by_oof.csv')
    prior['round']='before_STL';new=valid.copy();new['round']='STL_round'
    new['tag']=new.apply(lambda r:f"{r.family}_period{r.period}_width{r.width}",axis=1)
    combined=choose(pd.concat([prior,new],ignore_index=True)).set_index('item').reindex(c.ITEMS).reset_index()
    combined.to_csv(OUT/'selected_across_all_rounds_by_oof.csv',index=False)
    baseline=[];data=read(SOURCE/'national_ifs.csv')
    for item in c.ITEMS:
        f=data[data.item==item].sort_values('경매일자')
        assert np.allclose(f.future_price,f['가격_원kg'].shift(-7),equal_nan=True)
        assert pd.to_datetime(f.future_date).equals(pd.to_datetime(f['경매일자']).shift(-7))
        known=f.future_price.notna()
        assert np.array_equal(f.loc[known,'spike_label'].astype(int),(f.loc[known,'future_price']/f.loc[known,'가격_원kg']-1>=.2).astype(int))
    for item in c.ITEMS:
        f=data[(data.item==item)&data.spike_label.notna()&(data['경매일자']>='2026-01-01')]
        err=f['가격_원kg']-f.future_price
        baseline.append(dict(item=item,model='Persistence_fixed20pct',**c.metrics(f.spike_label,np.zeros(len(f)),np.log(1.2)),price_mae=float(err.abs().mean()),price_rmse=float(np.sqrt(np.mean(err**2))),price_mape=float((err.abs()/f.future_price).mean())))
    base=pd.DataFrame(baseline);base.to_csv(OUT/'persistence_metrics.csv',index=False)
    counts=dict(learned_configurations=60,valid_price_configurations=len(valid),invalid_price_configurations=len(unstable),configuration_splits=360,checkpoints=360,
        component_seed_fits=sum((2 if s['model']!='Ridge' else 1)*(3 if s['period'] and s['model'] in ['ELM','Ridge'] else 1)*6 for s in specs()),
        neural_seed_fits=24*6*2,neural_epochs=100,source_unchanged=c.sha(SOURCE/'national_ifs.csv')==load(OUT/'protocol.json')['source_sha256'],
        saved_model_test_replays=60,checkpoint_hashes_checked=360,previous_configurations=661,total_configurations=721)
    assert counts['source_unchanged'];write(OUT/'verification_summary.json',dict(**counts,checks=audits))
    report=['# STL 계열 베이스라인 적용 결과 — 2026-11-25','',
        '**60개 구성을 실제 실행했다.** 가격 수치가 불안정한 연간 STL-Ridge 4개도 보존했다. 나머지 56개는 가격·급등 평가가 가능하다. 원논문 성능을 재현한 결과가 아니라 현재 데이터·7관측일 타깃에 맞춘 적용 결과다.','',
        '## 기존 모델까지 포함한 선택 결과','',
        '과거 5개 분기 OOF AP로 고른 모델을 이후 2026년 상반기 148관측씩에 평가했다. 시험 점수로 선택하지 않았다.','',
        table(combined,['item','model','tag','oof_ap']+M),'',
        f"STL 추가 전 평균 AP {prior.average_precision.mean():.4f}, F1 {prior.f1.mean():.4f}; 추가 후 선택 평균 AP {combined.average_precision.mean():.4f}, F1 {combined.f1.mean():.4f}. 이미 여러 번 확인한 시험기간이므로 새로운 독립 검증 결과로 해석하지 않는다.",'',
        '## 모델군별 비교','',
        '각 모델군 안에서 주기·은닉 수를 품목별 과거 OOF로 고르고 네 품목을 평균했다. ELM·Ridge는 가격 이력만 사용하고, LSTM 계열은 같은 외생정보 묶음을 사용한다. 서로 다른 입력 모델군의 차이를 STL만의 효과로 해석하지 않는다.','',
        table(fam,['family','oof_ap']+M),'',
        '## 주기별 대조','',
        '0은 분해하지 않은 대조군이다. ELM 은닉 수만 같은 주기 안에서 과거 OOF로 선택했다. 연간 Ridge는 수치 불안정으로 이 평균에서 제외했다.','',table(per,['family','period','oof_ap']+M),'',
        '## STL-ELM과 STL·주의집중 LSTM의 품목별 결과','']
    for name in ['STL_ELM','STL_FeatureAttentionLSTM']:
        report += [f'### {name}','',table(choose(valid[valid.family==name]),['item','period','width','oof_ap']+M+['price_mae','price_rmse','price_mape']),'']
    report += ['가격 오차의 단위는 MAE·RMSE=원/kg, MAPE=0~1 비율이다. 가격 오차가 작다고 급등 탐지가 반드시 좋아지는 것은 아니다.','',
        '## 단순 가격 유지 대조군','',
        '7관측일 뒤에도 지금 가격이 유지된다고 예측하면 +20% 경보는 한 번도 울리지 않는다. 아래 AP는 상수 점수의 급등 비율이며 Recall·F1은 0이다. 이 대조군에 과거 F1 경보기준을 별도로 맞추지 않았다.','',table(base,['item','n','positives']+M+['price_mae']),'',
        '## 수치 불안정과 해석','',
        '연간 STL-Ridge 4개는 로그 예측 점수 자체는 유한하지만 원래 가격 단위로 변환한 오차 제곱이 표현 범위를 넘었다. 저장 모델 점검에서 거의 상수인 학습 나머지 성분의 표준화 척도가 매우 작았음을 확인했다. 배추의 최소 척도는 약 3.34e-15였고 시험 로그 변화율 예측은 약 -223억~310억이었다. 분해 초기 구간을 거쳐 학습한 선형 모델의 외삽이 불안정한 사례다. 가격을 임의로 잘라 성능을 계산하거나 결과를 정상 모델로 선택하지 않았다. 모든 원본 예측·체크포인트와 진단을 보존했다. 시험 결과를 보고 주기나 정규화값을 다시 맞추지 않았다.','',
        '365일 주기는 1년이 채 쌓이기 전 분해하지 않는 사전 규칙을 사용했다. 연간 분해가 전 기간에 적용된 실험이 아니며, 짧은 데이터의 연간 계절성 검증에는 한계가 있다. 향후 검증에는 더 긴 이력이 필요하다.','',
        '## 실행·검증 기록','',
        f"- 60구성 × 6분할 = 360개 체크포인트 묶음. seed·성분별 추정기 학습은 {counts['component_seed_fits']}회이며 신경망 seed 학습은 {counts['neural_seed_fits']}회다.",
        '- 체크포인트 360개 해시 확인, 60개 시험 예측 재생 일치, 모든 분할의 학습 정답일 < 평가 시작일 확인.',
        '- STL 과거 구간 절단 및 미래 가격 교란 불변성 확인. 각 성분의 합이 해당 시점 로그 가격과 일치함을 확인.',
        '- 기존 데이터·타깃 파일 SHA256 불변. 기존 실험 파일과 결과는 변경하지 않았다.',
        '- 이 단계는 2026-11-25 추가 실험이며 M1/M2 당시 수행한 실험으로 소급하지 않는다.','',
        '참고문헌·서론 삽입문·원논문과의 차이는 [STL 적용 설명](../../docs/STL_INTRODUCTION_AND_REFERENCES_20261125.md)을 참고한다. 전체 수치는 [all_metrics.csv](all_metrics.csv), 설정은 [protocol.json](protocol.json), 진단은 [numerical_diagnostics.json](numerical_diagnostics.json), 검증은 [verification_summary.json](verification_summary.json)에 있다.']
    (OUT/'RESULTS_KO.md').write_text('\n'.join(report)+'\n',encoding='utf-8')
    print(json.dumps(dict(**counts,macro_ap_before=float(prior.average_precision.mean()),macro_ap_after=float(combined.average_precision.mean()),selected=combined[['item','model','tag','average_precision','f1']].to_dict('records')),ensure_ascii=False))

if __name__=='__main__':main()
