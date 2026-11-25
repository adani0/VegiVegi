"""Independent checks and honest comparison of the v04 addendum."""
from pathlib import Path
import json,hashlib,datetime
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import average_precision_score,f1_score
import core as c
import event_extensions_v04 as d
from stl_report import table,choose

OUT=d.OUT;M=['average_precision','precision','recall','f1','accuracy']
PRIOR=c.ROOT/'model_results/stl_baselines_20261125_v01'
def read(p):return pd.read_csv(p,float_precision='round_trip')
def family(name):
    if name.startswith('Shared_'):return 'Shared_'+family(name.removeprefix('Shared_'))
    if name.startswith('XGBRankMAPHessian'):return 'MAPRankingFixed'
    if name.startswith('XGBRankMAP'):return 'MAPRankingOriginal'
    if name.startswith('XGBRankPairwise'):return 'PairwiseRanking'
    if name.startswith('CatBoostInterval'):return 'IntervalClassifier'
    if name.startswith('ChronosBolt'):return 'ChronosBolt'
    return name

def predictions(row,role):
    if row['round']=='v04':path=OUT/'experiments_v2'/row.artifact/(role+'.csv')
    elif row['round']=='v04_shared':
        f=read(OUT/'experiments_v2'/row.artifact/((f'test_{row["item"]}.csv') if role=='test' else 'oof.csv'))
        f=f[f.commodity==row['item']].copy()
        f['경매일자']=pd.to_datetime(f['경매일자']);f['future_date']=pd.to_datetime(f.future_date);return f
    elif row['round']=='chronos':
        f=read(OUT/'chronos'/row.artifact/'forecasts.csv')
        f=f[f.fold.eq('test') if role=='test' else f.fold.ne('test')].copy()
        f['score']=f[row.policy];f['threshold']=row.threshold;f['predicted']=(f.score>=row.threshold).astype(int)
        f['경매일자']=pd.to_datetime(f['경매일자']);f['future_date']=pd.to_datetime(f.future_date);return f
    elif row['round']=='STL_round':path=PRIOR/'experiments'/row['key']/(role+'.csv')
    else:
        import directions_v03_report as old
        prior=read(c.ROOT/'model_results/rerun_20261125_v03/selected_across_all_rounds_by_oof.csv')
        match=prior[(prior.item==row['item'])&(prior.model==row.model)&(prior.tag==row.tag)]
        assert len(match)==1
        return old.pred(match.iloc[0],role)
    f=read(path);f['경매일자']=pd.to_datetime(f['경매일자']);f['future_date']=pd.to_datetime(f.future_date);return f

def replay(obj,z):
    x=obj['imputer'].transform(z[obj['cols']]);est=obj['estimator'];name=obj['model']
    if obj['scaler'] is not None:x=obj['scaler'].transform(x)
    if name=='SVM_RBF':return est.decision_function(x)
    if name.startswith('XGBRank'):
        raw=est.predict(x);return (np.searchsorted(obj['cdf'],raw,side='right')+1)/(len(obj['cdf'])+1)
    if name=='CatBoostReturn':return est.predict(x)
    if name.startswith('CatBoostInterval'):
        event_start=2 if name.endswith('3') else 5
        return est.predict_proba(x)[:,np.asarray(est.classes_)>=event_start].sum(axis=1)
    return est.predict_proba(x)[:,1]

def verify(a):
    protocol=d.load(OUT/'frozen_protocol.json')
    assert protocol['script_sha256']==c.sha(d.__file__)
    assert protocol['source_sha256']==c.sha(d.SOURCE/'national_ifs.csv')
    assert protocol['market_source_sha256']==c.sha(d.SOURCE/'clean_markets.csv')
    assert protocol['features_sha256']==c.sha(OUT/'features.csv')
    for label,filename in [('map','event_extensions_v04_map.py'),('pooled','event_extensions_v04_pooled.py')]:
        assert d.load(OUT/f'{label}_addendum_protocol.json')['runner_sha256']==c.sha(Path(__file__).with_name(filename))
    for manifest in d.load(OUT/'chronos_weights_manifest.json'):
        for filename,sha in manifest['files'].items():assert c.sha(Path(manifest['path'])/filename)==sha
    assert len(list((OUT/'chronos').glob('*/verification.json')))==16
    f=pd.read_csv(OUT/'features.csv',parse_dates=['경매일자','future_date']);targets={};counts=[]
    pooled=f.copy();pooled['commodity']=pooled.item
    for item in c.ITEMS:pooled['crop_'+item]=(pooled.commodity==item).astype(int)
    pooled['item']='ALL';pooled=pooled.sort_values(['경매일자','commodity']).reset_index(drop=True)
    assert d.load(OUT/'pooled_manifest.json')['features_sha256']==c.sha(OUT/'pooled_features.csv')
    for item in c.ITEMS:
        g=f[f.item==item].sort_values('경매일자')
        expected=g['가격_원kg'].shift(-7)
        assert np.allclose(g.future_price,expected,equal_nan=True)
        assert g.future_date.equals(g['경매일자'].shift(-7))
        known=g.future_price.notna()
        assert np.array_equal(g.loc[known,'spike_label'].astype(int),(expected[known]/g.loc[known,'가격_원kg']-1>=.2).astype(int))
        targets[item]=g[['경매일자','future_date','spike_label']].copy()
        for start,end in c.FOLDS+[('2026-01-01','2026-06-30')]:
            x=g[g.spike_label.notna()&(g['경매일자']>=start)&(g.future_date<=end)]
            counts.append(dict(item=item,start=start,end=end,n=len(x),positives=int(x.spike_label.sum()),prevalence=float(x.spike_label.mean())))
    for _,row in a.iterrows():
        for role in ['oof','test']:
            p=predictions(row,role);z=p.merge(targets[row['item']],on='경매일자',suffixes=('','_expected'),validate='one_to_one')
            assert len(z)==len(p) and (z.future_date==z.future_date_expected).all() and (z.spike_label==z.spike_label_expected).all()
            assert np.isfinite(p.score).all()
            if role=='oof':oof=p
            else:test=p
        assert len(test)==148 and len(oof)==(353 if row['item']=='양파' else 354)
        assert np.isclose(row.threshold,c.threshold(oof.spike_label,oof.score))
        m=c.metrics(test.spike_label,test.score,row.threshold)
        assert all(np.isclose(m[k],row[k]) for k in M)
    hashes=0;replays=[];training=[]
    for path in sorted((OUT/'fits').glob('*/record.json')):
        r=d.load(path);obj=joblib.load(path.parent/'model.joblib');cols=obj['cols']
        assert not set(cols)&{'future_price','future_date','future_return','spike_label','observation_index'}
        assert c.sha(path.parent/'model.joblib')==r['model_sha256'];hashes+=1
        boundary=pd.Timestamp(r['valid_origin_min']).to_period('Q').start_time
        g=pooled if r['config']['item']=='ALL' else f[f.item==r['config']['item']]
        train=g[g.spike_label.notna()&(g['경매일자']<boundary)&(g.future_date<boundary)]
        assert len(train)==r['train_n'] and train.future_date.max()==pd.Timestamp(r['train_target_max'])
        digest=hashlib.sha256(pd.util.hash_pandas_object(train[cols+['spike_label','future_price']],index=False).values.tobytes()).hexdigest()
        assert digest==r['training_sha256']
        if r['config']['model'].startswith('XGBRank'):
            trees=obj['estimator'].get_booster().trees_to_dataframe()
            training.append(dict(**r['config'],train_n=r['train_n'],splits=int((trees.Feature!='Leaf').sum())))
        if boundary>=pd.Timestamp('2026-01-01'):
            z=pd.read_csv(path.parent/'replay_inputs.csv');prediction=replay(obj,z);saved=np.load(path.parent/'predictions.npy')
            assert np.allclose(prediction,saved,atol=1e-7)
            replays.append(dict(config=r['config'],max_error=float(np.max(np.abs(prediction-saved)))))
    assert hashes==1080 and len(replays)==180
    pd.DataFrame(counts).to_csv(OUT/'event_counts_by_quarter.csv',index=False)
    pd.DataFrame(training).to_csv(OUT/'ranking_training_splits.csv',index=False)
    c.writejson(OUT/'verification_summary.json',dict(trained_configurations=180,individual_configurations=168,shared_configurations=12,trained_splits=1080,checkpoint_hashes=hashes,training_hashes=hashes,saved_test_replays=len(replays),chronos_settings=16,chronos_score_policies=32,per_crop_score_evaluations=248,
        target_checks='7-observation shifted prices/dates and +20% labels independently verified',features_prefix_invariant=True,source_unchanged=True,replay_details=replays))
    return pd.DataFrame(counts)

def bootstrap(prior,selected):
    pairs=[]
    for item in c.ITEMS:
        old=predictions(prior[prior.item==item].iloc[0],'test');new=predictions(selected[selected.item==item].iloc[0],'test')
        z=old[['경매일자','spike_label','score']].merge(new[['경매일자','spike_label','score']],on='경매일자',suffixes=('_old','_new'),validate='one_to_one')
        assert len(z)==148 and (z.spike_label_old==z.spike_label_new).all();pairs.append(z)
    dates=pd.DatetimeIndex(sorted(set().union(*(set(z['경매일자']) for z in pairs))))
    maps=[dates.get_indexer(z['경매일자']) for z in pairs];rng=np.random.default_rng(c.SEED);delta=[];skipped=0
    length=len(dates);block=14
    for _ in range(1000):
        indices=np.concatenate([np.arange(start,start+block) for start in rng.integers(0,length-block+1,size=int(np.ceil(length/block)))])[:length]
        weight=np.bincount(indices,minlength=length);changes=[]
        for z,mapping in zip(pairs,maps):
            w=weight[mapping];y=z.spike_label_old
            if np.sum(w*y)==0:break
            changes.append(average_precision_score(y,z.score_new,sample_weight=w)-average_precision_score(y,z.score_old,sample_weight=w))
        if len(changes)==4:delta.append(np.mean(changes))
        else:skipped+=1
    result=dict(method='paired moving blocks of 14 common observed dates; same weights across crops; thresholds and models fixed; evaluation uncertainty only, no training resampling',draws=1000,valid_draws=len(delta),skipped_no_positive=skipped,
        mean_AP_change=float(selected.average_precision.mean()-prior.average_precision.mean()),percentile95=np.quantile(delta,[.025,.975]).tolist(),
        limitation='Repeatedly inspected retrospective test; interval does not account for adaptive study design or model selection over many configurations')
    c.writejson(OUT/'paired_block_bootstrap.json',result);return result

def main():
    rows=[]
    for path in (OUT/'experiments_v2').glob('*/metrics.json'):
        r=d.load(path)
        if r['item']=='ALL':continue
        r.update(artifact=path.parent.name,round='v04',family=family(r['model']));rows.append(r)
    assert len(rows)==168
    shared=read(OUT/'pooled_per_crop_metrics.csv');shared['family']=shared.model.map(family)
    a=pd.concat([pd.DataFrame(rows),read(OUT/'chronos_metrics.csv').assign(round='chronos',family='ChronosBolt'),shared],ignore_index=True)
    assert len(a)==248
    counts=verify(a);a.to_csv(OUT/'all_metrics.csv',index=False)
    prior=read(PRIOR/'selected_across_all_rounds_by_oof.csv')
    selected=choose(pd.concat([prior,a],ignore_index=True)).set_index('item').reindex(c.ITEMS).reset_index()
    selected.to_csv(OUT/'selected_across_all_rounds_by_oof.csv',index=False)
    new_only=choose(a).set_index('item').reindex(c.ITEMS).reset_index()
    new_only.to_csv(OUT/'selected_new_round_by_oof.csv',index=False)
    families=[];inputs=[];selected_rows=[]
    for name,g in a.groupby('family'):
        z=choose(g);assert z.item.nunique()==4
        families.append(dict(family=name,**z[M+['oof_ap']].mean().to_dict()));selected_rows.append(z)
        if name!='ChronosBolt':
            for tag,h in g.groupby('tag'):
                z=choose(h);inputs.append(dict(family=name,tag=tag,**z[M+['oof_ap']].mean().to_dict()))
    fam=pd.DataFrame(families).sort_values('oof_ap',ascending=False);ablation=pd.DataFrame(inputs).sort_values(['family','tag'])
    fam.to_csv(OUT/'family_comparison.csv',index=False);ablation.to_csv(OUT/'market_feature_comparison.csv',index=False)
    pd.concat(selected_rows).to_csv(OUT/'family_selected_by_oof.csv',index=False)
    boot=bootstrap(prior,new_only)
    quarter=[]
    for _,row in selected.iterrows():
        oof=predictions(row,'oof')
        for period,g in oof.groupby(oof['경매일자'].dt.to_period('Q')):
            quarter.append(dict(item=row['item'],quarter=str(period),model=row.model,**c.metrics(g.spike_label,g.score,row.threshold)))
    pd.DataFrame(quarter).to_csv(OUT/'selected_oof_quarter_metrics.csv',index=False)
    lo,hi=boot['percentile95'];oldAP=prior.average_precision.mean();newAP=selected.average_precision.mean()
    result_word='높아졌다' if newAP>oldAP else '낮아졌다' if newAP<oldAP else '같다'
    groups=d.load(OUT/'feature_groups.json')[c.ITEMS[0]]
    text=['# 추가 방법 비교 — 시장 신호·순위학습·변화율 구간·사전학습 시계열','',
        '2026-11-25에 실제 실행한 후속 실험이다. **개별 168개+품목 공유 12개=180개 학습 구성 × 6분할 = 1,080개 학습 모델**과 **Chronos-Bolt 16개 예측 구성 × 2점수 정책 = 32개 평가**를 보존했다. 이번 품목별 평가 행은 공유 모델의 48행을 포함해 248개다. 이전 721개와 합하면 모델·결합·예측 구성은 917개다. 공유 모델의 품목별 평가나 두 점수 정책을 별도의 신경망 학습으로 세지 않는다.','',
        '## 결과부터 보기','',
        f'과거 OOF AP로 선택한 전체 시스템의 시험 평균 AP는 **{oldAP:.4f} → {newAP:.4f}**로 {result_word}. F1은 {prior.f1.mean():.4f} → {selected.f1.mean():.4f}다. 시험 AP가 높았다는 이유로 모델을 사후 교체하지 않았다.','',
        table(selected,['item','model','tag','oof_ap']+M+['alerts','false_alerts']),'',
        '### 새 방법만으로 구성했을 때','',
        '아래는 이번 추가 방법 안에서만 과거 OOF AP로 선택한 비교다. 기존 모델을 포함한 위 표와 구분한다.','',
        table(new_only,['item','model','tag','oof_ap']+M),'',
        f'새 방법만 선택한 평균 AP는 {new_only.average_precision.mean():.4f}다. 이 시스템과 이전 시스템을 날짜 블록으로 재표집한 AP 변화 95% 범위는 [{lo:.4f}, {hi:.4f}]다. '+('0을 포함하므로 안정적인 개선을 확인했다고 말할 수 없다.' if lo<=0<=hi else '이 범위만으로 새 기간의 개선을 보장하지 않는다.')+' 이미 여러 차례 본 2026년 상반기의 후향적 비교이며, 많은 구성 중 선택한 영향까지 보정한 구간은 아니다.','',
        '## 무엇을 바꾸었는가','',
        '| 방향 | 가설과 구현 | 대조 |','|---|---|---|',
        '| 시장 간 전달 신호 | 시장별 1·3·7관측 가격 변화, 상승 시장 비율, 거래량 감소 비율, 시장별 상대 가격과 다른 채소의 이미 관측한 변화를 추가 | 기존 상대 특성+IFS / 시장 요약 추가 / 개별 시장 추가 |',
        '| 급등 순위 학습 | 급등한 날이 비급등한 날보다 높은 점수를 갖도록 XGBoost pairwise·MAP 손실로 학습. 한 품목 전체 또는 분기 안에서 비교 | 일반 XGBoost 분류 |',
        '| 변화 크기 정보 | 상승·하락을 포함하는 3구간/7구간 변화율 분류 후 +20% 이상 구간의 확률 합산. 비급등 안의 차이도 학습 | 이진 CatBoost, 연속 변화율 회귀 |',
        '| 사전학습 시계열 | Chronos-Bolt tiny·mini에 과거 가격 64/256관측을 넣어 7관측 뒤 분위수 예측 | 분위수 꼬리 점수 / 중앙 가격 변화율 점수 |',
        '| 품목 간 공유 | 상대 변화율·거래 신호에 품목 표시를 넣고 네 품목을 함께 학습. 경보기준은 품목별로 별도 결정 | 같은 방법의 품목별 독립 학습 |','',
        '시장 신호와 변화율 구간의 효과는 이번 데이터에 대해 세운 가설이다. 특정 농산물 논문이 이 구성을 검증했다고 주장하지 않는다. 순위학습은 검색 순위 방법을 날짜별 급등 우선순위에 적용한 변형이다.','',
        '## 모델군별 결과','',
        '각 군 안에서 입력·설정을 품목별 과거 OOF AP로 고른 뒤 네 품목을 같은 비중으로 평균했다.','',table(fam,['family','oof_ap']+M),'',
        '## 시장 입력을 늘린 효과','',
        f"기존 상대 특성+IFS {len(groups['compact_ifs'])}개 → 시장 요약·다른 품목 신호 {len(groups['market_summary'])}개 → 개별 32시장까지 {len(groups['market_panel'])}개다. 같은 모델군·입력 안에서 과거 OOF로 설정을 고른 결과이며 입력 수를 늘린다고 일반화가 좋아진다고 가정하지 않는다.",'',
        table(ablation,['family','tag','oof_ap','average_precision','recall','f1']),'',
        '## 표본과 일반화 문제','',
        '현재 네 품목의 이력은 각 777~778관측으로 길지 않다. 시험 148관측 중 실제 급등은 배추 7, 무 10, 양파 10, 대파 29건이다. 겹치는 7관측일 목표 때문에 인접 행의 정답도 서로 관련된다. 급등이 없는 분기의 AP는 정의하지 않고 결측으로 남긴다. 적은 사건 수와 분기별 급등 빈도 차이 때문에 높은 과거 선택 점수가 다음 기간까지 이어지지 않을 수 있다. 이 정보만으로 예측이 어려운 원인을 하나로 단정하지 않는다.','',
        table(counts,['item','start','n','positives','prevalence']),'',
        '선택 모델의 분기별 과거 점수는 [selected_oof_quarter_metrics.csv](selected_oof_quarter_metrics.csv), 전체 248개 품목별 평가는 [all_metrics.csv](all_metrics.csv)에 있다.','',
        '## 학습 정체 진단도 보존','',
        '최초 MAP 24개 구성의 144개 학습 모델은 모두 나무 분기가 0이었다. 분류기에서 가져온 최소 Hessian 10이 AP 가중 손실에 지나치게 큰 조건이었다. 이를 정상 학습의 성공으로 해석하지 않았다. 원본을 남기고 최소 Hessian .01·정규화 1을 고정한 24개 구성의 별도 추가 실험을 실행했다. 변경 전후는 서로 다른 이름으로 보고한다. 시험 점수에 맞춰 원본을 덮어쓰지 않았다.','',
        '## 검증과 적용 범위','',
        '- 목표 가격·날짜를 독립적으로 7관측 이동하여 정답 재계산. 모든 품목의 시험 148개와 OOF 표본 동일성 확인.',
        '- 시장·다른 품목 입력을 과거까지만 잘라 다시 계산해 동일성 확인. 거래가 없는 시장 가격을 미래 값으로 채우지 않음.',
        '- 각 학습의 정답 확정일이 평가 시작보다 빠른지 확인. 결측값 대체·표준화는 학습 자료로만 계산.',
        '- 체크포인트·학습 입력 해시 각 1,080개 확인. 저장한 시험 모델 180개 모두 재생하여 예측 일치 확인.',
        '- Chronos 가중치 revision·SHA256 고정. 각 구성의 한 예측을 잘라낸 과거 이력에서 다시 실행하여 일치 확인. 다음 7관측의 **마지막 시점** 분위수 사용. 7관측 중 최고가를 사용하지 않음.',
        '- Chronos 분위수 9개 사이를 보간한 꼬리 점수는 완전하게 보정된 급등 확률이 아니다. 범위 밖 꼬리는 .1/.9로 제한하므로 동점이 생길 수 있음.',
        '- Chronos 외부 사전학습 자료와 이번 공개 가격 자료의 중복 여부는 독립 확인하지 못함. 외부 기반 모델 비교이며 당시 실시간 운영 가능성의 증거로 해석하지 않음.',
        '- 정답 변경·가상 학습 사례·시험기간 기준 조정 없음. 블록 재표집은 평가의 불확실성만 추정하며 학습 표본 증강에 사용하지 않음.','',
        '## 다음 연구 판단','',
        '이번 결과만으로 대규모 모델을 더 늘리는 것이 해법이라고 결론내릴 수 없다. 추가 모델의 신호가 약하면 장기 가격 이력, 산지별 실제 출하·재고, 품종·등급이 고정된 가격처럼 목표와 더 가까운 자료를 확보하는 실험을 우선할 근거가 된다. 기존 급등 정답을 바꿔 점수를 높이는 대신, 현재 정의의 예측과 향후 사건 시작 탐지를 별도 질문으로 평가해야 한다. 새 기간 자료를 확보하면 모델·입력·경보기준을 먼저 고정하고 검증한다.','',
        '## 근거 자료','',
        '- 순위 학습: Burges et al. (2005), [Learning to Rank using Gradient Descent](https://www.microsoft.com/en-us/research/publication/learning-to-rank-using-gradient-descent/). 이번에는 원문의 신경망 전체 대신 트리 기반 구현을 사용했다.',
        '- 구현 손실: [XGBoost 공식 Learning to Rank](https://xgboost.readthedocs.io/en/stable/tutorials/learning_to_rank.html). MAP는 이진 관련도에 사용하는 순위 손실이며 점수는 확률이 아니다.',
        '- 기반 모델: Ansari et al. (2024), [Chronos: Learning the Language of Time Series](https://arxiv.org/abs/2403.07815); [Amazon 공식 Chronos 코드](https://github.com/amazon-science/chronos-forecasting). 실제 사용 가중치는 [tiny](https://huggingface.co/amazon/chronos-bolt-tiny)·[mini](https://huggingface.co/amazon/chronos-bolt-mini)의 고정 revision이다.',
        '- 공유 학습의 일반적 근거: Montero-Manso & Hyndman (2021), [Principles and algorithms for forecasting groups of time series: locality and globality](https://era.robjhyndman.com/publications/global-forecasting/). 원논문의 예측 과제를 그대로 재현한 것은 아니다. 공유 학습 12개 구성은 최초 v04 결과 확인 후 별도 설정을 고정한 후향적 추가 실험이다.',
        '',
        '설정: [frozen_protocol.json](frozen_protocol.json), MAP 추가 설정: [map_addendum_protocol.json](map_addendum_protocol.json), 가중치 출처: [chronos_weights_manifest.json](chronos_weights_manifest.json), 검증: [verification_summary.json](verification_summary.json), 불확실성: [paired_block_bootstrap.json](paired_block_bootstrap.json).']
    (OUT/'RESULTS_KO.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    print(json.dumps(dict(trained=180,chronos_settings=16,score_evaluations=248,prior_macro_ap=oldAP,new_macro_ap=newAP,new_macro_f1=float(selected.f1.mean()),bootstrap=boot,selected=selected[['item','model','tag','average_precision','f1']].to_dict('records')),ensure_ascii=False))

if __name__=='__main__':main()
