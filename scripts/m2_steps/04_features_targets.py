"""Create past-only M1 features, +7/+20% outcomes and purged split membership."""
import argparse
import pandas as pd
from workflow_common import ROOT,OUT,stage_dir,write_csv,write_json,write_text,require,load_legacy

def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    out=stage_dir('04_features_targets');prep=OUT/'03_cleaning'
    require(prep/'clean_market_panel.csv','03_cleaning');m=load_legacy()
    clean=pd.read_csv(prep/'clean_market_panel.csv',parse_dates=['경매일자'])
    n=pd.read_csv(prep/'01_national_daily.csv',parse_dates=['경매일자'])
    stats=clean.groupby(['품목명','경매일자'],as_index=False).agg(equal_price=('가격_원kg','mean'),price_dispersion=('가격_원kg','std'))
    shares=clean.merge(n[['품목명','경매일자','거래물량_kg']],on=['품목명','경매일자'],suffixes=('','_national'))
    shares['market_share']=shares['거래물량_kg']/shares['거래물량_kg_national']
    concentration=shares.groupby(['품목명','경매일자']).market_share.agg(max_market_share='max',volume_hhi=lambda s:(s*s).sum()).reset_index()
    n=n.merge(stats,on=['품목명','경매일자']).merge(concentration,on=['품목명','경매일자']).sort_values(['품목명','경매일자'])
    n['price_dispersion']=n.price_dispersion.fillna(0)
    cut=n[n['경매일자']<=m.old.TRAIN_END].groupby('품목명')['거래물량_kg'].quantile(.05)
    n['low_volume']=n['거래물량_kg']<n['품목명'].map(cut);n['low_markets']=n['참여시장수']<20
    manifest={};panels=[];splits=[]
    for item in m.old.ITEMS:
        g=n[n['품목명']==item].copy().sort_values('경매일자')
        f,configs=m.features(g)
        # The observation index is a join key, never a model predictor.
        f['observation_index']=range(len(f));f['item']=item
        f['sample_id']=item+'_'+f['경매일자'].dt.strftime('%Y%m%d')
        tr,va,tv,te=m.split(f)
        for flag,part in [('in_train',tr),('in_validation_quarter',va),('in_final_training',tv),('in_test',te)]:
            f[flag]=f.sample_id.isin(part.sample_id)
            splits.append(dict(item=item,split=flag,n=len(part),positive=int(part.spike_label.sum()),
                first_origin=part['경매일자'].min(),last_origin=part['경매일자'].max(),latest_target=part.future_date.max()))
        assert not set(sum(configs.values(),[]))&{'sample_id','item','observation_index','spike_label','future_price','future_return','future_date'}
        manifest[item]=configs;panels.append(f)
    write_csv(out/'feature_panel.csv',pd.concat(panels,ignore_index=True))
    write_csv(out/'national_feature_context.csv',n);write_csv(out/'split_counts.csv',pd.DataFrame(splits))
    write_json(out/'feature_manifest.json',manifest)
    write_json(out/'feature_protocol.json',dict(reused='run_m1_ordered.features/split',horizon_observations=7,spike_threshold=.2,
        lags=[1,3,7,14],rolling_windows=[3,7,14],seasonal_deviation='earlier observations of same month only',
        imputation_or_scaling_fit=False,OOF='selected in training/evaluation, label-end-purged',
        future_fields='outcomes only; explicit X allowlist excludes targets/IDs/splits',
        low_volume_note='fixed initial training p05 flag, not used as an OOF predictor/filter in baseline',
        unresolved_tail='future price/date/label remain missing, never replace with 0'))
    write_text(out/'report.md','''# 04 피처·정답 생성

- 정제된 관측으로 시차·이동평균·변동성·달력·시장 구성과 과거 계절 편차를 생성한다.
- 정답은 품목별 다음 7번째 실제 관측 가격이 현재보다 20% 이상 높은지다.
- 미래 가격·날짜·정답은 재현용으로 저장하지만 X에는 feature_manifest의 열만 사용한다.
- 정답 미확정 말미 행은 결측으로 유지한다. 학습/검증 경계를 넘는 정답도 제외한다.
- 결측 대체·표준화·모델 학습은 하지 않는다. 다음 05 단계가 모델별 형태를 만든다.
''')
    print('04 features/targets',sum(map(len,panels)),'rows',flush=True)

if __name__=='__main__':main()
