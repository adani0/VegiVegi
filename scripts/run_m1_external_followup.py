"""Follow M1 national experiments with market/calendar and external checks.

Reuses cached data. No external result is treated as production-area weather.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import run_market_weather_event_models as old
import run_m1_ordered as m1

OUT=m1.OUT/'06_market_external'

def drought_transform(train, other):
    # Fitted separately inside each temporal fit, never on validation/test.
    keys=['도매시장코드','month_number']
    ref=train.drop_duplicates(['도매시장코드','경매일자']).groupby(keys)['토양수분_직전3일평균'].agg(['mean','std'])
    def transform(x):
        z=x.join(ref,on=keys)
        x=x.copy()
        x['drought_train_z']=(z['mean'].to_numpy()-x['토양수분_직전3일평균'].to_numpy())/z['std'].replace(0,np.nan).to_numpy()
        return x
    return transform(train),transform(other)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    raw=old.load_data()
    national=pd.read_csv(m1.OUT/'01_national_daily.csv',parse_dates=['경매일자'])
    results=[];counts=[];predictions=[]
    for item in old.ITEMS:
        source=raw[raw['품목명']==item]
        frame,cols=old.build_features(source)
        cols=[c for c in cols if c!='market_code_numeric']
        cols=[c for c in cols if c.rsplit('_',1)[-1] not in {'2','21','28'}]
        # Forecast origins share the commodity's national observed-date calendar.
        dates=national[national['품목명']==item][['경매일자']].sort_values('경매일자').copy()
        dates['common_target_date']=dates['경매일자'].shift(-7)
        frame=frame.merge(dates,on='경매일자',validate='many_to_one')
        lookup=source.set_index(['도매시장코드','경매일자'])['가격_원kg']
        idx=pd.MultiIndex.from_arrays([frame['도매시장코드'],frame.common_target_date])
        common_price=lookup.reindex(idx).to_numpy()
        frame['future_date']=frame.common_target_date
        frame['spike_label']=(common_price/frame['가격_원kg']-1>=.2).astype(int)
        frame.loc[pd.isna(common_price),'spike_label']=pd.NA
        counts.append(dict(item=item,origins=len(frame),valid_common_target=int(frame.spike_label.notna().sum()),
                           missing_target_price=int(frame.spike_label.isna().sum())))
        # Market identity is categorical, not a numeric magnitude.
        dummies=pd.get_dummies(frame['도매시장코드'].astype(str),prefix='market',dtype=float)
        frame=pd.concat([frame,dummies],axis=1)
        cols+=list(dummies.columns)+m1.calendar(frame)
        frame['month_number']=frame['경매일자'].dt.month
        frame['market_share']=frame['거래물량_kg']/frame.groupby('경매일자')['거래물량_kg'].transform('sum')
        tr,va,tv,te=m1.split(frame)
        assert (frame.loc[frame.spike_label.notna(),'future_date']-frame.loc[frame.spike_label.notna(),'경매일자']).dt.days.max()<=11
        tr_w,va_w=drought_transform(tr,va)
        tv_w,te_w=drought_transform(tv,te)
        # Backward as-of import join is checked, but +15-day publication lag
        # remains an assumption, not a verified real-time availability claim.
        assert (frame['수입통계_가용일'].dropna().astype('datetime64[ns]') <= frame.loc[frame['수입통계_가용일'].notna(),'경매일자']).all()
        available=old.models()
        for name in ['LogisticRegression','ExtraTrees']:
            for config in ['baseline','weather','imports','weather_imports','volume_weighted_loss']:
                print('Market/external',item,name,config,flush=True)
                use_weather=config in ['weather','weather_imports']
                c=cols+(['강수량_직전3일합_mm','drought_train_z'] if use_weather else [])+ (old.IMPORT_FEATURES if config in ['imports','weather_imports'] else [])
                a,b,cfit,d=(tr_w,va_w,tv_w,te_w) if use_weather else (tr,va,tv,te)
                wa=a.market_share/a.market_share.mean() if config=='volume_weighted_loss' else None
                wt=cfit.market_share/cfit.market_share.mean() if config=='volume_weighted_loss' else None
                sel=m1.fit(available[name],name,a,c,wa)
                yv=b.spike_label.astype(int).to_numpy();sv=sel.predict_proba(b[c])[:,1]
                th=old.choose_threshold(yv,sv)
                model=m1.fit(available[name],name,cfit,c,wt)
                score=model.predict_proba(d[c])[:,1];y=d.spike_label.astype(int).to_numpy()
                results.append(dict(item=item,model=name,feature_set=config,threshold=th,
                    threshold_identifiable=len(np.unique(yv))==2,**m1.metrics(y,score,th)))
                p=d[['도매시장코드','경매일자','future_date','spike_label']].copy()
                p['item'],p['model'],p['feature_set'],p['score'],p['predicted']=item,name,config,score,(score>=th).astype(int)
                predictions.append(p)
        pd.DataFrame(results).to_csv(OUT/'metrics.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(counts).to_csv(OUT/'common_calendar_coverage.csv',index=False,encoding='utf-8-sig')
    pd.concat(predictions,ignore_index=True).to_csv(OUT/'predictions.csv',index=False,encoding='utf-8-sig')
    d=pd.DataFrame(results)
    base=d[d.feature_set=='baseline']
    pair=d[d.feature_set!='baseline'].merge(base,on=['item','model'],suffixes=('','_baseline'))
    for metric in ['average_precision','precision','recall','f1','accuracy','alerts']:
        pair['delta_'+metric]=pair[metric]-pair[metric+'_baseline']
    pair.to_csv(OUT/'paired_effects.csv',index=False,encoding='utf-8-sig')
    summary=d.groupby('feature_set')[['average_precision','precision','recall','f1','accuracy','alerts']].mean()
    summary.to_csv(OUT/'summary.csv',encoding='utf-8-sig')
    lines=['# M1 이후 시장별·외생자료 보강', '',
        '선행 조건: M1 전국가격 전처리·EDA·입력비교·3/7/14관측 민감도 분석 완료.',
        '시장별 타깃 날짜는 품목별 전국 관측 달력의 t+7로 통일. 해당 시장의 목표일 가격이 없으면 정답을 보간하지 않고 제외한다.',
        '시차 입력은 해당 시장의 과거 관측 기준이며 타깃 공통 거래 달력과 구분한다.',
        '시장코드는 one-hot. 가뭄 월별 표준화는 각 학습자료에서만 적합해 검증/시험에 적용한다.',
        '기본 시차/변화율은 M1의 1/3/7/14, 이동통계는 3/7/14관측으로 제한한다.',
        '강수·토양수분 입력은 t-3~t-1. 당일·미래 실현 날씨를 입력하지 않는다.',
        '날씨는 시장 도시의 사후 재분석 자료다. 산지 영향이나 실시간 예보 성능으로 해석하지 않는다.',
        '수입통계 가용일은 기존 월말+15일 가정. 실제 공표일·수정이력 검증 전에는 후향적 보조 실험이다.',
        '거래량 가중 loss는 시장별 경보의 학습 비중 실험이다. 전국가격 집계와 별개의 과제다.',
        '비교 모델은 M1 민감도와 같은 Logistic/ExtraTrees. 피처 효과는 같은 모델·같은 타깃·같은 시험행끼리 계산한다.', '',
        '| 설정 | AP | Precision | Recall | F1 | Accuracy | 평균 경보수 |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for name,row in summary.iterrows():lines.append('| '+name+' | '+' | '.join(f'{v:.4f}' for v in row)+' |')
    (OUT/'report.md').write_text('\n'.join(lines),encoding='utf-8')
    print(summary.round(4).to_string())

if __name__=='__main__':main()
