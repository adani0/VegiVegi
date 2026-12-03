"""Replay all annual thresholds, match official endpoints and report the four-crop table."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from four_crop_weather_multiyear import REGIONS, WEATHER, LAST, METHODS, DATE, KEYS, PRICE, base, fno, model_cuts


def audit(folder):
    original=pd.read_csv(fno.SOURCE,usecols=KEYS+[PRICE],parse_dates=[DATE],float_precision='round_trip')
    updates=pd.read_csv(base.OFFICIAL,usecols=KEYS+[PRICE],parse_dates=[DATE],float_precision='round_trip')
    prices=pd.concat([original,updates]).drop_duplicates(KEYS,keep='last')
    data={}
    for crop in REGIONS:
        sub=folder/crop
        reading=dict(parse_dates=[DATE,'resolved_at'],float_precision='round_trip')
        all_scores=pd.read_csv(sub/'quarterly_scores.csv',**reading)
        evaluated=pd.read_csv(sub/'evaluation_predictions.csv',**reading)
        p=prices.loc[prices.item.eq(crop)].set_index(DATE)[PRICE]
        origins=original.loc[original.item.eq(crop)&original[DATE].between('2022-01-01',LAST),DATE].sort_values()
        valid=origins[origins.add(pd.Timedelta(days=7)).isin(p.index)]
        assert np.array_equal(evaluated[DATE],valid)
        end=evaluated[DATE]+pd.Timedelta(days=7)
        assert end.eq(evaluated.resolved_at).all()
        expected=p.reindex(end).to_numpy()>=1.20*p.reindex(evaluated[DATE]).to_numpy()
        np.testing.assert_array_equal(evaluated.spike_label,expected)
        for year,g in evaluated.groupby(evaluated[DATE].dt.year):
            earlier=all_scores[all_scores[DATE].dt.year.eq(year-1)&all_scores.resolved_at.lt(pd.Timestamp(year,1,1))]
            limits=model_cuts(earlier,METHODS)
            for rule in METHODS:
                np.testing.assert_array_equal(g['alert_'+rule],g[rule].ge(limits[rule][crop]))
        data[crop]=evaluated
    common=set.intersection(*(set(g[DATE]) for g in data.values()))
    records=[]
    for crop,g in data.items():
        for scope,part in [('품목 전체',g),('공통 기준일',g[g[DATE].isin(common)])]:
            pos=part[part.spike_label.eq(1)]
            for family in ['fno','lightgbm']:
                row=dict(item=crop,scope=scope,model=family,n=len(part),positives=len(pos),episodes=pos.run_id.nunique())
                hit_ids=[]
                for arm in ['market','weather']:
                    key=family+'_'+arm
                    m=base.metric(part,key,part[key])
                    for val in ['episodes','fp','tp','total_alerts']:
                        row[arm+'_'+val]=m[val]
                    hit_ids.append(set(pos.loc[pos['alert_'+key],'run_id']))
                row.update(gained=len(hit_ids[1]-hit_ids[0]),lost=len(hit_ids[0]-hit_ids[1]))
                records.append(row)
    df=pd.DataFrame(records)
    df.to_csv(folder/'paired_results.csv',index=False,encoding='utf-8-sig')
    totals=pd.read_csv(folder/'four_crop_comparison.csv')
    lines=['# 품목별 산지 날씨 추가 전후의 배추·무·양파·대파 급등 경보','',
           '2022년 1월 1일~2026년 11월 24일의 공통 평가 기간이다. 표의 화살표는 시장 입력만 사용했을 때에서 같은 모델에 전날까지의 산지 관측 18개를 추가했을 때로의 변화다. 탐지는 연속한 급등 관측을 묶은 고유 구간 수, 오경보는 급등하지 않은 기준일에 경보가 발생한 횟수다.','',
           '| 품목 | 평가일 | 실제 급등 구간 | FNO 탐지 | FNO 오경보 | LightGBM 탐지 | LightGBM 오경보 |',
           '|---|---:|---:|---:|---:|---:|---:|']
    for crop in REGIONS:
        a=df[df.item.eq(crop)&df.scope.eq('품목 전체')].set_index('model')
        row=[crop,str(a.n.iloc[0]),str(a.episodes.iloc[0])]
        for family in ['fno','lightgbm']:
            r=a.loc[family]
            for arm in ['market','weather']:
                old=totals[totals.item.eq(crop)&totals.rule.eq(family+'_'+arm)].iloc[0]
                for val in ['episodes','tp','fp','total_alerts']:
                    assert r[arm+'_'+val]==old[val]
            row.extend([f"{r['market_'+v]} → {r['weather_'+v]}" for v in ['episodes','fp']])
        lines.append('| '+' | '.join(row)+' |')
    lines+=['','## 산지와 평가 기준','',
       '- 배추는 홍천·해남, 무는 홍천·제주를 사용했다. 양파는 무안·창녕을 목포·합천 관측소로, 대파는 평창·진도·신안을 대관령·진도군·목포 관측소로 대표했다. 산지별 지표를 동일 비중으로 평균했다. 전날까지 마감된 관측을 사용하며 당시 개별 공표 시각은 확인되지 않았다.',
       '- 네 품목은 같은 모델 설정으로 각각 학습했다. 2018년부터 분기 시작 전까지 정답이 확정된 자료를 사용했다. 품목별·모델별 경보 기준은 직전 달력연도의 순차 예측 중 1월 1일 전에 결과가 확정된 비급등일만으로 정했다. 과거 비급등일에 허용한 오경보 비율은 최대 10%다.',
       '- 기준일과 정확히 7달력일 뒤에 실제 거래가격이 모두 있고 가격 상승률이 20% 이상이면 급등이다. 2026년은 부분 연도다. 기간 전체의 고유 급등 구간을 직접 집계하므로 연도 경계를 넘는 구간은 한 번만 센다.',
       f'- 네 품목의 공통 기준일은 {len(common):,}일이다. 각 품목의 적격 날짜 전체에서 날씨 추가 전후를 짝지었고, 공통 날짜만 남긴 민감도 결과도 CSV에 수록했다.',
       '- 배추는 주 분석이며 나머지 세 품목에서는 같은 절차를 반복했다. 각 품목으로 따로 학습했으므로 배추 학습 가중치를 다른 품목으로 전이한 실험과 구분된다. 기존 자료를 사용한 후향적 비교다.',
       '', '[전체·공통 날짜의 경보 건수와 새로 잡은 구간](paired_results.csv) · [원본 열을 보존한 거래·기상 자료](../../data/at_daily_external_2018_2026_v03_four_crop_kma/national_market_with_crop_kma.csv) · [기상청 관측소 정보](https://www.weather.go.kr/w/weather/land/aws-obs.do?sidoCode=asos&stnId=0)']
    (folder/'RESULTS_KO.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print('\n'.join(lines[:9]),flush=True)
    print('Common dates:',len(common),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    audit(p.parse_args().folder)
