import os
from pathlib import Path
import numpy as np,pandas as pd
import core as c

PROVINCES={'11':'서울','21':'부산','22':'대구','23':'인천','24':'광주','25':'대전','26':'울산','29':'세종','31':'경기','32':'강원','33':'충북','34':'충남','35':'전북','36':'전남','37':'경북','38':'경남','39':'제주'}
def features(d,key,national):
    pieces=[];cols=[]
    for entity,g in d.groupby(key):
        g=g.sort_values('경매일자').copy();p=g['가격_원kg'];v=g['거래물량_kg'];g['log_price']=np.log(p);g['log_volume']=np.log1p(v)
        names=['log_price','log_volume']
        for lag in [1,3,7,14]:
            for prefix,s in [('price',p),('volume',v)]:
                g[f'{prefix}_lag_{lag}']=s.shift(lag);g[f'{prefix}_return_{lag}']=s.pct_change(lag,fill_method=None);names += [f'{prefix}_lag_{lag}',f'{prefix}_return_{lag}']
        for w in [3,7,14]:
            for prefix,s in [('price',p),('volume',v)]:
                g[f'{prefix}_mean_{w}']=s.rolling(w,min_periods=w).mean();g[f'{prefix}_std_{w}']=s.rolling(w,min_periods=w).std();names += [f'{prefix}_mean_{w}',f'{prefix}_std_{w}']
        dates=national.sort_values('경매일자')['경매일자'];mapping=dict(zip(dates,dates.shift(-7)))
        g['future_date']=g['경매일자'].map(mapping);lookup=g.set_index('경매일자')['가격_원kg'];g['future_price']=g.future_date.map(lookup)
        g['spike_label']=np.where(g.future_price.notna(),(g.future_price/p-1>=.2).astype(float),np.nan);g['market_name']=str(entity)
        g['dow_sin']=np.sin(2*np.pi*g['경매일자'].dt.dayofweek/7);g['dow_cos']=np.cos(2*np.pi*g['경매일자'].dt.dayofweek/7)
        g['year_sin']=np.sin(2*np.pi*g['경매일자'].dt.dayofyear/365.25);g['year_cos']=np.cos(2*np.pi*g['경매일자'].dt.dayofyear/365.25)
        cols=names+['dow_sin','dow_cos','year_sin','year_cos'];pieces.append(g)
    f=pd.concat(pieces,ignore_index=True);onehot=pd.get_dummies(f[key],prefix='entity',dtype=float);f=pd.concat([f,onehot],axis=1)
    return f.replace([np.inf,-np.inf],np.nan),cols+list(onehot.columns)
def main():
    n,groups=c.data(True);raw=pd.read_csv(c.OUT/'clean_markets.csv',parse_dates=['경매일자'])
    weather=pd.read_csv(c.ROOT/'data/processed/target_items_daily_market_weather.csv',parse_dates=['경매일자'])
    wc=['강수량_직전3일합_mm','토양수분_직전3일평균'];raw=raw.merge(weather[['품목명','도매시장코드','경매일자']+wc],on=['품목명','도매시장코드','경매일자'],how='left',validate='one_to_one')
    raw['province']=raw['도매시장코드'].astype(str).str[:2].map(PROVINCES);assert raw.province.notna().all()
    region=raw.groupby(['품목명','province','경매일자'],as_index=False).agg(거래물량_kg=('거래물량_kg','sum'),거래금액_원=('거래금액_원','sum'))
    region['가격_원kg']=region['거래금액_원']/region['거래물량_kg']
    rows=[];coverage=[]
    for scope,d,key in [('market_pool',raw,'도매시장코드'),('province_pool',region,'province')]:
        for item in c.ITEMS:
            nat=n[n.item==item];f,base=features(d[d['품목명']==item],key,nat);f['item']=item
            external=list(dict.fromkeys([x for x in groups[item]['combined'] if x not in groups[item]['m1_full']]))
            f=f.merge(nat[['경매일자']+external],on='경매일자',how='left',validate='many_to_one');f=f.sort_values(['경매일자',key]).reset_index(drop=True)
            coverage.append(dict(scope=scope,item=item,origins=len(f),targets=int(f.spike_label.notna().sum()),entities=f[key].nunique(),calendar='national commodity observed dates; missing target entity price leaves missing label'))
            for tag,cols in [('base',base),('external',base+external+(wc if scope=='market_pool' else []))]:
                for name in ['LogisticRegression','CatBoost']+(['CatBoostVolumeWeighted'] if scope=='market_pool' and tag=='external' else []):
                    rows.append(c.experiment(f,cols,name,tag,scope=scope));pd.DataFrame(rows).to_csv(c.OUT/'geography_metrics.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(coverage).to_csv(c.OUT/'geography_coverage.csv',index=False,encoding='utf-8-sig')
if __name__=='__main__':main()
