"""Post-hoc timing of recorded cabbage arrivals at 32 markets, not dispatches from farms."""
from pathlib import Path
import numpy as np
import pandas as pd
from fetch_cabbage_origins_2026 import R,OUT,EVENTS,dates

DEST=R/'model_results/cabbage_origin_shipments_2026_v01'
DEST.mkdir(exist_ok=True)
tr=pd.read_csv(OUT/'daily_origin_market.csv',dtype={'date':str})
tr['date']=pd.to_datetime(tr.date)
tr['origin']=tr.origin.fillna('미기재')
nat=pd.read_csv(R/'model_results/window_cabbage65_cumulative_v01/run_20261202_085720_991846/official_outcome_prices.csv',parse_dates=['경매일자']).query("item=='배추'").set_index('경매일자')
st=pd.concat([pd.read_csv(R/'data/at_daily_external_2018_2026_v03_four_crop_kma/station_daily.csv'),pd.read_csv(OUT/'seosan_station.csv')]); st['observation_date']=pd.to_datetime(st.observation_date)
ep=pd.read_csv(R/'model_results/cabbage_weather_episodes_v01/discordant_33.csv',parse_dates=['start','first_weather','first_market']).query('year==2026').set_index('start')
m=tr.pivot_table(index='date',columns='origin',values='kg',aggfunc='sum',fill_value=0).reindex(dates,fill_value=0)
sites={'홍천':'강원특별자치도 홍천군','해남':'전남광주통합특별시 해남군','평창':'강원특별자치도 평창군','서산':'충청남도 서산시'}
df=pd.DataFrame(index=m.index)
for k,v in sites.items(): df[k]=m[v]
df['양군']=df['홍천']+df['해남']
df['전국명세']=m.sum(axis=1)
df['전국공표']=nat['거래물량_kg'].reindex(df.index)
df['전국가격']=nat['가격_원kg'].reindex(df.index)
missing=df[(df.전국공표.fillna(0)>0)&df.전국명세.eq(0)]
print('missing detail where national positive',missing[['전국공표']].to_string())
# Unresolved discrepancies stay missing. Do not round zero county volume to missing on verified dates.
df.loc[missing.index,list(sites)+['양군','전국명세']]=np.nan
df['전국물량차kg']=df.전국명세-df.전국공표.fillna(0)
df['전국가격_전주비']=100*(df.전국가격/df.전국가격.reindex(df.index-pd.Timedelta(days=7)).to_numpy()-1)
df['전국가격_3거래전비']=100*nat['가격_원kg'].pct_change(3,fill_method=None).reindex(df.index)
for name in [*sites,'양군','전국명세']:
    s=df[name].asfreq('D')
    trailing=s.rolling(7,min_periods=7).sum()
    old=trailing.shift(7)
    df[name+'_주간kg']=trailing
    df[name+'_전주비']=100*(trailing/old.where(old.gt(0))-1)
for site in sites:
    g=st[st.station.eq({'평창':'대관령'}.get(site,site))].set_index('observation_date')
    for col in ['temp_max_c','temp_min_c','rain_mm','humidity_pct','sunshine_h','cloud_tenths']:
        df[site+'_'+col]=g[col].reindex(df.index)
df.index.name='날짜'
df.to_csv(DEST/'날짜별_거래기상가격.csv',encoding='utf-8-sig')
rows=[]; detail=[]; timing=[]
def earliest(mask): return mask.index[mask.fillna(False)][0] if mask.fillna(False).any() else pd.NaT
for t in EVENTS:
    row=dict(시작일=t,첫경보일=ep.loc[t,['first_market','first_weather']].dropna().iloc[0],구분=ep.loc[t,'group'])
    for loc in [*sites,'양군','전국명세']:
        for off,key in [(-7,'전주'),(0,'기준주'),(7,'다음주')]:
            row[loc+'_'+key+'t']=df.loc[t+pd.Timedelta(days=off),loc+'_주간kg']/1000
        row[loc+'_전주비']=df.loc[t,loc+'_전주비']
    row['양군비중']=100*row['양군_기준주t']/row['전국명세_기준주t']
    window=m.loc[t-pd.Timedelta(days=6):t]
    top=window.sum().idxmax()
    row['최대출하지']=top
    row['최대산지비중']=100*window[top].sum()/window.sum().sum()
    row['가격_3거래전비']=df.loc[t,'전국가격_3거래전비']
    row['가격_7일뒤']=100*(df.loc[t+pd.Timedelta(days=7),'전국가격']/df.loc[t,'전국가격']-1)
    assert row['가격_7일뒤']>=20-1e-8
    for offset in range(-7,8):
        date=t+pd.Timedelta(days=offset)
        detail.append(dict(구간=t,상대일=offset,날짜=date,**df.loc[date].to_dict()))
    win=df.loc[t-pd.Timedelta(days=7):t+pd.Timedelta(days=7)]
    for site in sites:
        cols=[site+'_temp_max_c',site+'_temp_min_c',site+'_rain_mm']
        wx=win[cols]
        weather=(wx.iloc[:,0]>=30)|(wx.iloc[:,1]<0)|(wx.iloc[:,2]>=30)
        w=earliest(weather)
        signal=win[site+'_전주비']
        for severity in [10,20,30]:
            fall=earliest(signal<=-severity)
            rise=earliest(win.전국가격_전주비>=10)
            timing.append(dict(구간=t,산지=site,감소율기준=severity,확인창시작=win.index.min(),날씨표식=w,물량감소=fall,가격상승=rise,
                               관측순서성립=bool(pd.notna(w) and pd.notna(fall) and pd.notna(rise) and w<fall<rise),
                               물량유효일수=signal.notna().sum(),가격유효일수=win.전국가격_전주비.notna().sum()))
    rows.append(row)
summary=pd.DataFrame(rows)
summary.to_csv(DEST/'8구간_산지별_주간비교.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(detail).to_csv(DEST/'8구간_일별경로.csv',index=False,encoding='utf-8-sig')
order=pd.DataFrame(timing)
order.to_csv(DEST/'8구간_시점대조.csv',index=False,encoding='utf-8-sig')
print(summary[['시작일','홍천_전주t','홍천_기준주t','해남_전주t','해남_기준주t','양군_전주비','전국명세_전주비','양군비중','최대출하지','가격_7일뒤']].round(1).to_string(index=False))
print(order.query('감소율기준==20')[['구간','산지','날씨표식','물량감소','가격상승','관측순서성립','물량유효일수']].to_string(index=False))
print('sensitivity',order.groupby('감소율기준').관측순서성립.sum().to_dict())


