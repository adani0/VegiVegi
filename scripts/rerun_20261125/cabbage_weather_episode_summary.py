"""Compare one common anchor per episode and first successful alerts as a sensitivity check."""
import numpy as np
import pandas as pd
from cabbage_weather_episode_audit import DATE, PRICE, MARKET, WEATHER, SRC, OUT, read, seasonal_medians

WEATHER_FIELDS = {'temp':'kma_temp_mean_c_7d','rain':'kma_rain_reported_sum_7d','rain_days':'kma_rain_reported_days_7d','sun':'kma_sunshine_h_7d','humidity':'kma_humidity_pct_7d'}
MARKET_FIELDS = {'breadth3':'fraction_up_3','within3':'within_market_price_3','mix3':'mix_3','volume_ratio':'volume_vs_past28'}


def main():
    pred=read(SRC/'evaluation_predictions.csv').sort_values(DATE)
    pred['year']=pred[DATE].dt.year
    assert len(pred)==1495
    weather=read(WEATHER).set_index(DATE).sort_index()
    w=weather[list(WEATHER_FIELDS.values())].rename(columns={v:k for k,v in WEATHER_FIELDS.items()})
    m=read(MARKET).query("item=='배추'").set_index(DATE).sort_index()
    px=m[PRICE]
    market=m[list(MARKET_FIELDS.values())].rename(columns={v:k for k,v in MARKET_FIELDS.items()})
    market[['breadth3','within3','mix3']]*=100
    market['change3']=px.pct_change(3)*100
    market['change7d']=(px/px.reindex(px.index-pd.Timedelta(days=7)).to_numpy()-1)*100
    market['from_high']=(px/px.shift(1).rolling(28).max()-1)*100
    cuts=pd.read_csv(SRC/'thresholds.csv').pivot(index='year',columns='model',values='cut')
    for name in ['market','weather']:
        pred['margin_'+name]=pred['fno_'+name]-pred.year.map(cuts['fno_'+name])
        assert pred['margin_'+name].ge(0).equals(pred['alert_fno_'+name])
    sub=read(OUT/'substitution_2026.csv')
    variants=['seasonal','prior_year','seasonal_keep_gaps','temperature','rain','sky']
    pred=pred.merge(sub[[DATE,*['alert_'+name for name in variants]]],on=DATE,how='left',validate='one_to_one')
    pos=pred[pred.spike_label.eq(1)].copy()
    feat=market.join(w).reindex(pos[DATE])
    normals=seasonal_medians(w,feat.index,list(w.columns))
    feat=feat.join((w.reindex(feat.index)-normals).add_suffix('_anom'))
    pos=pos.join(feat,on=DATE,validate='one_to_one')
    rows=[]
    for (year,rid),g in pos.groupby(['year','run_id']):
        def first(model):
            return g.loc[g['alert_fno_'+model],DATE].min()
        a,b=first('market'),first('weather')
        group=('both' if pd.notna(a) else 'gained') if pd.notna(b) else ('lost' if pd.notna(a) else 'neither')
        d=dict(year=year,run_id=rid,group=group,start=g[DATE].min(),end=g[DATE].max(),n_origins=len(g),first_market=a,first_weather=b,
               peak_margin_market=g.margin_market.max(),peak_margin_weather=g.margin_weather.max())
        for alt in variants:
            d["detected_"+alt]=int(g['alert_'+alt].eq(True).any()) if year==2026 else np.nan
        for col in feat.columns:
            d[col]=g[col].iloc[0]
            day=min([x for x in (a,b) if pd.notna(x)],default=pd.NaT)
            d[col+'_at_alert']=g.loc[g[DATE].eq(day),col].iloc[0] if pd.notna(day) else np.nan
        rows.append(d)
    ep=pd.DataFrame(rows)
    assert len(ep)==116 and not ep.run_id.duplicated().any()
    reference=pd.read_csv(SRC/'paired_episode_changes.csv').query("model=='fno' and budget==0.10").set_index('year')
    counts=pd.crosstab(ep.year,ep.group)
    assert counts[['gained','lost']].equals(reference[['gained','lost']].astype(counts.dtypes.iloc[0]))
    ep.to_csv(OUT/'all_episodes.csv',index=False,encoding='utf-8-sig')
    ep[ep.group.isin(['gained','lost'])].to_csv(OUT/'discordant_33.csv',index=False,encoding='utf-8-sig')
    summaries=[]
    for period,frame in [('all',ep),('2022-25',ep[ep.year.lt(2026)]),('2026',ep[ep.year.eq(2026)])]:
        for label,g in frame.groupby('group'):
            for col in feat:
                for at in ['', '_at_alert']:
                    val=g[col+at].dropna()
                    summaries.append(dict(period=period,group=label,anchor='first_alert' if at else 'start',feature=col,n=len(val),
                                          median=val.median(),q1=val.quantile(.25),q3=val.quantile(.75)))
    pd.DataFrame(summaries).to_csv(OUT/'group_summary.csv',index=False)
    print(counts)
    print(ep.groupby('group')[['change3','breadth3','from_high','within3','mix3','temp_anom','rain_anom','sun_anom','humidity_anom','volume_ratio']].median().round(1).to_string())
    print(ep.query("year==2026")[['start','end','group','change3','breadth3','from_high','temp_anom','rain','rain_anom','sun_anom','peak_margin_market','peak_margin_weather','detected_seasonal','detected_prior_year']].round(2).to_string(index=False))
    print('year2026 all alerts',[(c,sub[c].sum(),sub.loc[sub.spike_label.eq(0),c].sum()) for c in ['alert_fno_market','alert_fno_weather','alert_seasonal','alert_prior_year']])

if __name__=='__main__':
    main()



