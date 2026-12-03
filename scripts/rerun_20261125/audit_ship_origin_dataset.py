"""Publish paired market/weather features and verify the source arithmetic for all four crops."""
import gzip, hashlib,json
from pathlib import Path
import numpy as np
import pandas as pd
from rebuild_four_crop_shipments import OUT,ROOT
from build_ship_origin_panel import OLD
from audit_exact7_data_design import targets
from compare_exact7_market_breadth import features

def publish():
    panel=pd.read_csv(OUT/'national_origin_weather_exact7.csv',parse_dates=['day','target_day'])
    assert not panel.duplicated(['day','item']).any()
    labels=panel.set_index(['item','day']).price_won_kg.reindex(pd.MultiIndex.from_arrays([panel.item,panel.day+pd.Timedelta(days=7)])).reset_index(drop=True)
    np.testing.assert_allclose(labels,panel.target_price,equal_nan=True)
    assert (panel.loc[labels.notna(),'spike20'].to_numpy()==(labels[labels.notna()].to_numpy()>=1.20*panel.loc[labels.notna(),'price_won_kg'].to_numpy())).all()
    national=panel.rename(columns={'day':'경매일자','price_won_kg':'가격_원kg','kg':'거래물량_kg','won':'거래금액_원'})
    market=pd.read_csv(OUT/'market_daily.csv.gz',dtype={'market_code':str,'day':str}).rename(columns={'day':'경매일자','kg':'거래물량_kg','won':'거래금액_원','market_code':'도매시장코드'})
    market['경매일자']=pd.to_datetime(market['경매일자'])
    market['가격_원kg']=market['거래금액_원'].div(market['거래물량_kg']).where(market['거래물량_kg'].gt(0))
    key=['item','경매일자']
    ns=national.set_index(key).sort_index()
    agg=market.groupby(key)[['거래물량_kg','거래금액_원']].sum()
    assert ns.index.equals(agg.index)
    np.testing.assert_allclose(agg['거래물량_kg'],ns['거래물량_kg'],rtol=0,atol=1e-5)
    np.testing.assert_allclose(agg['거래금액_원'],ns['거래금액_원'],rtol=0,atol=.01)
    baseline=targets(national)
    signals=features(baseline,market,national[key].assign(exact_national_totals=True))
    out=baseline.merge(signals.drop(columns='volume_vs_same_weekday'),on=key,validate='one_to_one')
    weather=panel.columns[panel.columns.get_loc('prior7_weight_kg'):].tolist()
    enriched=out.merge(national[key+['n_markets','lines']+weather],on=key,validate='one_to_one')
    enriched.to_csv(OUT/'training_market_origin_weather.csv.gz',index=False)
    ref=pd.read_csv(OLD/'national_exact7_with_market_features.csv',usecols=key+['spike20'],parse_dates=['경매일자'])
    comp=enriched[key+['spike20']].merge(ref,on=key,suffixes=('_new','_previous')).dropna().copy()
    comp['changed']=comp.spike20_new.ne(comp.spike20_previous)
    comp[comp.changed].to_csv(OUT/'changed_spike_labels.csv',index=False)
    daily=pd.read_csv(OUT/'origin_daily.csv.gz',keep_default_na=False,parse_dates=['day'])
    mapping=pd.read_csv(OUT/'origin_station_map.csv',keep_default_na=False)
    mapping.station_id=pd.to_numeric(mapping.station_id,errors='coerce')
    direct=daily.merge(mapping[['origin','station_id','match']],on='origin',validate='many_to_one')
    direct['mapped_kg']=direct.kg.where(direct.station_id.notna(),0)
    counts=direct.groupby(['item','match']).kg.sum()
    counts.to_csv(OUT/'origin_volume_by_match.csv')
    obs=pd.read_csv(OUT/'station_observations.csv.gz',parse_dates=['observation_day'])
    actual=0
    for item,rows in panel.groupby('item'):
        sampled=rows.loc[rows.temp_mean_c_prev_day.notna()].sample(10,random_state=419)
        for r in sampled.itertuples():
            start=r.day-pd.Timedelta(days=7)
            prior=direct.loc[direct.item.eq(item)&direct.day.between(start,r.day-pd.Timedelta(days=1))]
            kg=prior.groupby(['origin','station_id'],dropna=False).kg.sum().clip(lower=0).reset_index()
            wx=obs.loc[obs.observation_day.eq(r.day-pd.Timedelta(days=1)),['station_id','temp_mean_c']].dropna()
            valid=kg.merge(wx,on='station_id')
            np.testing.assert_allclose(valid.kg.sum()/kg.kg.sum(),r.temp_mean_c_prev_day_coverage,rtol=1e-10)
            np.testing.assert_allclose(np.average(valid.temp_mean_c,weights=valid.kg),r.temp_mean_c_prev_day,atol=1e-9)
            actual+=1
    coverage_cols=[col for col in weather if col.endswith('_coverage') or col=='origin_mapped_share']
    assert all(panel[k].dropna().between(-1e-12,1+1e-12).all() for k in coverage_cols)
    summary=panel.groupby('item').agg(first=('day','min'),last=('day','max'),days=('day','count'),exact7_known=('spike20','count'),events=('spike20','sum'),mean_past7_geo_coverage=('origin_mapped_share','mean'),mean_past7_temp_coverage=('temp_mean_c_prev_day_coverage','mean'),mean_past7_reported_rain_coverage=('rain_mm_prev_day_coverage','mean'))
    summary['mapped_share_of_traded_kg']=direct.groupby('item').mapped_kg.sum()/direct.groupby('item').kg.sum()
    summary['changed_labels_on_common_known_dates']=comp.groupby('item').changed.sum()
    summary.to_csv(OUT/'summary_by_crop.csv')
    panel.assign(year=panel.day.dt.year).groupby(['item','year'])[coverage_cols].mean().to_csv(OUT/'weather_coverage_by_year.csv')
    manifest=pd.read_csv(OUT/'trade_sources.csv')
    for row in manifest.itertuples():
        assert hashlib.sha256(gzip.decompress((OUT/'raw'/row.archive).read_bytes())).hexdigest()==row.sha256
    prior=pd.read_csv(ROOT/'data/cabbage_origin_weights_history_v01/manifest.csv').groupby(['start','end'],as_index=False).n.sum()
    cabbage=prior.merge(manifest[manifest.item.eq('배추')],on=['start','end'])
    assert (cabbage.n==cabbage.rows).all()
    assert market['도매시장코드'].nunique()==32 and len(manifest)==576
    raw_counts=manifest.groupby(manifest.start.str[:4]).rows.sum()
    quality=dict(snapshot_end=str(panel.day.max().date()),market_count=market['도매시장코드'].nunique(),exports=len(manifest),raw_rows=int(manifest.rows.sum()),crop_days=len(panel),weather_mapped_origin_labels=int(mapping.station_id.notna().sum()),all_distinct_origin_labels=len(mapping),used_stations=int(mapping.station_id.nunique()),verified_reference_cabbage_months=len(cabbage),independently_recomputed_weather_rows=actual,label_changes=len(comp[comp.changed]),common_labeled_rows=len(comp),source_rows_by_year=raw_counts.to_dict())
    (OUT/'audit.json').write_text(json.dumps(quality,ensure_ascii=False,indent=2))
    print(summary.to_string(),quality)
if __name__=='__main__':publish()
