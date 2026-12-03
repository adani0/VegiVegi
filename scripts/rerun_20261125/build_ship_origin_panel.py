"""Build national prices and prior-volume-weighted origin weather from the same settlement exports."""
from pathlib import Path
import re, zipfile, gzip, json, shutil, xml.etree.ElementTree as ET
import numpy as np
import pandas as pd
from rebuild_four_crop_shipments import OUT,ROOT,CROPS,END
from fetch_ship_origin_kma import FIELDS

GEO=OUT/'geography'
OLD=ROOT/'data/at_market_rebuilt_exact7_v01/full_panel'
PROVINCES={'서울':'서울','부산':'부산','대구':'대구','인천':'인천','광주':'광주','대전':'대전','울산':'울산','세종':'세종','경기':'경기','강원':'강원','충청북':'충북','충청남':'충남','전라북':'전북','전북':'전북','전라남':'전남','경상북':'경북','경상남':'경남','제주':'제주'}
def province(text):
    return next((v for k,v in PROVINCES.items() if str(text).startswith(k)),'')
def district(origin):
    parts=str(origin).split()
    if not parts:return '',''
    rest=''.join(t for t in parts[1:] if t not in ('서울','부산','인천','광주','대구','울산','대전'))
    prov=province(parts[0])
    if parts[0]=='전남광주통합특별시':
        prov='광주' if rest in ('동구','서구','남구','북구','광산구') or '광주' in parts[1:] else '전남'
    return prov,rest
def read_grid(path):
    with zipfile.ZipFile(path) as z:
        strings=[''.join(e.itertext()) for e in ET.fromstring(z.read('xl/sharedStrings.xml'))]
        root=ET.fromstring(z.read('xl/worksheets/sheet1.xml'))
    table=[]
    for row in root.findall('.//{*}sheetData/{*}row'):
        fields={}
        for cell in row.findall('{*}c'):
            value=cell.findtext('{*}v')
            if value is not None:
                fields[re.sub(r'\d','',cell.get('r'))]=strings[int(value)] if cell.get('t')=='s' else value
        if fields.get('A')=='kor' and not fields.get('E'):
            prov,key=district(fields.get('C','')+' '+fields.get('D',''))
            if key or prov=='세종':
                table.append((prov,key,float(fields['O']),float(fields['N'])))
    table=pd.DataFrame(table,columns=['province','district','lat','lon'])
    # Some cities appear only as a set of districts in the KMA grid.
    aliases=table.copy()
    aliases['district']=aliases.district.str.extract(r'^(.+?시).+구$',expand=False)
    aliases=aliases.dropna().groupby(['province','district'],as_index=False)[['lat','lon']].mean()
    return pd.concat([table,aliases],ignore_index=True).drop_duplicates(['province','district']).set_index(['province','district'])
def distances(lat,lon,sites):
    p=np.deg2rad(lat)
    q=np.deg2rad(sites.lat)
    a=np.sin((q-p)/2)**2+np.cos(p)*np.cos(q)*np.sin(np.deg2rad(sites.lon-lon)/2)**2
    return 6371.0088*2*np.arcsin(np.sqrt(a))
def map_origins(origins):
    grid=pd.concat([read_grid(GEO/'kma_grid_202610.xlsx'),read_grid(GEO/'kma_grid.xlsx')])
    grid=grid[~grid.index.duplicated()]
    grid.loc[('경북','군위군'),:]=grid.loc[('대구','군위군')].to_numpy()
    # Historic Cheongwon county and Masan city no longer appear as such in the current grid.
    historic=json.loads(gzip.decompress((GEO/'kostat_municipalities_2013.json.gz').read_bytes()))
    for prov,name,codes in [('충북','청원군',{'33310'}),('경남','마산시',{'38113','38114'})]:
        areas=[];centers=[]
        for feature in historic['features']:
            if feature['properties']['code'] not in codes:continue
            geom=feature['geometry']
            polygons=[geom['coordinates']] if geom['type']=='Polygon' else geom['coordinates']
            for polygon in polygons:
                for j,ring in enumerate(polygon):
                    xy=np.asarray(ring)
                    x,y=xy[:,0],xy[:,1]
                    cross=x[:-1]*y[1:]-x[1:]*y[:-1]
                    if abs(cross.sum())<1e-10:continue
                    centers.append([np.dot(y[:-1]+y[1:],cross)/(3*cross.sum()),np.dot(x[:-1]+x[1:],cross)/(3*cross.sum())])
                    areas.append(abs(cross.sum())*(1 if j==0 else -1))
        grid.loc[(prov,name),:]=np.average(centers,weights=areas,axis=0)
    sites=pd.read_csv(GEO/'stations.csv').dropna(subset=['lat','lon']).set_index('station_id')
    results=[]
    for origin in sorted(origins):
        prov,city=district(origin)
        rec=dict(origin=origin,province=prov,district=city,station_id=None,station=None,distance_km=None)
        if not prov:reason='imported' if origin.startswith(('수입','원양')) else 'unknown'
        elif not city and prov!='세종':reason='province_only'
        elif (prov,city) not in grid.index:reason='district_not_in_grid'
        else:
            g=grid.loc[(prov,city)]
            dist=distances(g.lat,g.lon,sites)
            # Use an in-district station when its geographic distance is reasonable;
            # otherwise choose the station nearest the district reference point.
            has_address=sites.address.fillna('').str.cat(sites.old_address.fillna(''),sep=' ')
            cleaned=has_address.str.replace(r'\s+','',regex=True)
            inside=cleaned.str.contains(city,regex=False) & has_address.map(lambda a:district(a)[0]==prov) if city else has_address.str.startswith('세종')
            near=dist[inside & dist.le(60)]
            sid=near.idxmin() if len(near) else dist.idxmin()
            reason='same_district' if len(near) else 'nearest_station'
            rec.update(station_id=sid,station=sites.loc[sid,'station'],distance_km=round(dist[sid],2),ref_lat=g.lat,ref_lon=g.lon)
        rec['reference']='KOSTAT 2013 district geometry' if city in ('청원군','마산시') else ('KMA district coordinate' if rec['station_id'] is not None else '')
        rec['match']=reason
        results.append(rec)
    return pd.DataFrame(results)
def trade():
    manifest=pd.read_csv(OUT/'trade_sources.csv')
    codes=pd.read_csv(ROOT/'data/historical_auction_2015_2023/epis_market_names.csv',dtype=str)
    markets=dict(zip(codes.official_legacy_name.str.replace('도매시장','',regex=False).replace({'인천구월':'인천남촌'}),codes.study_code))
    assert len(markets)==32
    frames=[]; totals=[]; market_days=[]; rejected=[]
    combined=OUT/'market_origin_daily.csv.gz'
    with gzip.open(combined.with_suffix('.tmp'),'wt',encoding='utf-8',newline='') as stream:
        first=True
        for row in manifest.sort_values(['start','item']).itertuples():
            if not row.rows:continue
            f=OUT/'raw'/row.archive.replace('.xls.gz','.csv.gz')
            a=pd.read_csv(f,keep_default_na=False,dtype={'day':str})
            assert a.lines.sum()==row.rows
            a['market_code']=a.market.map(markets)
            missing=a.market_code.isna()
            if missing.any():rejected.append(a[missing].groupby(['item','market']).agg({'kg':'sum','won':'sum','lines':'sum'}).reset_index())
            a=a.loc[~missing]
            a.to_csv(stream,index=False,header=first);first=False
            frames.append(a.groupby(['day','item','origin'],as_index=False)[['kg','won','lines']].sum())
            totals.append(a.groupby(['day','item'],as_index=False).agg(kg=('kg','sum'),won=('won','sum'),n_markets=('market','nunique'),lines=('lines','sum')))
            market_days.append(a.groupby(['day','item','market_code'],as_index=False)[['kg','won']].sum())
    combined.with_suffix('.tmp').replace(combined)
    a=pd.concat(frames,ignore_index=True)
    a.day=pd.to_datetime(a.day)
    a.to_csv(OUT/'origin_daily.csv.gz',index=False)
    n=pd.concat(totals,ignore_index=True)
    n.day=pd.to_datetime(n.day)
    n['price_won_kg']=n.won.div(n.kg).where(n.kg.gt(0)&n.won.gt(0))
    n['target_day']=n.day+pd.Timedelta(days=7)
    future=n[['day','item','price_won_kg']].rename(columns={'day':'target_day','price_won_kg':'target_price'})
    n=n.merge(future,on=['item','target_day'],how='left',validate='many_to_one')
    n['spike20']=n.target_price.ge(1.20*n.price_won_kg).where(n.target_price.notna() & n.price_won_kg.notna()).astype('Int64')
    if rejected:pd.concat(rejected).groupby(['item','market']).sum().to_csv(OUT/'excluded_markets.csv')
    market=pd.concat(market_days,ignore_index=True)
    market.to_csv(OUT/'market_daily.csv.gz',index=False)
    n.sort_values(['item','day']).to_csv(OUT/'national_trade_daily.csv',index=False)
    m=map_origins(a.origin.unique())
    m.to_csv(OUT/'origin_station_map.csv',index=False)
    return a,n,m

def panel(a,n,m):
    sites=sorted(m.station_id.dropna().unique().astype(int))
    idx=pd.date_range(a.day.min(),pd.Timestamp(END),freq='D')
    reference_days=pd.read_csv(OLD/'national_exact7_with_market_features.csv',usecols=['item','경매일자'],parse_dates=['경매일자'])
    hours={}
    raw_data=[]
    for sid in sites:
        files=[OUT/'kma_raw'/f'{sid}_{year}.csv.gz' for year in sorted(set(idx.year))]
        raw=pd.concat([pd.read_csv(f,parse_dates=['day']).set_index('day') for f in files]).reindex(idx)
        raw_data.append(raw.assign(station_id=sid).rename_axis('observation_day').reset_index())
        obs=raw.shift(1)
        feats=obs.add_suffix('_prev_day')
        for field in ('temp_mean_c','temp_min_c','temp_max_c','humidity_pct','sunshine_h','cloud_tenths'):
            for days,minimum in ((3,2),(7,5)):
                feats[f'{field}_mean_{days}d']=obs[field].rolling(days,min_periods=minimum).mean()
        for field,events in [('hot30',obs.temp_max_c.ge(30).where(obs.temp_max_c.notna())),('frost',obs.temp_min_c.lt(0).where(obs.temp_min_c.notna()))]:
            feats[f'{field}_days_7d']=events.rolling(7,min_periods=5).sum()
        for days in (7,28):
            feats[f'rain_reported_sum_{days}d']=obs.rain_mm.rolling(days,min_periods=1).sum()
            feats[f'rain_reported_days_{days}d']=obs.rain_mm.notna().astype(float).rolling(days,min_periods=days).sum()
        for col in feats:
            hours.setdefault(col,{})[sid]=feats[col]
    hours={k:pd.DataFrame(v,index=idx) for k,v in hours.items()}
    pd.concat(raw_data,ignore_index=True).to_csv(OUT/'station_observations.csv.gz',index=False)
    rows=[];weights=[]
    for item,grp in a.groupby('item'):
        by=grp.pivot(index='day',columns='origin',values='kg').reindex(idx).fillna(0)
        known_gap=pd.DatetimeIndex(reference_days.loc[reference_days.item.eq(item),'경매일자']).difference(grp.day.unique()).intersection(idx)
        by.loc[known_gap]=np.nan
        hist=by.rolling(7,min_periods=7).sum().shift(1).clip(lower=0)
        mapping=m.set_index('origin').station_id.reindex(hist.columns)
        station_weights=hist.T.groupby(mapping).sum().T.reindex(columns=sites,fill_value=0)
        total=hist.sum(axis=1,min_count=1)
        wx=pd.DataFrame(index=idx)
        wx['prior7_weight_kg']=total
        wx['origin_mapped_share']=station_weights.sum(axis=1)/total.where(total.gt(0))
        share=station_weights.div(total.where(total.gt(0)),axis=0)
        for k,values in hours.items():
            coverage=share.where(values.notna()).sum(axis=1,min_count=1)
            wx[k]=(share*values).sum(axis=1,min_count=1)/coverage.where(coverage.gt(0))
            wx[k+'_coverage']=coverage.where(total.gt(0)).fillna(0).where(total.gt(0))
        share.columns.name='station_id'
        weights.append(share.where(share.gt(0)).stack().rename('prior7_national_share').rename_axis(['day','station_id']).reset_index().assign(item=item))
        rows.append(wx.rename_axis('day').reset_index().assign(item=item))
    pd.concat(weights,ignore_index=True).to_csv(OUT/'origin_station_weights.csv.gz',index=False)
    combined=n.merge(pd.concat(rows,ignore_index=True),on=['day','item'],validate='one_to_one')
    combined.sort_values(['item','day']).to_csv(OUT/'national_origin_weather_exact7.csv',index=False)
    ref=pd.read_csv(OLD/'national_exact7_with_market_features.csv',usecols=['item','경매일자','거래물량_kg','거래금액_원','가격_원kg'],parse_dates=['경매일자']).rename(columns={'경매일자':'day','거래물량_kg':'previous_kg','거래금액_원':'previous_won','가격_원kg':'previous_price'})
    audit=n.merge(ref,on=['day','item'],how='outer',indicator=True,validate='one_to_one')
    audit['kg_diff']=audit.kg-audit.previous_kg
    audit['won_diff']=audit.won-audit.previous_won
    audit.to_csv(OUT/'previous_panel_comparison.csv.gz',index=False)
    return combined

if __name__=='__main__':
    import sys
    if '--weather-only' in sys.argv:
        a=pd.read_csv(OUT/'origin_daily.csv.gz',keep_default_na=False,parse_dates=['day'])
        n=pd.read_csv(OUT/'national_trade_daily.csv',parse_dates=['day','target_day'])
        m=map_origins(a.origin.unique())
        m.to_csv(OUT/'origin_station_map.csv',index=False)
    else:a,n,m=trade()
    if '--trade-only' not in sys.argv:panel(a,n,m)
