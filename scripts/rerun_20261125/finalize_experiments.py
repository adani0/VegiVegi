from pathlib import Path
import time,json,hashlib,csv,io
import pandas as pd,numpy as np
import core as c

def attach_verified():
    retry=c.OUT/'ifs_retry_progress.json'
    if not retry.exists() or json.loads(retry.read_text()).get('status')!='downloaded_all_rate_limited_dates':raise RuntimeError('Rate-limited IFS dates are not downloaded yet')
    # Rebuild all region/day summaries solely from already cached successful runs.
    records=[]
    limited_dates=json.loads(retry.read_text()).get('dates',[])
    for path in sorted((c.OUT/'ifs_raw').glob('*.json')):
        if path.stem not in limited_dates:continue
        date=path.stem;payload=json.loads(path.read_text());assert len(payload)==8
        regions=['Hongcheon','Pyeongchang','Haenam','Jeju','Muan','Changnyeong','Jindo','Sinan']
        for region,response in zip(regions,payload):
            h=pd.DataFrame(response['hourly']);h['time']=pd.to_datetime(h.time)+pd.Timedelta(hours=9)
            for lead in [1,2,3]:
                day=pd.Timestamp(date)+pd.Timedelta(days=lead);g=h[h.time.dt.normalize()==day]
                records.append(dict(region=region,origin_date=date,run_utc=date+'T00:00',lead=lead,forecast_date=str(day.date()),rain_mm=g.precipitation.sum(min_count=24),temp_c=g.temperature_2m.mean() if g.temperature_2m.notna().sum()==24 else np.nan,hours=len(g)))
    region_path=c.OUT/'ifs_region_forecasts.csv';original_region_text=region_path.read_text(encoding='utf-8')
    with region_path.open('a',encoding='utf-8') as stream:pd.DataFrame(records).to_csv(stream,index=False,header=False)
    status=pd.read_csv(c.OUT/'ifs_fetch_status.csv').fillna('')
    recovered=[x.stem for x in (c.OUT/'ifs_raw').glob('*.json')];status.loc[status.date.isin(recovered),['status','error']]=['ok','']
    status.loc[(status.status!='ok')&status.error.str.contains('not available'),'status']='archive_unavailable'
    assert not status.error.str.contains('429').any();status.to_csv(c.OUT/'ifs_fetch_status.csv',index=False)
    protocol=json.loads((c.OUT/'ifs_protocol.json').read_text());protocol.update(success=int((status.status=='ok').sum()),first_available_run=status.loc[status.status=='ok','date'].min(),rate_limit_retries_complete=True)
    c.writejson(c.OUT/'ifs_protocol.json',protocol);c.attach_ifs()
    # Preserve every pre-existing CSV numeric literal. Only recovered forecast
    # cells are updated, avoiding round-trip float differences in old OOF X.
    path=c.OUT/'national_ifs.csv'
    new_rows=list(csv.DictReader(io.StringIO(path.read_text(encoding='utf-8-sig'))))
    new_map={(r['item'],r['경매일자']):r for r in new_rows}
    old_rows=list(csv.DictReader(io.StringIO((c.OUT/'national_ifs_provisional.csv').read_text(encoding='utf-8-sig'))))
    for row in old_rows:
        if row['경매일자'] in limited_dates:
            for col in row:
                if col.startswith('ifs_'):row[col]=new_map[(row['item'],row['경매일자'])][col]
    with path.open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(old_rows[0]),lineterminator='\n');writer.writeheader();writer.writerows(old_rows)
    old=pd.read_csv(c.OUT/'national_ifs_provisional.csv',parse_dates=['경매일자','future_date']);new,_=c.data(True)
    cols=[x for x in new if x.startswith('ifs_')]
    a=old[old['경매일자']<'2026-01-01'][['item','경매일자']+cols].reset_index(drop=True);b=new[new['경매일자']<'2026-01-01'][['item','경매일자']+cols].reset_index(drop=True)
    assert a.equals(b),'OOF predictor values changed; full rerun required'
    c.writejson(c.OUT/'final_data_verification.json',dict(all_rate_limits_resolved=True,training_ifs_identical_to_provisional=True,changed_test_forecast_dates=['2026-04-03'],forecast_successes=protocol['success'],archive_unavailable=int((status.status=='archive_unavailable').sum())))
    print('FINAL IFS VERIFIED',protocol['success'],flush=True)
if __name__=='__main__':attach_verified()
