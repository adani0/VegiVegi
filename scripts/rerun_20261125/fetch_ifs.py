from pathlib import Path
import os,json,time,datetime,shutil,concurrent.futures,threading
import requests,pandas as pd
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/os.environ.get('AGRI_RUN_OUT','model_results/rerun_20261125_v01');CACHE=OUT/'ifs_raw';CACHE.mkdir(parents=True,exist_ok=True)
REGIONS={'Hongcheon':(37.697,127.889),'Pyeongchang':(37.37,128.39),'Haenam':(34.573,126.599),'Jeju':(33.489,126.498),'Muan':(34.991,126.481),'Changnyeong':(35.544,128.492),'Jindo':(34.486,126.263),'Sinan':(34.827,126.108)}
def main():
    p=pd.read_csv(ROOT/'data/processed/target_items_daily_market.csv',usecols=['경매일자'])
    dates=sorted(x for x in p['경매일자'].unique() if x>='2024-03-01')
    previous=ROOT/'data/current_session/weather/single_runs'
    rows=[];status=[];lock=threading.Lock();counter=[0]
    def fetch(date):
        path=CACHE/f'{date}.json';old=previous/f'{date}.json';data=None;error=''
        if not path.exists() and old.exists():shutil.copy2(old,path)
        if path.exists():
            try:data=json.loads(path.read_text(encoding='utf-8'))
            except Exception:data=None
        if data is None:
            params=dict(latitude=','.join(str(x[0]) for x in REGIONS.values()),longitude=','.join(str(x[1]) for x in REGIONS.values()),run=date+'T00:00',models='ecmwf_ifs',hourly='precipitation,temperature_2m',forecast_days=4,timezone='UTC')
            for attempt in range(5):
                try:
                    r=requests.get('https://single-runs-api.open-meteo.com/v1/forecast',params=params,timeout=70)
                    if r.status_code in [400,404]:error=r.text[:300];break
                    r.raise_for_status();data=r.json();assert isinstance(data,list) and len(data)==8
                    path.write_text(json.dumps(data),encoding='utf-8');break
                except Exception as exc:error=str(exc)[:250];time.sleep(min(30,3*(attempt+1)))
            time.sleep(.7)
        records=[]
        if isinstance(data,list) and len(data)==8:
            for region,response in zip(REGIONS,data):
                h=pd.DataFrame(response['hourly']);h['time']=pd.to_datetime(h['time'])+pd.Timedelta(hours=9)
                for lead in [1,2,3]:
                    day=pd.Timestamp(date)+pd.Timedelta(days=lead);g=h[h.time.dt.normalize()==day]
                    records.append(dict(region=region,origin_date=date,run_utc=date+'T00:00',lead=lead,forecast_date=str(day.date()),rain_mm=g.precipitation.sum(min_count=24),temp_c=g.temperature_2m.mean() if g.temperature_2m.notna().sum()==24 else float('nan'),hours=len(g)))
        with lock:
            counter[0]+=1
            if counter[0]%20==0 or error:print('IFS',counter[0],'/',len(dates),date,'OK' if records else error[:90],flush=True)
        return records,dict(date=date,status='ok' if records else 'missing',error=error if not records else '')
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        for records,s in ex.map(fetch,dates):
            rows.extend(records);status.append(s)
            if len(status)%20==0:
                pd.DataFrame(rows).to_csv(OUT/'ifs_region_forecasts.csv',index=False)
                pd.DataFrame(status).to_csv(OUT/'ifs_fetch_status.csv',index=False)
    pd.DataFrame(rows).to_csv(OUT/'ifs_region_forecasts.csv',index=False)
    pd.DataFrame(status).to_csv(OUT/'ifs_fetch_status.csv',index=False)
    protocol=dict(model='ecmwf_ifs',regions=REGIONS,run='00 UTC on each origin date; end-of-day KST forecast origin',aggregation='next three full KST calendar days; rain sum / temperature mean; 24 valid hours required',archive_start='2024-03-01',early_dates='IFS unavailable: retain missing plus availability flag; no substitution by observed future weather',fetched_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),dates=len(dates),success=sum(x['status']=='ok' for x in status))
    (OUT/'ifs_protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
    print('IFS FINISHED',protocol['success'],'/',len(dates),flush=True)
if __name__=='__main__':main()


