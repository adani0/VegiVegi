"""Fetch explicit ECMWF initialization runs for the fixed LLM sample dates."""
from pathlib import Path
import json,os
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from fetch_current_session_sources import get,REGIONS,MAP,ROOT,DATA
OUT=ROOT/os.environ.get('AGRI_CURRENT_OUT','model_results/current_session')

def main():
    tasks=json.loads((OUT/'llm_tasks.json').read_text(encoding='utf-8'))
    dates=sorted({t['date'] for t in tasks});regions=list(REGIONS)
    def fetch(date):
        params=dict(latitude=','.join(str(REGIONS[r][0]) for r in regions),
            longitude=','.join(str(REGIONS[r][1]) for r in regions),run=date+'T00:00',
            models='ecmwf_ifs',hourly='precipitation,temperature_2m',forecast_days=10,timezone='UTC')
        url='https://single-runs-api.open-meteo.com/v1/forecast'
        payload=json.loads(get(url,params,DATA/f'weather/single_runs/{date}.json'))
        records=[]
        for region,response in zip(regions,payload):
            d=pd.DataFrame(response['hourly']);d['time']=pd.to_datetime(d.time)+pd.Timedelta(hours=9)
            for lead in [1,2,3]:
                day=pd.Timestamp(date)+pd.Timedelta(days=lead);g=d[d.time.dt.normalize()==day]
                records.append(dict(region=region,origin_date=date,run_utc=date+'T00:00',lead=lead,
                    forecast_date=str(day.date()),rain_mm=g.precipitation.sum(min_count=24),temp_c=g.temperature_2m.mean(),hours=len(g)))
        print('SINGLE RUN',date,flush=True);return records
    rows=[]
    with ThreadPoolExecutor(max_workers=2) as executor:
        for result in executor.map(fetch,dates):rows.extend(result)
    d=pd.DataFrame(rows);d.to_csv(DATA/'weather/single_run_forecasts.csv',index=False)
    enriched=[]
    for task in tasks:
        t=dict(task);g=d[(d.origin_date==task['date'])&d.region.isin(MAP[task['item']])]
        for lead,part in g.groupby('lead'):
            t['weather'][f'ecmwf_run00utc_rain_d{lead}_mm']=round(part.rain_mm.mean(),3)
            t['weather'][f'ecmwf_run00utc_temp_d{lead}_c']=round(part.temp_c.mean(),3)
        t['forecast_run_utc']=task['date']+'T00:00';enriched.append(t)
    # Preserve the earlier task file, which generated the first prompt version.
    (OUT/'llm_tasks_before_single_runs.json').write_text(json.dumps(tasks,ensure_ascii=False,indent=2),encoding='utf-8')
    (OUT/'llm_tasks.json').write_text(json.dumps(enriched,ensure_ascii=False,indent=2),encoding='utf-8')
    (DATA/'weather/single_run_protocol.json').write_text(json.dumps(dict(endpoint='https://single-runs-api.open-meteo.com/v1/forecast',
        model='ecmwf_ifs',dates=len(dates),initialization='00 UTC on origin date',
        forecast_origin='end of origin trading day (KST)',typical_availability='initialization +4-6h per provider docs',
        note='Archived model runs; provider historical reforecast/hindcast coverage and model version changes prevent a claim of independently verified original public dissemination.'),indent=2),encoding='utf-8')

if __name__=='__main__':main()
