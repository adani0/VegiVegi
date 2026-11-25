from pathlib import Path
import json,time,datetime
import requests,pandas as pd
from fetch_ifs import OUT,CACHE,REGIONS

status=pd.read_csv(OUT/'ifs_fetch_status.csv').fillna('');dates=status[(status.status!='ok')&status.error.str.contains('429')].date.tolist()
for date in dates:
    params=dict(latitude=','.join(str(v[0]) for v in REGIONS.values()),longitude=','.join(str(v[1]) for v in REGIONS.values()),run=date+'T00:00',models='ecmwf_ifs',hourly='precipitation,temperature_2m',forecast_days=4,timezone='UTC')
    while True:
        r=requests.get('https://single-runs-api.open-meteo.com/v1/forecast',params=params,timeout=90)
        if r.status_code==429:
            wait=max(30,int(r.headers.get('Retry-After','120'))+5)
            deadline=datetime.datetime.now(datetime.timezone.utc)+datetime.timedelta(seconds=wait)
            (OUT/'ifs_retry_progress.json').write_text(json.dumps(dict(status='waiting_for_provider_limit',date=date,retry_after_utc=deadline.isoformat(),seconds=wait)),encoding='utf-8')
            print('RATE LIMIT: respecting Retry-After',wait,'seconds',flush=True)
            for chunk in range(0,wait,30):time.sleep(min(30,wait-chunk))
            continue
        r.raise_for_status();payload=r.json();assert isinstance(payload,list) and len(payload)==8
        (CACHE/f'{date}.json').write_text(json.dumps(payload),encoding='utf-8');print('RETRY OK',date,flush=True);break
    time.sleep(2)
(OUT/'ifs_retry_progress.json').write_text(json.dumps(dict(status='downloaded_all_rate_limited_dates',dates=dates)),encoding='utf-8')
print('RETRY ALL DOWNLOADED',flush=True)
