"""Collect the missing Seosan observations for the same 18-variable KMA experiment."""
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
from add_kma_station_weather import fetch
from fetch_cabbage_origin_weight_history import OUT
def job(arg):
    year,code=arg
    return fetch((129,year,code),OUT/'seosan_raw',station_names={129:'서산'})
if __name__=='__main__':
    (OUT/'seosan_raw').mkdir(parents=True,exist_ok=True)
    data=[]; sources=[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for rows,meta in pool.map(job,[(y,c) for y in range(2017,2027) for c in ('07','08','10','12','21','35','59')]):
            data.extend(rows);sources.append(meta)
    df=pd.DataFrame(data,columns=['station_id','station','observation_date','field','value','raw'])
    df.pivot(index=['station_id','station','observation_date'],columns='field',values='value').to_csv(OUT/'seosan_daily.csv')
    pd.DataFrame(sources).to_csv(OUT/'seosan_manifest.csv',index=False)

