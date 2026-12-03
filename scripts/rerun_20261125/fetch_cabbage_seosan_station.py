from pathlib import Path
import pandas as pd
from add_kma_station_weather import fetch
from fetch_cabbage_origins_2026 import OUT
from bs4 import BeautifulSoup
import gzip
if __name__=='__main__':
    names={129:'서산'}
    folder=OUT/'서산기상원본'
    folder.mkdir(exist_ok=True)
    values=[]; meta=[]
    for code in ('08','10','21','12','35','59'):
        data,source=fetch((129,2026,code),folder,station_names=names)
        dom=BeautifulSoup(gzip.decompress((folder/source['archive']).read_bytes()),'html.parser')
        assert '서산' in dom.select_one('#select-stn option[selected]').get_text(strip=True)
        values.extend(data);meta.append(source)
    df=pd.DataFrame(values,columns=['station_id','station','observation_date','variable','value','raw'])
    df.pivot(index=['station_id','station','observation_date'],columns='variable',values='value').to_csv(OUT/'seosan_station.csv')
    pd.DataFrame(meta).to_csv(OUT/'seosan_manifest.csv',index=False)

