"""Collect official KMA station addresses and daily observations for origin matching."""
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path
import gzip, hashlib, html, json, re, threading, time
import pandas as pd
import requests
from bs4 import BeautifulSoup
from rebuild_four_crop_shipments import OUT, END
URL='https://www.weather.go.kr/w/weather/land/past-obs/obs-by-element.do'
DETAIL='https://data.kma.go.kr/tmeta/stn/selectStnDetail.do'
FIELDS={'07':'temp_mean_c','08':'temp_max_c','10':'temp_min_c','21':'rain_mm','12':'humidity_pct','35':'sunshine_h','59':'cloud_tenths'}
RAW=OUT/'kma_raw'
GEO=OUT/'geography'
local=threading.local()

def request(url,params):
    if not hasattr(local,'http'):
        local.http=requests.Session()
    for attempt in range(5):
        try:
            r=local.http.get(url,params=params,timeout=(10,45))
            r.raise_for_status()
            return r.content
        except requests.RequestException:
            if attempt==4:raise
            time.sleep(2+attempt*2)

def get_site(pair):
    station,name=pair
    path=GEO/f'station_{station}.html.gz'
    if path.exists():data=gzip.decompress(path.read_bytes())
    else:
        data=request(DETAIL,dict(pgmNo=82,isSelectStn='Y',stdStnNo=station))
        path.write_bytes(gzip.compress(data,mtime=0))
    d=BeautifulSoup(data,'html.parser')
    values={}
    for row in d.select('tr'):
        cells=row.select('th,td')
        for k,v in zip(cells[::2],cells[1::2]):
            values[k.get_text(strip=True)]=v.get_text(' ',strip=True)
    coord=values.get('좌표(WGS84)','')
    coords=re.search(r'위도\s*:\s*([\d.]+)\s*경도\s*:\s*([\d.]+)',coord)
    return dict(station_id=station,station=name,address=values.get('새주소',''),old_address=values.get('구주소',''),lat=float(coords[1]) if coords else None,lon=float(coords[2]) if coords else None)

def parse(data,job):
    station,year,code=job
    s=data.decode('utf8')
    for key,v in zip(('stn','yy','obs'),job):
        block=re.search(r'<select\b[^>]*\bid="select-'+key+r'"[^>]*>(.*?)</select>',s,re.S|re.I)
        if not block or not any('selected' in o and re.search(r'value="'+str(v)+'"',o) for o in re.findall(r'<option\b[^>]*>',block[1])):
            raise ValueError(('KMA selection',job,key))
    table=re.search(r'<table\b[^>]*\bid="weather_table"[^>]*>(.+?)</table>',s,re.S)
    body=table[1]
    rows=re.findall(r'<tr[^>]*>(.*?)</tr>',body,re.S)
    headers=[re.sub('<[^>]+>','',t).strip() for t in re.findall(r'<th\b[^>]*>(.*?)</th>',rows[0],re.S)]
    if headers!=['일자',*(f'{i}월' for i in range(1,13))]:raise ValueError(('calendar header',job))
    rows=rows[1:32]
    if len(rows)!=31:raise ValueError(('calendar',job))
    values={}
    for day,row in enumerate(rows,1):
        cells=[html.unescape(re.sub('<[^>]+>','',t)).strip() for t in re.findall(r'<td\b[^>]*>(.*?)</td>',row,re.S)]
        if len(cells)!=13 or cells[0]!=f'{day}일':raise ValueError(('day',job,day))
        for mo,val in enumerate(cells[1:],1):
            if re.fullmatch(r'[+-]?\d+(?:\.\d+)?',val):
                dt=date(year,mo,day)
                if dt<=END:values[str(dt)]=float(val)
    return values

def get_year(args):
    station,year=args
    dest=RAW/f'{station}_{year}.csv.gz'
    manifest=dest.with_suffix('.json')
    if dest.exists() and manifest.exists():return
    data={}
    sources=[]
    for code,field in FIELDS.items():
        path=RAW/f'station_{station}_{year}_{code}.html.gz'
        blob=gzip.decompress(path.read_bytes()) if path.exists() else request(URL,dict(stn=station,yy=year,obs=code))
        vals=parse(blob,(station,year,code))
        if not path.exists():path.write_bytes(gzip.compress(blob,compresslevel=1,mtime=0))
        data[field]=pd.Series(vals,dtype=float)
        sources.append(dict(file=path.name,sha256=hashlib.sha256(blob).hexdigest(),observed=len(vals)))
    df=pd.DataFrame(data).sort_index().rename_axis('day')
    df.to_csv(dest)
    manifest.write_text(json.dumps(sources))

def main():
    GEO.mkdir(exist_ok=True,parents=True)
    RAW.mkdir(exist_ok=True)
    page=request(URL,{})
    soup=BeautifulSoup(page,'html.parser')
    sites=[(int(t['value']),re.sub(r'\((무|유)\)$','',t.get_text(strip=True))) for t in soup.select('#select-stn option') if t.get('value') and '(구)' not in t.get_text()]
    with ThreadPoolExecutor(6) as pool:df=pd.DataFrame(list(pool.map(get_site,sites)))
    # Some individual station pages have no detail record. Use the official bulk coordinates.
    index_file=GEO/'station_directory.html.gz'
    bulk=gzip.decompress(index_file.read_bytes()) if index_file.exists() else request('https://data.kma.go.kr/tmeta/stn/selectStnList.do',{'schListCnt':1500})
    directory=BeautifulSoup(bulk,'html.parser')
    lookup={}
    for row in directory.select('tbody tr'):
        cells=[col.get_text(strip=True) for col in row.select('td')]
        if len(cells)>=4 and cells[0].isdigit() and (int(cells[0]),cells[1]) not in lookup:
            lookup[int(cells[0]),cells[1]]=cells[2:4]
    if len(lookup)<90:raise ValueError('Incomplete official station directory')
    index_file.write_bytes(gzip.compress(bulk,mtime=0))
    for idx,row in df.loc[df.lat.isna()].iterrows():
        loc=lookup.get((row.station_id,row.station))
        if not loc:loc=next((v for (sid,name),v in lookup.items() if sid==row.station_id),None)
        if loc:df.loc[idx,['lat','lon']]=list(map(float,loc))
    df.to_csv(GEO/'stations.csv',index=False)
    print('station addresses',len(df),df.lat.notna().sum(),flush=True)
    # Only request station-years since the first available settlement export.
    import glob
    records=[json.loads(Path(p).read_text()) for p in glob.glob(str(OUT/'raw/*.json'))]
    first=min([int(r['start'][:4]) for r in records if r['rows']]+[2018])
    if not (OUT/'trade_sources.csv').exists():first=2015
    jobs=[(sid,year) for year in range(END.year,first-1,-1) for sid in df.loc[df.lat.notna(),'station_id']]
    with ThreadPoolExecutor(8) as pool:
        for i,_ in enumerate(pool.map(get_year,jobs),1):
            if i%80==0:print('station-years',i,'/',len(jobs),flush=True)
    print('weather complete',len(jobs),flush=True)
if __name__=='__main__':main()
