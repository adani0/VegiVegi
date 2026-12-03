"""Backfill monthly aT cabbage origin totals for the four-station weather experiment."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import gzip,hashlib,json,time,threading
import pandas as pd
import numpy as np
import requests,xlrd
from bs4 import BeautifulSoup

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'data/cabbage_origin_weights_history_v01'
CITIES=['홍천군','해남군','평창군','서산시']
sessions=threading.local()
def fetch(job):
    month,code=job
    start=month.strftime('%Y-%m-%d')
    end=min(month+pd.offsets.MonthEnd(0),pd.Timestamp('2026-11-24')).strftime('%Y-%m-%d')
    prefix=OUT/'monthly'/f'{start}_{code}'
    csv=prefix.with_suffix('.csv'); metadata=prefix.with_suffix('.json')
    if metadata.exists() and csv.exists():return
    if not hasattr(sessions,'http'): sessions.http=requests.Session()
    http=sessions.http
    params=dict(startDate=start,endDate=end,whsalCd=code,largeCd='10',midCd='01',downType='marketTradeStatus')
    rawfile=prefix.with_suffix('.xls.gz')
    for attempt in range(5):
        try:
            if rawfile.exists():raw=gzip.decompress(rawfile.read_bytes())
            else:
                res=http.post('https://at.agromarket.kr/domeinfo/list/excel.do',data=params,timeout=(15,60))
                res.raise_for_status();raw=res.content
            book=xlrd.open_workbook(file_contents=raw)
            totals={}; n=0
            for sheet in book.sheets():
                if not sheet.nrows:continue
                assert sheet.row_values(0)[:5]==['일자','부류','품목','품종','출하지'] and sheet.cell_value(0,11)=='물량(kg)'
                for i in range(1,sheet.nrows):
                    r=sheet.row_values(i)
                    if not r[0] and not r[2]:continue
                    date=str(r[0]);assert start.replace('-','')<=date<=end.replace('-','') and r[2]=='배추'
                    v=totals.setdefault(date,[0.]*5);q=float(r[11]);v[-1]+=q;n+=1
                    for k,city in enumerate(CITIES):
                        if city in str(r[4]).split():v[k]+=q;break
            if not n:
                p=http.get('https://at.agromarket.kr/domeinfo/marketTradeStatus.do',params=params,timeout=40);p.raise_for_status()
                dom=BeautifulSoup(p.content,'html.parser'); count=dom.select_one('main .flex_tit .blue_txt')
                assert count and count.get_text(strip=True)=='0' and dom.select_one('#startDate').get('value')==start and dom.select_one('#endDate').get('value')==end
            if not rawfile.exists():rawfile.write_bytes(gzip.compress(raw,compresslevel=1,mtime=0))
            pd.DataFrame.from_dict(totals,orient='index',columns=CITIES+['all_kg']).rename_axis('date').to_csv(csv)
            metadata.write_text(json.dumps(dict(start=start,end=end,market=code,n=n,sha256=hashlib.sha256(raw).hexdigest())),encoding='utf8')
            return
        except Exception as e:
            if attempt==4: raise RuntimeError((start,code)) from e
            time.sleep(1+2*attempt)

def main():
    (OUT/'monthly').mkdir(parents=True,exist_ok=True)
    codes=pd.read_csv(ROOT/'data/historical_auction_2015_2023/epis_market_names.csv',dtype=str).study_code.unique()
    months=pd.date_range('2017-12-01','2026-11-01',freq='MS')
    jobs=[(m,c) for m in months for c in codes]
    print('expected exports',len(jobs),flush=True)
    with ThreadPoolExecutor(max_workers=6) as pool:
        for i,_ in enumerate(pool.map(fetch,jobs),1):
            if i%200==0:print('verified',i,flush=True)
    files=[OUT/'monthly'/f'{m:%Y-%m-%d}_{c}.csv' for m,c in jobs]
    daily=pd.concat(pd.read_csv(f,dtype={'date':str}) for f in files)
    daily['date']=pd.to_datetime(daily.date)
    daily=daily.groupby('date').sum().reindex(pd.date_range(months[0],'2026-11-24'),fill_value=0)
    daily.rename_axis('date').to_csv(OUT/'origin_daily.csv')
    pd.DataFrame([json.loads(f.with_suffix('.json').read_text()) for f in files]).to_csv(OUT/'manifest.csv',index=False)
    print('done',len(daily),flush=True)
if __name__=='__main__':main()

