"""Archive public aT cabbage settlement exports; aggregate signed kg by auction day and origin."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib, time
import requests, xlrd
import pandas as pd

R=Path(__file__).resolve().parents[2]
OUT=R/'data/cabbage_origin_shipments_2026_v01'
SOURCE='https://at.agromarket.kr/domeinfo/list/excel.do'
EVENTS=pd.to_datetime(['2026-07-03','2026-07-24','2026-08-03','2026-08-08','2026-08-26','2026-10-30','2026-11-09','2026-11-13'])
dates=sorted(set().union(*(pd.date_range(d-pd.Timedelta(days=21),d+pd.Timedelta(days=7)) for d in EVENTS)))
chunks=[]
for d in dates:
    if not chunks or d-chunks[-1][-1]!=pd.Timedelta(days=1) or len(chunks[-1])>=28:
        chunks.append([])
    chunks[-1].append(d)

def fetch(job):
    code,dates=job
    a,b=[i.strftime('%Y-%m-%d') for i in (dates[0],dates[-1])]
    path=OUT/'raw'/f'{code}_{a}_{b}.xls'
    params=dict(startDate=a,endDate=b,whsalCd=code,largeCd='10',midCd='01',downType='marketTradeStatus')
    for attempt in range(4):
        try:
            if path.exists(): raw=path.read_bytes()
            else:
                res=requests.post(SOURCE,data=params,timeout=60)
                res.raise_for_status(); raw=res.content
            book=xlrd.open_workbook(file_contents=raw)
            if not any(sheet.nrows for sheet in book.sheets()):
                from bs4 import BeautifulSoup
                page=requests.get('https://at.agromarket.kr/domeinfo/marketTradeStatus.do',params=params,timeout=40)
                page.raise_for_status()
                dom=BeautifulSoup(page.content,'html.parser')
                counter=dom.select_one('main .flex_tit .blue_txt')
                assert counter and counter.get_text(strip=True)=='0',(code,a,b,'unverified empty export',str(counter))
                assert dom.select_one('#startDate').get('value')==a and dom.select_one('#endDate').get('value')==b
            rows=[]
            for s in book.sheets():
                if not s.nrows: continue
                assert s.row_values(0)[:5]==['일자','부류','품목','품종','출하지'] and s.cell_value(0,11)=='물량(kg)'
                for i in range(1,s.nrows):
                    row=s.row_values(i)
                    if not row[0] and not row[2]: continue
                    date=str(row[0])
                    assert a.replace('-','')<=date<=b.replace('-','') and row[2]=='배추',row
                    rows.append((date,code,str(row[4]).strip(),float(row[11]),float(row[12])))
            if not path.exists(): path.write_bytes(raw)
            return rows,dict(market=code,start=a,end=b,rows=len(rows),sha256=hashlib.sha256(raw).hexdigest())
        except Exception:
            if attempt==3: raise
            time.sleep(1+attempt)
if __name__=='__main__':
    (OUT/'raw').mkdir(parents=True,exist_ok=True)
    codes=pd.read_csv(R/'data/historical_auction_2015_2023/epis_market_names.csv',dtype=str).study_code.unique()
    assert len(codes)==32
    rows=[]; logs=[]
    with ThreadPoolExecutor(max_workers=4) as ex:
        for block,log in ex.map(fetch,[(c,chunk) for chunk in chunks for c in codes]):
            rows.extend(block); logs.append(log)
            if len(logs)%16==0: print('downloads',len(logs),'of',len(chunks)*32,flush=True)
    df=pd.DataFrame(rows,columns=['date','market','origin','kg','won'])
    df.groupby(['date','market','origin'],as_index=False)[['kg','won']].sum().to_csv(OUT/'daily_origin_market.csv',index=False)
    pd.DataFrame(logs).to_csv(OUT/'manifest.csv',index=False)
    print(len(df),len(dates),len(logs))


