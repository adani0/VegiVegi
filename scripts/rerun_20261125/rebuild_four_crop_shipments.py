"""Download aT monthly crop exports, keep signed settlement lines and original origin labels."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
from datetime import date
import calendar, gzip, hashlib, json, threading, time
import numpy as np
import pandas as pd
import requests
import xlrd
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'data/at_four_crop_origin_weather_v01'
EXCEL = 'https://at.agromarket.kr/domeinfo/list/excel.do'
PAGE = 'https://at.agromarket.kr/domeinfo/marketTradeStatus.do'
CROPS = {'배추':('10','01'), '무':('11','01'), '양파':('12','01'), '대파':('12','02')}
END = date(2026,12,1)
local = threading.local()

def get_export(job):
    start,end,item = job
    large,mid = CROPS[item]
    prefix = OUT/'raw'/f'{start}_{end}_{large}{mid}'
    meta = prefix.with_suffix('.json')
    if meta.exists():
        return json.loads(meta.read_text())
    if not hasattr(local,'http'):
        local.http = requests.Session()
    params = dict(startDate=str(start),endDate=str(end),whsalCd='',largeCd=large,midCd=mid,downType='marketTradeStatus')
    for retry in range(5):
        try:
            path = prefix.with_suffix('.xls.gz')
            if path.exists():
                raw = gzip.decompress(path.read_bytes())
            else:
                res = local.http.post(EXCEL,data=params,timeout=(15,120))
                res.raise_for_status()
                raw = res.content
            book = xlrd.open_workbook(file_contents=raw)
            groups = defaultdict(lambda:[0.,0.,0])
            n = 0
            for sheet in book.sheets():
                if not sheet.nrows:
                    continue
                if sheet.nrows>=65000:
                    raise ValueError('Export approaches XLS row limit')
                if sheet.row_values(0)[0:5]!=['일자','부류','품목','품종','출하지'] or sheet.row_values(0)[11:13]!=['물량(kg)','금액(원)']:
                    raise ValueError('Unexpected export columns')
                for i in range(1,sheet.nrows):
                    r = sheet.row_values(i)
                    if not r[0] and not r[2]:
                        continue
                    day = str(r[0])
                    if not start.strftime('%Y%m%d')<=day<=end.strftime('%Y%m%d') or r[2]!=item:
                        raise ValueError('Unexpected date or crop')
                    key = day,item,str(r[7]).strip(),str(r[4]).strip()
                    rec = groups[key]
                    rec[0] += float(r[11])
                    rec[1] += float(r[12])
                    rec[2] += 1
                    n += 1
            if not n:
                check = local.http.get(PAGE,params=params,timeout=45)
                check.raise_for_status()
                dom = BeautifulSoup(check.content,'html.parser')
                count = dom.select_one('main .flex_tit .blue_txt')
                if not count or count.get_text(strip=True)!='0' or dom.select_one('#startDate')['value']!=str(start) or dom.select_one('#endDate')['value']!=str(end):
                    raise ValueError('Empty workbook not confirmed')
            if not path.exists():
                tmp = path.with_suffix('.tmp')
                tmp.write_bytes(gzip.compress(raw,compresslevel=1,mtime=0))
                tmp.replace(path)
            frame=pd.DataFrame([(*k,*v) for k,v in groups.items()],columns=['day','item','market','origin','kg','won','lines'])
            frame.to_csv(prefix.with_suffix('.csv.gz'),index=False)
            record=dict(start=str(start),end=str(end),item=item,rows=n,groups=len(groups),sha256=hashlib.sha256(raw).hexdigest(),archive=path.name)
            meta.write_text(json.dumps(record,ensure_ascii=False))
            return record
        except Exception as err:
            if retry==4:raise RuntimeError(job) from err
            time.sleep(1+retry*2)

def main():
    (OUT/'raw').mkdir(parents=True,exist_ok=True)
    # Recent study interval first; original historical requests started in 2015.
    starts=list(pd.date_range('2015-01-01',END,freq='MS').date)[::-1]
    jobs=[(m,min(END,date(m.year,m.month,calendar.monthrange(m.year,m.month)[1])),crop) for m in starts for crop in CROPS]
    records=[]
    with ThreadPoolExecutor(5) as pool:
        for record in pool.map(get_export,jobs):
            records.append(record)
            if len(records)%24==0:print('verified exports',len(records),'/',len(jobs),flush=True)
    pd.DataFrame(records).to_csv(OUT/'trade_sources.csv',index=False)
    print('complete',len(records),sum(i['rows'] for i in records),flush=True)
if __name__=='__main__':main()
