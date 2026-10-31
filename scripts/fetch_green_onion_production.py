"""Verify and join green-onion-only totals from the original MAFRA PDF."""
from pathlib import Path
import pandas as pd
import re,sys
from fetch_current_session_sources import DATA,get
sys.path.append(r'C:\Users\USER\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\Lib\site-packages')
from pypdf import PdfReader

def append_verified_green_onion():
    url='https://www.mafra.go.kr/bbs/home/798/573394/download.do'
    path=DATA/'production/mafra_2022_full.pdf'
    get(url,path=path)
    matches=[]
    for i,page in enumerate(PdfReader(path).pages):
        text=page.extract_text() or ''
        if not re.search(r'\n대\s+파\s*\n',text):continue
        row=re.search(r'전\s*국\s+([\d,]+)\s+([\d,]+)\s+([\d,]+)',text)
        if row:matches.append((i+1,*[int(x.replace(',','')) for x in row.groups()]))
    assert len(matches)==1
    page,area,yield_kg,production=matches[0]
    assert (area,production)==(10550,324056)
    # Printed in November 2023; use the next month's first day to avoid
    # inventing an exact day of publication from a blank imprint day.
    record=dict(item='대파',year=2022,area_thousand_ha=area/1000,
        production_thousand_t=production/1000,source=url,available_date='2023-12-01',
        availability_basis='2023-Nov printed report; conservative following-month availability; PDF page '+str(page))
    annual=DATA/'production/annual_production.csv'
    d=pd.read_csv(annual);d=d[~((d.item=='대파')&(d.year==2022))]
    pd.concat([d,pd.DataFrame([record])],ignore_index=True).to_csv(annual,index=False,encoding='utf-8-sig')
    pd.DataFrame([dict(**record,pdf_page=page,area_ha=area,yield_kg_per_10a=yield_kg,production_t=production)]).to_csv(
        DATA/'production/verified_green_onion_2022.csv',index=False,encoding='utf-8-sig')
    print('Verified green onion 2022:',area,'ha',production,'tonnes',flush=True)

def main():
    append_verified_green_onion()

if __name__=='__main__':main()
