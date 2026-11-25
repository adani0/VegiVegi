"""Download primary-source crop reports, production tables and origin weather."""
from pathlib import Path
import sys,json,re,time,hashlib
from urllib.parse import urljoin
from concurrent.futures import ThreadPoolExecutor
import requests
import pandas as pd
from bs4 import BeautifulSoup
ROOT=Path(__file__).resolve().parents[3]
sys.path.append(r'C:\Users\USER\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\Lib\site-packages')
from pypdf import PdfReader
DATA=ROOT/'data/current_session'
ITEMS=['배추','무','양파','대파']
REGIONS={
 'Hongcheon':(37.697,127.889),'Pyeongchang':(37.37,128.39),
 'Haenam':(34.573,126.599),'Jeju':(33.489,126.498),
 'Muan':(34.991,126.481),'Changnyeong':(35.544,128.492),
 'Jindo':(34.486,126.263),'Sinan':(34.827,126.108)}
# Representative growing regions, not observed origin weights of market trades.
MAP={'배추':['Hongcheon','Haenam'],'무':['Hongcheon','Jeju'],
     '양파':['Muan','Changnyeong'],'대파':['Pyeongchang','Jindo','Sinan']}

def get(url,params=None,path=None):
    if path and path.exists():return path.read_bytes()
    for attempt in range(4):
        try:
            r=requests.get(url,params=params,timeout=100);r.raise_for_status()
            if path:path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(r.content)
            return r.content
        except requests.RequestException:
            if attempt==3:raise
            time.sleep(2*(attempt+1))

def paper_sources():
    get('https://www.mafra.go.kr/bbs/home/792/569336/download.do',path=DATA/'regions/mafra_2023_primary_growing_regions.pdf')
    for arxiv in ['2507.19477','2608.23058']:
        p=ROOT/f'references/papers/arxiv_{arxiv}.pdf'
        get(f'https://arxiv.org/pdf/{arxiv}',path=p)
        text='\n\n'.join(page.extract_text() or '' for page in PdfReader(p).pages)
        (ROOT/f'references/text/arxiv_{arxiv}.txt').write_text(text,encoding='utf-8')

def reports():
    records=[]
    for year in [2023,2024,2025,2026]:
        for category,code in [('leaf_root','OVR0000000008'),('seasoning','OVR0000000036')]:
            url=f'https://aglook.krei.re.kr/main/uObserveMonth/{code}?queryType={year}'
            html=get(url,path=DATA/f'krei/index_{category}_{year}.html')
            soup=BeautifulSoup(html,'html.parser')
            for row in soup.select('.table-row'):
                title=row.get_text(' ',strip=True)
                match=re.search(r'(20\d{2})년\s*(\d{1,2})월호',title)
                a=row.select_one('a[href*="ORGTEXT_FILE"]')
                if not match or not a:continue
                y,m=map(int,match.groups())
                if (y,m)>(2026,6):continue
                records.append(dict(category=category,year=y,month=m,url=urljoin(url,a['href']),
                    local_pdf=str(DATA/f'krei/{category}_{y}{m:02d}.pdf')))
    # A document's exact day is parsed from its imprint. If absent, the issue
    # month's final day is used as an explicitly conservative availability proxy.
    def download(rec):
        p=Path(rec['local_pdf']);get(rec['url'],path=p)
        reader=PdfReader(p);pages=[]
        for i,page in enumerate(reader.pages):
            text=page.extract_text() or '';pages.append(text)
            counts={item:len(re.findall(r'(?<![가-힣])'+item+r'(?![가-힣])',text)) for item in ITEMS}
            dominant=max(counts,key=counts.get)
            if counts[dominant]<2:continue
            evidence.append(dict(item=dominant,category=rec['category'],issue=f"{rec['year']}-{rec['month']:02d}",
                page=i+1,text=text,url=rec['url'],document=p.name))
        full='\n\n'.join(pages)
        (p.with_suffix('.txt')).write_text(full,encoding='utf-8')
        # Most KREI PDFs have an imprint such as 발행일 2025년 7월 1일.
        date=None
        patterns=[r'발\s*행\s*일[^\n]{0,10}?(20\d{2})\s*[년.]\s*(\d{1,2})\s*[월.]\s*(\d{1,2})\s*일?',
                  r'(20\d{2})년\s*(\d{1,2})월\s*(\d{1,2})일\s*발행']
        for pattern in patterns:
            found=re.search(pattern,full)
            if found:
                try:date=pd.Timestamp(*map(int,found.groups()));break
                except ValueError:pass
        end=pd.Period(f"{rec['year']}-{rec['month']:02d}",freq='M').end_time.normalize()
        rec['available_date']=str((date if date is not None else end).date())
        rec['availability_basis']='PDF imprint' if date is not None else 'issue month-end proxy'
        rec['bytes']=p.stat().st_size;rec['sha256']=hashlib.sha256(p.read_bytes()).hexdigest()
        print('KREI',p.name,rec['available_date'],flush=True)
        return rec
    evidence=[]
    # Parsing is sequential so evidence records have deterministic ordering.
    unique={r['local_pdf']:r for r in records}
    done=[download(r) for r in unique.values()]
    manifest=pd.DataFrame(done)
    manifest.to_csv(DATA/'krei/documents.csv',index=False,encoding='utf-8-sig')
    ev=pd.DataFrame(evidence).merge(manifest[['local_pdf','available_date','availability_basis']].assign(
        document=lambda d:d.local_pdf.map(lambda p:Path(p).name)).drop(columns='local_pdf'),on='document')
    ev.to_json(DATA/'krei/evidence_pages.jsonl',orient='records',lines=True,force_ascii=False)
    return ev

def production():
    url='https://www.nihhs.go.kr/farmer/statistics/statistics.do?t_cd=0202'
    html=get(url,path=DATA/'production/nihhs_0202.html')
    tables=BeautifulSoup(html,'html.parser').select('table');records=[]
    # Official units: 1,000 ha and 1,000 tonnes; retain units in column names.
    for table_idx,positions in [(0,{'배추':(3,4),'무':(5,6)}),(1,{'양파':(3,4)})]:
        for tr in tables[table_idx].select('tr'):
            cells=[c.get_text(strip=True).replace(',','') for c in tr.select('td,th')]
            if not cells or not re.fullmatch(r'\d{2}',cells[0]):continue
            year=2000+int(cells[0])
            for item,(a,b) in positions.items():
                records.append(dict(item=item,year=year,area_thousand_ha=float(cells[a]),
                    production_thousand_t=float(cells[b]),source=url,
                    available_date=f'{year+2}-01-01',availability_basis='two-year delayed sensitivity assumption; not a verified release date'))
    pd.DataFrame(records).to_csv(DATA/'production/annual_production.csv',index=False,encoding='utf-8-sig')

def weather():
    records=[];forecast=[];errors=[]
    for name,(lat,lon) in REGIONS.items():
        print('WEATHER',name,flush=True)
        params=dict(latitude=lat,longitude=lon,start_date='2023-12-29',end_date='2026-06-30',
            daily='temperature_2m_mean,temperature_2m_max,temperature_2m_min,precipitation_sum,relative_humidity_2m_mean,wind_speed_10m_max,soil_moisture_0_to_7cm_mean',timezone='Asia/Seoul')
        try:
            payload=json.loads(get('https://archive-api.open-meteo.com/v1/archive',params,DATA/f'weather/observed_{name}.json'))
            d=pd.DataFrame(payload['daily']);d['region']=name;d['date']=pd.to_datetime(d.pop('time'))
            for c in d.columns.difference(['region','date']):d[c+'_prev3']=d[c].shift(1).rolling(3,min_periods=3).mean()
            d['rain_prev3_sum']=d.precipitation_sum.shift(1).rolling(3,min_periods=3).sum()
            records.append(d)
        except Exception as exc:errors.append(dict(region=name,kind='observed',error=str(exc)));continue
        # Request fixed lead forecasts, not stitched near-analysis weather.
        hourly=','.join(f'{v}_previous_day{k}' for v in ['precipitation','temperature_2m'] for k in [1,2,3])
        params=dict(latitude=lat,longitude=lon,start_date='2024-01-02',end_date='2026-07-03',hourly=hourly,models='gfs_seamless',timezone='Asia/Seoul')
        try:
            payload=json.loads(get('https://previous-runs-api.open-meteo.com/v1/forecast',params,DATA/f'weather/forecast_{name}.json'))
            h=pd.DataFrame(payload['hourly']);h['valid_time']=pd.to_datetime(h.pop('time'))
            # Keep only 00-17h: fixed-lead issue proxy is no later than origin
            # 17h; allowing six hours of publication/processing lag before 24h.
            h=h[h.valid_time.dt.hour<18].copy()
            for lead in [1,2,3]:
                z=h[['valid_time',f'precipitation_previous_day{lead}',f'temperature_2m_previous_day{lead}']].copy()
                z['origin_date']=(z.valid_time-pd.Timedelta(days=lead)).dt.normalize()
                g=z.groupby('origin_date').agg(**{f'rain_forecast_d{lead}_18h':(f'precipitation_previous_day{lead}',lambda s:s.sum(min_count=18)),
                    f'temp_forecast_d{lead}_18h':(f'temperature_2m_previous_day{lead}','mean')}).reset_index()
                g['region']=name;g['lead']=lead;forecast.append(g)
        except Exception as exc:errors.append(dict(region=name,kind='forecast',error=str(exc)))
    pd.concat(records,ignore_index=True).to_csv(DATA/'weather/region_observed.csv',index=False,encoding='utf-8-sig')
    if forecast:
        f=pd.concat(forecast,ignore_index=True).groupby(['region','origin_date']).first().reset_index()
        f.to_csv(DATA/'weather/region_forecasts.csv',index=False,encoding='utf-8-sig')
    (DATA/'weather/errors.json').write_text(json.dumps(errors,indent=2),encoding='utf-8')
    (DATA/'weather/region_mapping.json').write_text(json.dumps(dict(regions=REGIONS,item_regions=MAP,
        rationale='Representative growing-region proxies supported by KREI monthly reports; equal weights, not traced market origins.',
        forecasts='GFS previous runs lead 1/2/3 days; valid-hour 00-17 aggregated. Fixed-lead inferred availability with six-hour buffer; exact model run timestamps unavailable in this API.'),ensure_ascii=False,indent=2),encoding='utf-8')

def main():
    DATA.mkdir(parents=True,exist_ok=True)
    paper_sources();reports();production()
    from fetch_green_onion_production import append_verified_green_onion
    append_verified_green_onion()
    weather()

if __name__=='__main__':main()


