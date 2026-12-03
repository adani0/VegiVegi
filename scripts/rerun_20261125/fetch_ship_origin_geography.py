"""Recover the public geographic input files used by the origin-weather release."""
import gzip, hashlib, io, json, zipfile
import requests
from rebuild_four_crop_shipments import OUT
GEO=OUT/'geography'
GRID_URL='https://data.kma.go.kr/download/download.do'
NEW_URL='https://www.data.go.kr/cmm/cmm/fileDownload.do'
HISTORIC_URL='https://raw.githubusercontent.com/southkorea/southkorea-maps/master/kostat/2013/json/skorea_municipalities_geo_simple.json'

def main():
    GEO.mkdir(parents=True,exist_ok=True)
    sources=[]
    for name,url,method,params in [
        ('kma_grid.xlsx',GRID_URL,'post',dict(fileGrupNo='11586',fileNo='5960',chkFileName='기상청41_단기예보 조회서비스_오픈API활용가이드_최종 (2).zip')),
        ('kma_grid_202610.xlsx',NEW_URL,'get',dict(atchFileId='FILE_000000007732424',fileDetailSn='1',fileSn='1'))]:
        path=GEO/name
        if not path.exists():
            r=requests.post(url,data=params,timeout=45) if method=='post' else requests.get(url,params=params,timeout=45)
            r.raise_for_status()
            with zipfile.ZipFile(io.BytesIO(r.content)) as z:
                files=[f for f in z.namelist() if f.lower().endswith('.xlsx')]
                if len(files)!=1:raise ValueError(files)
                path.write_bytes(z.read(files[0]))
        sources.append(dict(file=name,url=url,params=params,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    path=GEO/'kostat_municipalities_2013.json.gz'
    if not path.exists():
        r=requests.get(HISTORIC_URL,timeout=45)
        r.raise_for_status()
        if r.json().get('type')!='FeatureCollection':raise ValueError('Invalid historic municipality layer')
        path.write_bytes(gzip.compress(r.content,mtime=0))
    sources.append(dict(file=path.name,url=HISTORIC_URL,uncompressed_sha256=hashlib.sha256(gzip.decompress(path.read_bytes())).hexdigest()))
    (GEO/'sources.json').write_text(json.dumps(sources,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
