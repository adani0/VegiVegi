"""Step 01: inspect retained sources and the already aggregated market-item panel."""
from pathlib import Path
import hashlib,json
import pandas as pd
from workflow_common import ROOT,stage_dir,write_csv,write_json,write_text,copy_artifact

KEY=['경매일자','도매시장코드','품목명']
PANEL=ROOT/'data/processed/target_items_daily_market.csv'

def sha256(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def main(argv=None):
    out=stage_dir('01_data_check')
    manifest_path=ROOT/'data_manifest.csv'
    manifest=pd.read_csv(manifest_path)
    declared=set(manifest.logical_name)
    inventory=[];heads=[]
    for path in sorted((ROOT/'data/raw').rglob('*')):
        if not path.is_file() or path.suffix.lower() not in {'.csv','.zip'}:continue
        role=('declared_original' if path.name in declared else
              'extracted_current_zip_csv' if path.parent.name=='wholesale_transactions' else
              'retained_alternative_snapshot_not_selected')
        row=dict(path=str(path.relative_to(ROOT)),role=role,bytes=path.stat().st_size,sha256=sha256(path))
        if path.suffix.lower()=='.csv':
            encoding='cp949' if path.parent.name=='wholesale_transactions' else 'utf-8-sig'
            head=pd.read_csv(path,nrows=5,encoding=encoding)
            row.update(encoding=encoding,columns=' | '.join(head.columns))
            heads.append(dict(path=row['path'],role=role,columns=head.columns.tolist(),head=head.to_dict('records')))
        inventory.append(row)
    write_csv(out/'source_inventory.csv',pd.DataFrame(inventory))
    write_json(out/'original_file_heads.json',heads)
    copy_artifact(manifest_path,out/'source_manifest.csv')
    original_verified=[]
    for r in manifest.itertuples():
        path=ROOT/'data/raw'/r.logical_name
        observed=next((x for x in inventory if x['path']==str(path.relative_to(ROOT))),None)
        ok=bool(observed and observed['sha256'].lower()==str(r.sha256).lower() and observed['bytes']==int(r.size_bytes))
        original_verified.append(dict(logical_name=r.logical_name,manifest_hash_and_size_match=ok))
        if not ok:raise ValueError(f'Original file differs from manifest: {r.logical_name}')
    d=pd.read_csv(PANEL,parse_dates=['경매일자'])
    schema=pd.DataFrame([dict(column=c,dtype=str(d[c].dtype),missing=int(d[c].isna().sum()),
        unique_values=int(d[c].nunique(dropna=True))) for c in d])
    write_csv(out/'panel_schema.csv',schema);write_csv(out/'panel_head.csv',d.head(10))
    summary=d.groupby('품목명').agg(rows=('품목명','size'),markets=('도매시장코드','nunique'),
        observed_dates=('경매일자','nunique'),date_min=('경매일자','min'),date_max=('경매일자','max')).reset_index()
    write_csv(out/'item_coverage.csv',summary)
    checks=dict(input=str(PANEL.relative_to(ROOT)),bytes=PANEL.stat().st_size,sha256=sha256(PANEL),
        panel_rows=len(d),panel_columns=len(d.columns),markets=int(d['도매시장코드'].nunique()),
        date_min=str(d['경매일자'].min().date()),date_max=str(d['경매일자'].max().date()),
        duplicate_key_rows=int(d.duplicated(KEY,keep=False).sum()),key=KEY,
        nonpositive_volume_rows=int(d['거래물량_kg'].le(0).sum()),
        nonpositive_amount_rows=int(d['거래금액_원'].le(0).sum()),source_manifest_verification=original_verified,
        row_meaning='One observed date x wholesale market x target commodity; quantities and amounts have already been aggregated by inspect_wholesale.py. This is not an individual auction transaction.')
    write_json(out/'data_check.json',checks)
    previous=ROOT/'data/processed/inspection_report.json'
    if previous.exists():copy_artifact(previous,out/'previous_full_source_inspection.json')
    lines=['# 01 데이터 확인','',
        '원본 파일과 분석용 집계 패널을 구분해 확인한다. 이 단계는 내려받기·행 삭제·모델 학습을 실행하지 않는다.','',
        f'- 분석용 패널: {len(d):,}행, {len(d.columns)}열, {checks["markets"]}개 시장.',
        f'- 기간: {checks["date_min"]}~{checks["date_max"]}.',
        '- 패널 한 행: 날짜×시장×품목의 거래물량·거래금액 합계와 계산 가격. 개별 낙찰 건이 아니다.',
        f'- 중복 키 행: {checks["duplicate_key_rows"]}. 결측은 panel_schema.csv에서 열별로 확인한다.',
        '- 원본 ZIP/과거 CSV의 크기·해시는 보존된 data_manifest.csv와 실제 파일을 대조했다.',
        '- source_inventory.csv는 선택한 원본·ZIP에서 푼 CSV·사용하지 않은 대체 스냅샷을 구분한다. 서로 중복되는 버전을 모두 합산하지 않는다.',
        '- original_file_heads.json은 원본별 열과 표본이고, panel_head.csv는 이미 집계된 분석 패널의 표본이다.',
        '- 전체 원자료 규모는 previous_full_source_inspection.json의 이전 통합 검사 결과이며, 이번 단계의 패널 행수와 구분한다.',
        '- 출처·사용조건은 보존된 manifest를 함께 제공한다. 사이트의 현재 접근 상태를 새로 검증한 결과는 아니다.',
        '- 다음 02단계는 문제를 발견하는 기술적 EDA, 03단계는 처리 기준을 적용하고 정제 자료를 저장하는 단계다.','']
    write_text(out/'README.md','\n'.join(lines))
    print(f'01 data check: {len(d):,} panel rows -> {out}',flush=True)

if __name__=='__main__':main()
