"""Clean observed market rows and aggregate national prices; no features/labels."""
import argparse
import pandas as pd
from workflow_common import ROOT,stage_dir,write_csv,write_json,write_text

def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    out=stage_dir('03_cleaning')
    raw=pd.read_csv(ROOT/'data/processed/target_items_daily_market.csv',parse_dates=['경매일자'])
    keys=['경매일자','품목명','도매시장코드']
    if raw.duplicated(keys).any():raise ValueError('Duplicate observed market keys; resolve source duplication first')
    valid=raw['거래물량_kg'].gt(0)&raw['거래금액_원'].gt(0)
    clean=raw[valid].copy().sort_values(['품목명','도매시장코드','경매일자'])
    clean['가격_원kg']=clean['거래금액_원']/clean['거래물량_kg']
    national=clean.groupby(['품목명','경매일자'],as_index=False).agg(
        거래물량_kg=('거래물량_kg','sum'),거래금액_원=('거래금액_원','sum'),참여시장수=('도매시장코드','nunique'))
    national['가격_원kg']=national['거래금액_원']/national['거래물량_kg']
    counts=[]
    for item,g in raw.groupby('품목명'):
        c=clean[clean['품목명']==item]
        counts.append(dict(item=item,before=len(g),after=len(c),excluded=len(g)-len(c),
            missing_cells=int(g.isna().sum().sum()),markets=c['도매시장코드'].nunique(),national_observed_dates=c['경매일자'].nunique()))
    write_csv(out/'clean_market_panel.csv',clean);write_csv(out/'01_excluded_rows.csv',raw[~valid])
    write_csv(out/'01_cleaning_counts.csv',pd.DataFrame(counts));write_csv(out/'01_national_daily.csv',national)
    write_json(out/'cleaning_protocol.json',dict(input='data/processed/target_items_daily_market.csv',
        rule='exclude volume<=0 or amount<=0',row='date x market x commodity aggregate',
        national_price='sum(amount)/sum(volume)',features_generated=False,targets_generated=False,
        estimator_fit=False,low_trading='not deleted; marking/sensitivity belongs to feature/experiment steps'))
    write_text(out/'report.md',f'''# 03 정제

- 원본 집계 패널 {len(raw):,}행 → 정제 {len(clean):,}행; 제외 {int((~valid).sum())}행.
- 날짜×시장×품목 중복을 확인하고 물량/금액이 0 이하인 행만 제외한다.
- 전국가격은 금액 합계/물량 합계다. 가격 단순 평균으로 대체하지 않는다.
- 이 파일은 시차·이동통계·정답·시간분할·표준화·모델 학습을 수행하지 않는다.
- clean_market_panel.csv와 01_national_daily.csv를 04 피처·정답 생성으로 전달한다.
''')
    print('03 cleaning',len(raw),'->',len(clean),flush=True)

if __name__=='__main__':main()
