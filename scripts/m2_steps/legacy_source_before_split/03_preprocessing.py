"""Persist the M1 cleaning, weighted national price, features and purged splits.

No estimators are fitted. Canonical M1 functions are reused with isolated output.
"""
import argparse
import pandas as pd
from workflow_common import ROOT,OUT,stage_dir,write_csv,write_json,write_text,load_legacy

def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    out=stage_dir('03_preprocessing');m=load_legacy();m.OUT=out
    clean,national=m.prepare()
    write_csv(out/'clean_market_panel.csv',clean)
    panels=[];splits=[];manifest={}
    for item in m.old.ITEMS:
        f,groups=m.features(national[national['품목명']==item])
        tr,va,tv,te=m.split(f)
        assert not set(sum(groups.values(),[])) & {'future_price','future_date','future_return','spike_label','future_low_markets','future_low_volume'}
        manifest[item]=groups
        for name,part in [('train',tr),('validation_quarter',va),('train_validation_final',tv),('test',te)]:
            splits.append(dict(item=item,split=name,n=len(part),positive=int(part.spike_label.sum()),
                first_origin=str(part['경매일자'].min().date()),last_origin=str(part['경매일자'].max().date()),
                latest_target=str(part.future_date.max().date())))
        panel=f.copy();panel['item']=item
        panel['in_train']=panel['경매일자'].isin(tr['경매일자'])
        panel['in_validation_quarter']=panel['경매일자'].isin(va['경매일자'])
        panel['in_final_training']=panel['경매일자'].isin(tv['경매일자'])
        panel['in_test']=panel['경매일자'].isin(te['경매일자'])
        panels.append(panel)
    write_csv(out/'feature_panel.csv',pd.concat(panels,ignore_index=True))
    write_csv(out/'split_counts.csv',pd.DataFrame(splits))
    write_json(out/'feature_manifest.json',manifest)
    write_json(out/'preprocessing_protocol.json',dict(
        source='data/processed/target_items_daily_market.csv',reused='scripts/run_m1_ordered.py:prepare/features/split',
        market_price='amount / volume (KRW/kg)',national_price='sum(amount) / sum(volume)',
        exclude='volume<=0 or amount<=0',low_trading='flag; not automatically remove spike days',
        label='seventh subsequent national observed price >= current price * 1.2',
        features='explicit allowlist; past-only seasonal mean; no future fields in X',
        splits='train<=2025-09-30; validation2025Q4; final fit<=2025-12-31; test2026H1; purge label end',
        low_volume_note='p05 flag uses initial fixed training period; not an OOF-specific filter or predictor',
        external_reports='cached OCR/as-of evidence is inventoried in step05; no refetch/rewrite here'))
    counts=pd.read_csv(out/'01_cleaning_counts.csv')
    before=int(counts.before.sum());after=int(counts.after.sum())
    write_text(out/'report.md',f'''# 03 전처리

M1의 정제·가격·피처 정의를 기존 함수 그대로 재사용했다. 모델 학습은 하지 않는다.

- 대상 패널 {before:,}행 → 비양수 물량·금액 제외 후 {after:,}행. 제외 행은 01_excluded_rows.csv.
- 전국가격은 시장 가격의 단순 평균이 아니라 총거래금액/총거래물량.
- 저거래일은 표시만 유지. 급등이라는 이유로 삭제하지 않는다.
- 피처 시차 1/3/7/14, 이동창 3/7/14, 과거 동일 월 평균과의 차이·달력·시장 구성.
- 타깃은 +7관측/+20%. 7달력일과 다르다. 각 분할 경계까지 정답이 확정되지 않는 행은 제외.
- feature_panel.csv에는 재현을 위한 정답·메타데이터도 들어 있다. 모델 X에는 feature_manifest.json의 열만 사용한다.
- 학습·검증·시험 건수는 split_counts.csv, 전처리 규칙은 preprocessing_protocol.json.
- 외생자료의 OCR/품목 분류/가용시점과 수정 전후 실험은 05단계에서 확인한다.
''')
    print(f'03 preprocessing: {before:,} -> {after:,}; {out}',flush=True)

if __name__=='__main__':main()
