"""Check four-county aggregation against the previous 126-day extraction and national totals."""
import json
import numpy as np
import pandas as pd
from fetch_cabbage_origin_weight_history import CITIES, ROOT, OUT as DATA
from cabbage_four_origin_weather_fno import OUT, DATE

def run():
    v=pd.read_csv(DATA/'origin_daily.csv',parse_dates=['date']).set_index('date')
    raw=ROOT/'data/cabbage_origin_shipments_2026_v01'
    old=pd.read_csv(raw/'daily_origin_market.csv',dtype={'date':str})
    old['date']=pd.to_datetime(old.date)
    log=pd.read_csv(raw/'manifest.csv')
    windows=set()
    for _,entry in log[['start','end']].drop_duplicates().iterrows():
        windows.update(pd.date_range(entry.start,entry.end))
    ix=pd.DatetimeIndex(sorted(windows))
    other=pd.DataFrame({city:old.loc[old.origin.fillna('').str.split().apply(lambda parts:city in parts)].groupby('date').kg.sum() for city in CITIES})
    other['all_kg']=old.groupby('date').kg.sum()
    delta=(v.loc[ix]-other.reindex(ix).fillna(0)).abs()
    nat=pd.read_csv(ROOT/'data/at_market_rebuilt_exact7_v01/full_panel/national_exact7_with_market_features.csv',usecols=['item',DATE,'거래물량_kg'],parse_dates=[DATE]).query("item=='배추'").set_index(DATE)['거래물량_kg']
    diff=pd.concat([v.all_kg,nat.rename('ref_kg')],axis=1).loc[nat.index.min():min(nat.index.max(),v.index.max())].sort_index()
    diff['relative_diff']=(diff.all_kg-diff.ref_kg)/diff.ref_kg.where(diff.ref_kg>0)
    diff.to_csv(OUT/'national_reconciliation.csv')
    report=dict(overlap_days=len(ix),overlap_max_abs_kg=delta.max().to_dict(),
                eligible_national_days=int(diff.ref_kg.gt(0).sum()),
                missing_volume_on_national_trade=int((diff.ref_kg.gt(0)&diff.all_kg.fillna(0).le(0)).sum()),
                surplus_days=int((diff.ref_kg.isna()&diff.all_kg.gt(0)).sum()),
                median_abs_relative=float(diff.relative_diff.abs().median()),
                p99_abs_relative=float(diff.relative_diff.abs().quantile(.99)),
                max_abs_relative=float(diff.relative_diff.abs().max()),
                negative_7d_count=int(v[CITIES].rolling(7).sum().lt(0).any(axis=1).sum()))
    (OUT/'data_audit.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf8')
    print(report,flush=True)
    # Surplus shows underlying revisions; never convert a missing positive national day into a county zero.
    assert len(ix)==126 and (delta.max()<0.01).all(), 'Previous dated extraction is inconsistent; review revisions before fitting.'
if __name__=='__main__':run()



