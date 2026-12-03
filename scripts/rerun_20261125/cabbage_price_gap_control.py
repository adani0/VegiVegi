"""Test the recent-high variable by removing only that column from the linear control."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from cabbage_multiyear_paper_check import kma, base, fno, DATE, KEYS, SIMPLE, block_interval, model_cuts
from core import writejson


def run(out):
    out.mkdir(parents=True,exist_ok=False)
    arms={'without_high':[v for v in SIMPLE if v!='required_from_high'],'with_high':SIMPLE}
    writejson(out/'protocol.json',dict(arms=arms,history='required_from_high uses 28 prior trading observations',
        calibration='previous available year at 10% negative-day FPR',evaluation='2022-2026',target='exact 7d +20%'))
    _,eligible,_,_=base.load(fno.SOURCE,kma.KMA/'national_daily_with_reports_weather_and_kma.csv',base.OFFICIAL)
    parts=[]
    for start in pd.date_range('2021-01-01','2026-10-01',freq='QS'):
        train=eligible[eligible.resolved_at.lt(start)]
        query=eligible[eligible[DATE].ge(start)&eligible[DATE].lt(start+pd.DateOffset(months=3))]
        frame=query[[*KEYS,'resolved_at','run_id','spike_label','required_from_high']].copy()
        for name,cols in arms.items():
            lr=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LogisticRegression(max_iter=1000))
            lr.fit(train[cols],train.spike_label)
            frame[name]=lr.predict_proba(query[cols])[:,1]
        parts.append(frame)
    scored=pd.concat(parts,ignore_index=True)
    np.testing.assert_equal(scored.required_from_high.isna().sum(),0)
    tests,summary=[],[]
    for year in range(2022,2027):
        past=scored[scored[DATE].dt.year.eq(year-1)&scored.resolved_at.lt(pd.Timestamp(year,1,1))]
        test=scored[scored[DATE].dt.year.eq(year)].copy()
        cuts=model_cuts(past,arms)
        for name in arms:
            test['alert_'+name]=test[name].ge(cuts[name][base.CROP])
            summary.append(dict(year=year,threshold=cuts[name][base.CROP],**base.metric(test,name,test[name])))
        tests.append(test)
    test=pd.concat(tests,ignore_index=True)
    test.to_csv(out/'paired_predictions.csv',index=False)
    pd.DataFrame(summary).to_csv(out/'annual_metrics.csv',index=False)
    rates=(test.groupby([test[DATE].dt.year.rename('year'),test.required_from_high.le(0).rename('rebound_sufficient')])
           .spike_label.agg(['size','sum','mean']))
    rates.to_csv(out/'observed_rates.csv')
    print(rates,flush=True)
    interval=block_interval(test,'without_high','with_high')
    writejson(out/'paired_ap.json',interval)
    print(interval,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    run(p.parse_args().out)
