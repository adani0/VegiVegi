"""Compare joint 1-/3-day-cutoff inputs and a fixed equal-weight score ensemble."""
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from paired_origin_weather_release import CROPS, DATE, KEYS, OUT as REF, WEATHER, base, compare, model_cuts, sha
from test_origin_weather_lags import OUT as LAGS

OUT=REF.parent/'four_crop_joint_weather_1_3_v01'
LAG3=LAGS/'lag3'
ID=KEYS+['resolved_at','spike_label','run_id']
NAMES=['fno1','lgb3','fno13','lgb13','split_blend','joint_blend','market_blend']

def score_table(folder, item):
    dates=pd.date_range('2021-01-01','2026-10-01',freq='QS')
    frames=[pd.read_csv(folder/item/f'{date.date()}.csv',parse_dates=[DATE,'resolved_at'],float_precision='round_trip') for date in dates]
    rows=pd.concat(frames,ignore_index=True)
    assert not rows.duplicated(KEYS).any()
    return rows

def run(item):
    one=pd.read_csv(REF/item/'release.csv.gz',float_precision='round_trip')
    three=pd.read_csv(LAG3/item/'release.csv.gz',float_precision='round_trip')
    pd.testing.assert_frame_equal(one[KEYS+['spike20']],three[KEYS+['spike20']])
    extra=three[WEATHER].add_suffix('_lag3')
    folder=OUT/item
    folder.mkdir()
    pd.concat([one,extra],axis=1).to_csv(folder/'release.csv.gz',index=False)
    compare(item,output_dir=OUT,market_reference=REF,weather_fields=WEATHER+list(extra))
    a,b,c=[score_table(location,item) for location in [REF,LAG3,OUT]]
    for new in [b,c]:
        pd.testing.assert_frame_equal(a[ID],new[ID])
    s=a[ID].copy()
    s['fno1']=a.fno_weather
    s['lgb3']=b.lightgbm_weather
    s['fno13']=c.fno_weather
    s['lgb13']=c.lightgbm_weather
    s['split_blend']=(s.fno1+s.lgb3)/2
    s['joint_blend']=(s.fno13+s.lgb13)/2
    s['market_blend']=(a.fno_market+a.lightgbm_market)/2
    summaries=[]; annual=[]; cuts=[]; blocks=[]
    for year in range(2022,2027):
        jan=pd.Timestamp(year,1,1)
        cal=s[s[DATE].dt.year.eq(year-1)&s.resolved_at.lt(jan)]
        test=s[s[DATE].dt.year.eq(year)].copy()
        limits=model_cuts(cal,NAMES)
        for col in NAMES:
            cut=limits[col][item]
            neg=cal.loc[cal.spike_label.eq(0),col]
            assert neg.ge(cut).mean()<=.100000001
            test['alert_'+col]=test[col]>=cut
            cuts.append(dict(item=item,year=year,model=col,cut=cut,cal_negatives=len(neg),cal_false=int(neg.ge(cut).sum())))
            annual.append(dict(item=item,year=year,**base.metric(test,col,test[col])))
        blocks.append(test)
    rows=pd.concat(blocks,ignore_index=True)
    actual=rows.spike_label.eq(1)
    original=set(rows.loc[actual & rows.alert_fno1,'run_id'])
    for col in NAMES:
        hits=set(rows.loc[actual & rows['alert_'+col],'run_id'])
        summaries.append(dict(item=item,**base.metric(rows,col,rows[col]),both_with_fno1=len(original & hits),gained_from_fno1=len(hits-original),lost_from_fno1=len(original-hits)))
    for loc,method,name in [(REF,'fno_weather','fno1'),(LAG3,'lightgbm_weather','lgb3'),(OUT,'fno_weather','fno13'),(OUT,'lightgbm_weather','lgb13')]:
        saved=pd.read_csv(loc/item/'evaluation_predictions.csv',parse_dates=[DATE,'resolved_at'])
        pd.testing.assert_frame_equal(rows[ID],saved[ID])
        np.testing.assert_array_equal(rows['alert_'+name],saved['alert_'+method])
    rows.to_csv(folder/'all_predictions.csv',index=False)
    pd.DataFrame(annual).to_csv(folder/'all_annual.csv',index=False)
    pd.DataFrame(cuts).to_csv(folder/'all_thresholds.csv',index=False)
    return summaries

def main():
    OUT.mkdir(exist_ok=False)
    protocol=dict(reference=json.loads((REF/'protocol.json').read_text()),lag_protocol=sha(LAGS/'protocol.json'),
                  lag_days=[1,3],joint_inputs=36,blend='0.5*FNO score + 0.5*LightGBM score, prior-year cutoff separately for each blend',
                  primary_crop='배추',development='exploratory comparison after reviewing historical single-lag performance')
    (OUT/'protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2))
    with ProcessPoolExecutor(4,mp_context=multiprocessing.get_context('spawn')) as pool:
        result=pd.DataFrame([row for group in pool.map(run,CROPS) for row in group])
    result.to_csv(OUT/'comparison.csv',index=False)
    print(result[['item','rule','actual_episodes','episodes','tp','fp','ap','gained_from_fno1','lost_from_fno1']].to_string(index=False),flush=True)

if __name__=='__main__':main()
