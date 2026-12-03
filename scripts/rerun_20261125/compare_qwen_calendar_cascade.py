"""Check whether Qwen detects or improves observed 7-day price-spike episodes."""
from itertools import permutations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from compare_calendar_cascade_pairs import ORIGINAL, calibrated_alerts, metrics
from evaluate_calendar_cascade import DATE, OUT as BASELINE, TARGET, c
from run_interpolated_weather_benchmark import OUT as PRICE_BENCHMARK

QWEN=PRICE_BENCHMARK/'qwen'
OUT=BASELINE.parent/'calendar7_qwen_cascade_v01'
MODELS=['FNO','LightGBM','Qwen']
PAIRS=list(permutations(MODELS,2))


def qwen_observed_scores():
    score=pd.read_json(QWEN/'predictions.jsonl',lines=True)
    score=score.loc[score.kind.eq('spike'),['id','score']].rename(columns={'score':'Qwen_score'})
    fields=['id','item',DATE,'resolved_at','horizon','endpoint_price','origin_price','spike_label']
    # Include the last exact 7-day observed target even when it had no 7-observation counterpart.
    origin=pd.read_csv(QWEN/'reference.csv.gz',usecols=fields,parse_dates=[DATE,'resolved_at'],float_precision='round_trip')
    origin=origin.loc[origin.horizon.eq('calendar7')].copy()
    origin['target_date']=origin[DATE]+pd.Timedelta(days=7)
    joined=origin.merge(score,on='id',validate='one_to_one')
    assert len(joined)==len(origin) and np.isfinite(joined.Qwen_score).all()
    return joined


def evaluate(item,qwen_scores):
    archived=pd.read_csv(BASELINE/f'{item}_scores.csv.gz',parse_dates=[DATE,'target_date','resolved_at'],float_precision='round_trip')
    observed=archived.loc[archived.target_price_source.eq('observed')]
    keys=['item',DATE,'target_date','resolved_at','spike_label']
    qwen=qwen_scores.loc[qwen_scores.item.eq(item),keys+['endpoint_price','origin_price','Qwen_score']]
    matched=observed.merge(qwen,on=keys,how='left',validate='one_to_one',suffixes=('','_qwen'))
    assert len(matched)==len(qwen)==len(observed) and matched.Qwen_score.notna().all()
    np.testing.assert_allclose(matched.origin_price,matched.origin_price_qwen,atol=1e-8,rtol=0)
    np.testing.assert_allclose(matched[TARGET],matched.endpoint_price,atol=1e-8,rtol=0)
    periods=[]
    flags=[]
    cut_log=[]
    for year in range(2022,2027):
        january=pd.Timestamp(year,1,1)
        past=matched.loc[matched[DATE].dt.year.eq(year-1)&matched.resolved_at.lt(january)]
        test=matched.loc[matched[DATE].dt.year.eq(year)]
        alerts,cuts=calibrated_alerts(past,test,models=MODELS,pairs=PAIRS)
        periods.append(test)
        flags.append(alerts)
        cut_log.extend(dict(item=item,year=year,**cut) for cut in cuts)
    final=pd.concat(periods)
    alerts=pd.concat(flags)
    base=pd.read_csv(BASELINE/f'{item}_evaluation.csv.gz',parse_dates=[DATE])
    np.testing.assert_array_equal(final[DATE],base[DATE])
    np.testing.assert_array_equal(alerts[ORIGINAL],base.alert_two_stage)
    np.testing.assert_array_equal(alerts.FNO,base.alert_FNO)
    np.testing.assert_array_equal(alerts.LightGBM,base.alert_LightGBM)
    table=[]
    for year,data in [('all',final),*final.groupby(final[DATE].dt.year)]:
        for row in metrics(data,alerts.loc[data.index]):
            model=row['model']
            if model in MODELS:
                row['ap']=average_precision_score(data.spike_label,data[model+'_score'])
            table.append(dict(item=item,year=year,**row))
    pd.concat([final,alerts.add_prefix('alert_')],axis=1).to_csv(OUT/f'{item}_evaluation.csv.gz',index=False)
    pd.DataFrame(cut_log).to_csv(OUT/f'{item}_thresholds.csv',index=False)
    return table


def main():
    OUT.mkdir(exist_ok=False)
    c.writejson(OUT/'protocol.json',dict(original=c.sha(BASELINE/'protocol.json'),qwen_protocol=c.sha(QWEN/'protocol.json'),
        target='actual 20% rise exactly 7 calendar days after issue; same measured dates and episode IDs as original',
        qwen='reuse fixed Qwen2.5-3B-Instruct Yes-No logit scores, checked by item, issue date, target date, observed prices and labels',
        thresholds='same annual prior-year negative-day 10% cap, and cap 20% for first stage; no test-based selection',
        comparisons='standalone models and both directions of each two-model cascade'))
    scores=qwen_observed_scores()
    summary=pd.DataFrame([row for item in c.ITEMS for row in evaluate(item,scores)])
    summary.to_csv(OUT/'metrics.csv',index=False)
    columns=['item','model','actual_episodes','episodes','tp','fp','total_alerts','precision','ap','kept_original']
    print(summary.loc[summary.year.eq('all'),columns].round(4).to_string(index=False),flush=True)


if __name__=='__main__':
    main()
