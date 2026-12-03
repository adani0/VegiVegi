"""Summarize paired price changes and verify matching benchmark rows."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from compare_expanded_milestone_models import BASE_CLASSIFIERS, OUT as DEFAULT_OUT, REGRESSORS, DATE, WEATHER, c, base, model_cuts
from evaluate_origin_weather_price import difference_interval

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--out',type=Path,default=DEFAULT_OUT)
parser.add_argument('--inputs',type=Path)
args=parser.parse_args()
OUT=args.out
INPUTS=args.inputs or OUT

rows=[]
checks=[]
threshold_checks=[]
sensitivity=[]
all_resolved=[]
coverage=[]
for item in c.ITEMS:
    release=pd.read_csv(INPUTS/f'{item}_release.csv.gz',parse_dates=[DATE])
    for name,fields in [('lag1',WEATHER),('lag3',[col+'_lag3' for col in WEATHER])]:
        for year, block in [('all',release),*release.groupby(release[DATE].dt.year)]:
            available=block[fields].notna()
            coverage.append(dict(item=item,lag=name,year=year,n=len(block),any_weather=int(available.any(axis=1).sum()),
                                 all_18_weather=int(available.all(axis=1).sum())))
    shared=None
    for horizon in ['calendar7','observations7']:
        predictions=pd.read_csv(OUT/f'{item}_{horizon}_common_evaluation.csv.gz',parse_dates=[DATE,'resolved_at'])
        assert not predictions.duplicated(DATE).any()
        if shared is None:
            shared=predictions[DATE]
        else:
            pd.testing.assert_series_equal(shared,predictions[DATE])
        observed=predictions.endpoint_price
        np.testing.assert_array_equal(predictions.spike_label,observed.ge(1.20*predictions.origin_price))
        for rate in [.10,.15,.20]:
            label=observed.ge((1+rate)*predictions.origin_price)
            for model in REGRESSORS:
                if model=='Persistence':
                    continue
                ranking=predictions[model+'_price']/predictions.origin_price-1
                sensitivity.append(dict(item=item,horizon=horizon,threshold=rate,n=len(label),positives=int(label.sum()),
                                        model=model,ap_predicted_return=average_precision_score(label,ranking)))
        checks.append(dict(item=item,horizon=horizon,n=len(predictions),positives=int(predictions.spike_label.sum()),
                           first_date=predictions[DATE].min(),last_date=predictions[DATE].max()))
        for before,after in [('Persistence',x) for x in REGRESSORS if x!='Persistence'] + [('Blend_market','Blend_weather')]:
            one=np.abs(observed-predictions[before+'_price'])
            two=np.abs(observed-predictions[after+'_price'])
            stat=difference_interval(predictions,two-one,'mae')
            rows.append(dict(item=item,horizon=horizon,before=before,after=after,**stat))
        full = pd.read_csv(OUT/f'{item}_{horizon}_scores.csv.gz',parse_dates=[DATE,'resolved_at'])
        for name in BASE_CLASSIFIERS+REGRESSORS:
            assert predictions[name+'_score'].notna().all()
            blocks=[]
            all_blocks=[]
            for year,group in predictions.groupby(predictions[DATE].dt.year):
                cutoff=pd.Timestamp(year,1,1)
                history=full.loc[full[DATE].dt.year.eq(year-1)&full.resolved_at.lt(cutoff)]
                opt=c.threshold(history.spike_label,history[name+'_score'])
                blocks.append(group.assign(alert_checked=group[name+'_score'].ge(opt)))
                cap=model_cuts(history.rename(columns={name+'_score':name}),[name])[name][item]
                dates=full.loc[full[DATE].dt.year.eq(year)]
                all_blocks.append(dates.assign(alert_checked=dates[name+'_score'].ge(cap)))
            complete=pd.concat(all_blocks)
            measure=base.metric(complete,'checked',complete[name+'_score'])
            if name in REGRESSORS:
                errors=complete[name+'_price']-complete.endpoint_price
                measure.update(mae=np.abs(errors).mean(),rmse=np.sqrt(np.mean(errors**2)))
            all_resolved.append(dict(item=item,horizon=horizon,model=name,**measure))
            output=pd.concat(blocks)
            stat=base.metric(output,'checked',output[name+'_score'])
            threshold_checks.append(dict(item=item,horizon=horizon,model=name,ap=stat['ap'],episodes=stat['episodes'],
                                         tp=stat['tp'],fp=stat['fp'],f1=2*stat['tp']/(stat['total_alerts']+stat['actual_days'])))
pd.DataFrame(checks).to_csv(OUT/'matched_date_audit.csv',index=False)
pd.DataFrame(rows).to_csv(OUT/'paired_price_changes.csv',index=False)
table=pd.read_csv(OUT/'annual_and_total.csv')
table['f1']=2*table.tp/(table.actual_days+table.total_alerts)
table.to_csv(OUT/'annual_and_total.csv',index=False)
pd.DataFrame(threshold_checks).to_csv(OUT/'prior_year_F1_rule.csv',index=False)
pd.DataFrame(sensitivity).to_csv(OUT/'price_forecast_spike_threshold_sensitivity.csv',index=False)
pd.DataFrame(all_resolved).to_csv(OUT/'all_resolved_date_metrics.csv',index=False)
pd.DataFrame(coverage).to_csv(OUT/'weather_input_coverage.csv',index=False)
