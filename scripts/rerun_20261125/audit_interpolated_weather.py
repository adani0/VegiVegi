"""Verify imputation recovery and compare models on the old dates as well."""
import numpy as np
import pandas as pd

from compare_expanded_milestone_models import BASE_CLASSIFIERS, DATE, FULL, OUT as COMPLETE, REGRESSORS, base, c
from run_interpolated_weather_benchmark import FIELDS, INPUTS, OUT

IDS=['item',DATE,'resolved_at','spike_label','run_id','endpoint_price','origin_price']
NON_WEATHER=BASE_CLASSIFIERS+[name for name in REGRESSORS if not name.endswith('_weather')]


def compare():
    comparisons=[]
    verified=[]
    for crop in c.ITEMS:
        raw=pd.read_csv(COMPLETE/f'{crop}_release.csv.gz',float_precision='round_trip')
        filled=pd.read_csv(INPUTS/f'{crop}_release.csv.gz',float_precision='round_trip')
        assert set(raw.columns)==set(filled.columns)
        filled=filled[raw.columns]
        pd.testing.assert_frame_equal(raw.drop(columns=FIELDS),filled.drop(columns=FIELDS),check_exact=True)
        assert np.isfinite(filled[FIELDS]).all().all()
        pd.testing.assert_frame_equal(raw[FIELDS],filled[FIELDS].where(raw[FIELDS].notna()),check_exact=True)
        for horizon in ['calendar7','observations7']:
            name=f'{crop}_{horizon}'
            before=pd.read_csv(COMPLETE/f'{name}_common_evaluation.csv.gz',float_precision='round_trip')
            after=pd.read_csv(OUT/f'{name}_common_evaluation.csv.gz',float_precision='round_trip')
            available=pd.read_csv(FULL/f'{name}_common_evaluation.csv.gz',float_precision='round_trip')
            pd.testing.assert_frame_equal(after[IDS],available[IDS],check_exact=True)
            shared=after.set_index(DATE,drop=False).loc[before[DATE]].reset_index(drop=True)
            pd.testing.assert_frame_equal(before[IDS],shared[IDS],check_exact=True)
            # All models learned on the enlarged history again. Price-only scores
            # must be the same as the prior run with every trade-eligible origin.
            for model in NON_WEATHER:
                np.testing.assert_allclose(after[model+'_score'],available[model+'_score'],rtol=1e-6,atol=1e-7)
                if model in REGRESSORS:
                    np.testing.assert_allclose(after[model+'_price'],available[model+'_price'],rtol=1e-6,atol=1e-6)
            verified.append(dict(item=crop,horizon=horizon,raw_trade_days=len(raw),
                daily_weather_cells_filled=int(raw[FIELDS].isna().sum().sum()),old_eval_days=len(before),
                new_eval_days=len(after),recovered_eval_days=len(after)-len(before),common_days=len(shared)))
            for model in ['Persistence','LogisticRegression','FNO_market','FNO_weather',
                          'LightGBM_quantile_market','LightGBM_quantile_weather','Blend_market','Blend_weather']:
                for version, frame in [('complete_case',before),('interpolated_same_dates',shared),
                                       ('original_missing_all_dates',available),('interpolated_all_dates',after)]:
                    metric=base.metric(frame,model,frame[model+'_score'])
                    if model in REGRESSORS:
                        err=frame[model+'_price']-frame.endpoint_price
                        metric.update(mae=err.abs().mean(),rmse=np.sqrt((err**2).mean()))
                    comparisons.append(dict(item=crop,horizon=horizon,version=version,**metric))
    pd.DataFrame(comparisons).to_csv(OUT/'comparison_with_complete_cases.csv',index=False)
    pd.DataFrame(verified).to_csv(OUT/'recovered_eval_days.csv',index=False)


if __name__=='__main__':
    compare()
