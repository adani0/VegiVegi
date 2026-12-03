"""Forecast one 7-calendar-day target using interpolation on non-trading target dates."""
import itertools
from concurrent.futures import ProcessPoolExecutor
import multiprocessing

import numpy as np
import pandas as pd
import torch
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from compare_expanded_milestone_models import DATE, KEYS, PRICE, WEATHER, base, c, fno, lgb, prepare
from evaluate_origin_weather_price import difference_interval
from run_interpolated_weather_benchmark import INPUTS, OUT as PREVIOUS

OUT=PREVIOUS.parent/'calendar7_interpolated_price_error_v01'
TARGET='target_price'
VALIDATION_END=pd.Timestamp('2022-01-01')
MODELS=['Persistence','Ridge','STL_Ridge','FNO','LightGBM']
PAST_PRICE=['ret1','ret3','ret7','ret14','weekly_mad','price_acceleration','price_above_median','recent_range',
            'month_sin','month_cos','dow_sin','dow_cos','days_since_trade']


def calendar_targets(raw):
    """Build targets and record the date when the final bracketing trade is observed."""
    days=raw.index
    prices=raw[PRICE]
    calendar=pd.date_range(days.min(),days.max(),freq='D')
    traded=prices.reindex(calendar)
    known_dates=pd.Series(calendar,index=calendar).where(traded.notna())
    return pd.DataFrame({TARGET:traded.interpolate(method='time',limit_area='inside'),
                         'actual_trade_price':traded,
                         'target_price_source':np.where(traded.notna(),'observed','interpolated'),
                         'previous_trade_date':known_dates.ffill(),
                         'next_trade_date':known_dates.bfill(),
                         'resolved_at':known_dates.bfill()},index=calendar)


def forecast(item):
    torch.set_num_threads(1)
    raw=pd.read_csv(INPUTS/f'{item}_release.csv.gz',parse_dates=[DATE],float_precision='round_trip').set_index(DATE,drop=False)
    calendar=calendar_targets(raw)
    stl=pd.read_csv(INPUTS/f'{item}_stl.csv',parse_dates=[DATE])
    rows, _, fno_inputs, stl_inputs=prepare(item,raw,stl,inputs=INPUTS)
    rows['target_date']=rows[DATE]+pd.Timedelta(days=7)
    rows=rows.drop(columns=['resolved_at']).merge(calendar,left_on='target_date',right_index=True,how='inner',validate='one_to_one')
    assert rows[TARGET].notna().all() and rows.resolved_at.ge(rows.target_date).all()
    known=rows.target_price_source.eq('observed')
    np.testing.assert_allclose(rows.loc[known,TARGET],rows.loc[known,'endpoint_price'],rtol=1e-12)
    assert rows.loc[~known,'actual_trade_price'].isna().all()
    rows['y_current']=np.log(rows[TARGET]/rows.origin_price)
    rows['y_high']=np.log(rows[TARGET]/rows.prior_high)
    rows=rows.loc[rows.prior_high.notna()].copy()
    assert np.isfinite(rows[['y_current','y_high']]).all().all()
    out=[]
    audit=[]
    lgb_fields=list(lgb.FEATURES)+[f'{field}_lag3' for field in WEATHER]
    median=np.flatnonzero(np.isclose(fno.QUANTILES,.5)).item()
    for start in pd.date_range('2021-01-01','2026-10-01',freq='QS'):
        fit=rows.loc[rows.resolved_at.lt(start)]
        query=rows.loc[rows[DATE].ge(start)&rows[DATE].lt(start+pd.DateOffset(months=3))]
        assert fit.resolved_at.max()<query[DATE].min()
        cols=KEYS+['origin_price','target_date',TARGET,'actual_trade_price','target_price_source',
                   'previous_trade_date','next_trade_date','resolved_at']
        result=query[cols].copy()
        result['Persistence']=result.origin_price
        a,b=fno.normalized(fno_inputs,fit.feature_index,query.feature_index)
        _,fno_quantiles=fno.fit(a,b,fit.y_current.to_numpy(),query.current_cut.to_numpy(),'quantile',return_quantiles=True)
        _,lgb_quantiles=base.fit_lgb(fit,query,lgb_fields,return_quantiles=True)
        result['FNO']=query.origin_price.to_numpy()*np.exp(fno_quantiles[:,median])
        result['LightGBM']=query.prior_high.to_numpy()*np.exp(lgb_quantiles[:,median])
        for name,a,b in [('Ridge',fit[PAST_PRICE],query[PAST_PRICE]),
                         ('STL_Ridge',stl_inputs[fit.feature_index],stl_inputs[query.feature_index])]:
            model=make_pipeline(SimpleImputer(strategy='median',add_indicator=True),StandardScaler(),Ridge(alpha=10))
            result[name]=query.origin_price.to_numpy()*np.exp(model.fit(a,fit.y_current).predict(b))
        assert np.isfinite(result[MODELS]).all().all() and result[MODELS].gt(0).all().all()
        out.append(result)
        audit.append(dict(item=item,quarter=start,train_n=len(fit),interpolated_train=int(fit.target_price_source.eq('interpolated').sum()),
                          test_n=len(query),last_train_available=fit.resolved_at.max()))
        if start.quarter==4:
            print(item,start.year,'price forecasts complete',flush=True)
    scores=pd.concat(out,ignore_index=True)
    assert not scores.duplicated(KEYS).any()
    scores.to_csv(OUT/f'{item}_model_predictions.csv.gz',index=False)
    pd.DataFrame(audit).to_csv(OUT/f'{item}_date_audit.csv',index=False)
    return item,scores


def score(frame, model, *, target=TARGET):
    delta=frame[model]-frame[target]
    change=frame[target]-frame.origin_price
    prediction_change=frame[model]-frame.origin_price
    return dict(n=len(frame),mae=delta.abs().mean(),rmse=np.sqrt((delta**2).mean()),bias=delta.mean(),
                median_absolute_error=delta.abs().median(),up_down_accuracy=np.sign(prediction_change).eq(np.sign(change)).mean())


def subset(frame, name):
    if name=='all':
        return frame
    return frame.loc[frame.target_price_source.eq(name)]


def error_pairs(validation, pairs, item):
    y=validation[TARGET]
    rows=[]
    for first,second in pairs:
        a=validation[first]-y
        b=validation[second]-y
        mix=(a+b)/2
        rows.append(dict(item=item,first=first,second=second,pair=f'{first}+{second}',n=len(y),mae=mix.abs().mean(),
                         first_mae=a.abs().mean(),second_mae=b.abs().mean(),first_bias=a.mean(),second_bias=b.mean(),
                         residual_correlation=a.corr(b),opposite_errors=int((a*b<0).sum()),
                         beats_both=int((mix.abs()<np.minimum(a.abs(),b.abs())).sum())))
    return pd.DataFrame(rows).sort_values(['mae','pair'])


def diagnostic_examples(test):
    measured=subset(test,'observed').copy()
    pct=measured[TARGET]/measured.origin_price-1
    improved=measured.best_single_abs_error-measured.selected_pair_abs_error
    cases={
        'largest_gain_vs_single':measured.loc[improved.nlargest(3).index],
        'largest_loss_vs_single':measured.loc[improved.nsmallest(3).index],
        'largest_underprediction_on_real_surge':measured.loc[pct.ge(.20)].nsmallest(3,'selected_pair_error'),
        'largest_overprediction_on_real_decline':measured.loc[pct.le(-.20)].nlargest(3,'selected_pair_error'),
        'interpolated_example':subset(test,'interpolated').head(1),
    }
    return pd.concat([data.assign(example=name) for name,data in cases.items()],ignore_index=True)


def compare_previous_labels(item, test, best_pair):
    area=PREVIOUS/f'{item}_calendar7_scores.csv.gz'
    prior=pd.read_csv(area,parse_dates=[DATE],float_precision='round_trip')
    prior=prior.loc[prior[DATE].ge(VALIDATION_END)].rename(columns={'endpoint_price':'previous_target'})
    name_map={key:key+'_price' for key in ['Persistence','Ridge','STL_Ridge']}
    name_map.update(FNO='FNO_weather_price',LightGBM='LightGBM_quantile_weather_price')
    prior=prior[[DATE,'previous_target']+list(name_map.values())].rename(columns={name:f'old_{key}' for key,name in name_map.items()})
    data=subset(test,'observed').merge(prior,on=DATE,validate='one_to_one')
    assert len(data)==len(subset(test,'observed'))
    np.testing.assert_allclose(data[TARGET],data.previous_target,rtol=1e-12)
    data['old_pair']=data[[f'old_{name}' for name in best_pair]].mean(axis=1)
    observed=data[TARGET]
    return dict(item=item,model='+'.join(best_pair),n=len(data),
                previous_mae=(data.old_pair-observed).abs().mean(),
                imputed_training_mae=(data.selected_pair-observed).abs().mean())


def analyze(item, predictions):
    validation=predictions.loc[predictions[DATE].lt(VALIDATION_END)&predictions.resolved_at.lt(VALIDATION_END)&
                               predictions.target_price_source.eq('observed')].copy()
    test=predictions.loc[predictions[DATE].ge(VALIDATION_END)].copy()
    pairs=list(itertools.combinations(MODELS,2))
    ranked=error_pairs(validation,pairs,item)
    best_pair=tuple(ranked.iloc[0][['first','second']])
    singles=pd.DataFrame([dict(item=item,model=name,**score(validation,name)) for name in MODELS]).sort_values(['mae','model'])
    best_single=singles.iloc[0].model
    test['selected_pair']=test[list(best_pair)].mean(axis=1)
    test['best_single']=test[best_single]
    test['FNO_LightGBM']=test[['FNO','LightGBM']].mean(axis=1)
    test['selected_models']='+'.join(best_pair)
    test['selected_single_model']=best_single
    for model in ['selected_pair','best_single']:
        test[model+'_error']=test[model]-test[TARGET]
        test[model+'_abs_error']=test[model+'_error'].abs()
        test[model+'_forecast_change_pct']=100*(test[model]/test.origin_price-1)
    test['target_change_pct']=100*(test[TARGET]/test.origin_price-1)
    test.to_csv(OUT/f'{item}_evaluation.csv.gz',index=False)
    test_models=MODELS+['FNO_LightGBM','best_single','selected_pair']
    metrics=[]
    gaps=[]
    for name in ['observed','interpolated','all']:
        sample=subset(test,name)
        for model in test_models:
            metrics.append(dict(item=item,target_source=name,year='all',model=model,**score(sample,model)))
        for year,part in sample.groupby(sample[DATE].dt.year):
            for model in test_models:
                metrics.append(dict(item=item,target_source=name,year=year,model=model,**score(part,model)))
        for reference in ['best_single','FNO_LightGBM','Persistence']:
            offset=(sample.selected_pair-sample[TARGET]).abs()-(sample[reference]-sample[TARGET]).abs()
            gaps.append(dict(item=item,target_source=name,reference=reference,
                             **difference_interval(sample,offset,'MAE')))
    measured=subset(test,'observed').copy()
    change=measured.target_change_pct
    measured['movement']=np.select([change>=20,change<=-20,change>0,change<0],
                                     ['rise_20_or_more','fall_20_or_more','rise_under_20','fall_under_20'],default='unchanged')
    error_analysis=[]
    for movement, frame in measured.groupby('movement'):
        for model in ['FNO','LightGBM','STL_Ridge','best_single','selected_pair']:
            error_analysis.append(dict(item=item,movement=movement,model=model,
                   observed_change_pct=frame.target_change_pct.mean(),
                   forecast_change_pct=(100*(frame[model]/frame.origin_price-1)).mean(),**score(frame,model)))
    selection=dict(item=item,model_pair='+'.join(best_pair),single_model=best_single,n_validation=len(validation),
                   pair_mae_validation=float(ranked.iloc[0].mae),single_mae_validation=float(singles.iloc[0].mae))
    previous=compare_previous_labels(item,test,best_pair)
    return ranked,singles,pd.DataFrame(metrics),pd.DataFrame(gaps),pd.DataFrame(error_analysis),diagnostic_examples(test),selection,previous


def main():
    OUT.mkdir(exist_ok=False)
    c.writejson(OUT/'protocol.json',dict(source_weather_manifest_sha256=c.sha(INPUTS/'manifest.json'),horizon='exactly 7 calendar days from an actual trade day',
        target='linear interpolation in won/kg on non-trading target dates between bracketing observed national wholesale prices',
        availability='an interpolated target is first known on the next observed trading date; all training targets are known strictly before quarter start',
        input='same causal weather-imputed trade snapshots and existing model representations',
        selection='per commodity: minimum MAE on 2021 out-of-time observed targets known before 2022, across five singles and ten equal-weight pairs; lock both winners',
        evaluation='2022 through last 2026 target resolvable in source; observed target results primary and interpolated targets separately',
        methods=MODELS, report='signed residuals by actual price movement, 28-day block bootstrap, no regime-specific alert rules'))
    results=[]
    with ProcessPoolExecutor(4,mp_context=multiprocessing.get_context('spawn')) as pool:
        for item,scores in pool.map(forecast,c.ITEMS):
            results.append(analyze(item,scores))
    names=['validation_pair_errors','validation_single_errors','price_metrics','paired_error_changes','signed_error_by_price_move','forecast_examples','selected_models','observed_date_target_comparison']
    for i,name in enumerate(names):
        entries=[r[i] for r in results]
        table=pd.DataFrame(entries) if isinstance(entries[0],dict) else pd.concat(entries,ignore_index=True)
        table.to_csv(OUT/f'{name}.csv',index=False)
        if name=='selected_models':
            print(table.to_string(index=False),flush=True)


if __name__=='__main__':
    main()
