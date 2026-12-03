"""Evaluate M2 and follow-up model families on the longer shipment-trade release."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import json
import shutil

import numpy as np
import pandas as pd
import torch
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import core as c
from paired_origin_weather_release import SOURCE, DATE, KEYS, PRICE, WEATHER, LAST, fno, lgb, base, model_cuts
from test_origin_weather_lags import DATA, station_fields

FULL = c.ROOT/'model_results/expanded_milestone_comparison_v01'
OUT = c.ROOT/'model_results/expanded_milestone_complete_weather_v01'
BASE_CLASSIFIERS = ['LogisticRegression','RandomForest','ExtraTrees','HistGradientBoosting','ConditionalLogistic','CatBoost','LightGBM']
REGRESSORS = ['Persistence','Ridge','STL_Ridge','FNO_market','LightGBM_quantile_market','Blend_market','FNO_weather','LightGBM_quantile_weather','Blend_weather']


def add_lag3(crop, frame, station):
    weights = pd.read_csv(DATA/'origin_station_weights.csv.gz',parse_dates=['day'],float_precision='round_trip')
    matrix = weights.loc[weights.item.eq(crop)].pivot(index='day',columns='station_id',values='prior7_national_share').reindex(frame[DATE])
    for col in WEATHER:
        weather = station[col].shift(3).reindex(index=matrix.index,columns=matrix.columns)
        cover = matrix.where(weather.notna()).sum(axis=1)
        frame[col+'_lag3']=((matrix*weather).sum(axis=1,min_count=1)/cover.where(cover.gt(0))).to_numpy()
    return frame


def prepare(crop, raw, stl, *, inputs=OUT):
    source = inputs/f'{crop}_release.csv.gz'
    rows,market = fno.dataset(source,market=True)
    levels = lgb.dataset(source)
    rows = rows.merge(levels[KEYS+list(lgb.FEATURES)],on=KEYS,validate='one_to_one').sort_values(DATE)
    for col in WEATHER:
        rows[col+'_lag3'] = raw[col+'_lag3'].reindex(rows[DATE]).to_numpy()
    pos = raw.index.get_indexer(rows[DATE])
    assert np.array_equal(rows.feature_index,np.arange(len(rows))) and np.all(pos>=27)
    indices = pos[:,None]+np.arange(-27,1)
    windows_path = inputs/f'{crop}_weather_windows.npz'
    if windows_path.exists():
        with np.load(windows_path) as compiled:
            np.testing.assert_array_equal(compiled['day'], raw.index.to_numpy(dtype='datetime64[D]'))
            weather = compiled['lag1'][pos]
        assert weather.shape == (len(rows),28,len(WEATHER)) and np.isfinite(weather).all()
    else:
        weather = raw[WEATHER].to_numpy(dtype='float32')[indices]
    augmented=np.concatenate([market,weather],axis=-1)
    columns = ['stl_7_trend', 'stl_7_seasonal', 'stl_7_remainder']
    components=stl.set_index(DATE)[columns].reindex(raw.index).to_numpy()
    stl_windows=components[indices].reshape(len(rows),-1)
    return rows,market,augmented,stl_windows


def outcomes(rows, raw, horizon):
    rows=rows.copy()
    if horizon=='observations7':
        rows['resolved_at']=raw[DATE].shift(-7).reindex(rows[DATE]).to_numpy()
        rows['endpoint_price']=raw[PRICE].shift(-7).reindex(rows[DATE]).to_numpy()
    valid=rows.endpoint_price.notna()&rows.prior_high.notna()&rows[DATE].le(LAST)
    rows['y_current']=np.log(rows.endpoint_price/rows.origin_price)
    rows['y_high']=np.log(rows.endpoint_price/rows.prior_high)
    rows['spike_label']=rows.endpoint_price.ge(1.2*rows.origin_price).astype(int)
    if horizon=='observations7':
        interim = raw[PRICE].shift(-3).reindex(rows[DATE])
    else:
        interim = raw[PRICE].reindex(pd.DatetimeIndex(rows[DATE])+pd.Timedelta(days=3),method='ffill')
    rows['intermediate_state']=interim.to_numpy()>rows.origin_price.to_numpy()
    groups=(rows.spike_label.ne(rows.spike_label.shift())|~valid.shift(fill_value=False)).cumsum()
    rows['run_id']=groups.where(valid & rows.spike_label.eq(1),-1).astype(int)
    return rows[valid]


def fit_crop(job, *, out=OUT, inputs=OUT):
    crop,horizon = job
    torch.set_num_threads(1)
    source = inputs/f'{crop}_release.csv.gz'
    raw = pd.read_csv(source,parse_dates=[DATE],float_precision='round_trip').set_index(DATE,drop=False)
    stl = pd.read_csv(inputs/f'{crop}_stl.csv',parse_dates=[DATE])
    rows,market,augmented,stl_windows = prepare(crop,raw,stl,inputs=inputs)
    rows = outcomes(rows,raw,horizon)
    weather_columns = WEATHER+[col+'_lag3' for col in WEATHER]
    complete = np.isfinite(raw[weather_columns]).all(axis=1)
    complete_window = complete.rolling(28,min_periods=28).sum().eq(28)
    rows = rows.loc[complete_window.reindex(rows[DATE]).to_numpy()]
    past_price=['ret1','ret3','ret7','ret14','weekly_mad','price_acceleration','price_above_median','recent_range',
                'month_sin','month_cos','dow_sin','dow_cos','days_since_trade']
    scores=[]
    audit=[]
    ext = [col+'_lag3' for col in WEATHER]
    columns = list(lgb.FEATURES)
    q50 = np.flatnonzero(np.isclose(fno.QUANTILES,.5)).item()
    for start in pd.date_range('2021-01-01','2026-10-01',freq='QS'):
        train = rows[rows.resolved_at.lt(start)]
        test = rows[rows[DATE].ge(start)&rows[DATE].lt(start+pd.DateOffset(months=3))]
        assert train.resolved_at.max()<test[DATE].min()
        audit.append(dict(item=crop,horizon=horizon,quarter=start.date(),train_n=len(train),test_n=len(test),
                          first_train=train[DATE].min().date(),last_train_target=train.resolved_at.max().date()))
        result=test[KEYS+['resolved_at','spike_label','run_id','endpoint_price','origin_price']].copy()
        for name in BASE_CLASSIFIERS:
            use=past_price if name=='LogisticRegression' else columns
            with threadpool_limits(limits=2):
                result[name+'_score']=c.predict(train,test,use,name)
        for name, features in [('Ridge',None),('STL_Ridge',stl_windows)]:
            est=make_pipeline(SimpleImputer(strategy='median',add_indicator=True),StandardScaler(),Ridge(alpha=10))
            if features is None:
                a,b=train[past_price],test[past_price]
            else:
                a,b=features[train.feature_index],features[test.feature_index]
            est.fit(a,train.y_current)
            ratio=est.predict(b)
            result[name+'_price']=result.origin_price*np.exp(ratio)
            result[name+'_score']=ratio
        result['Persistence_price']=result.origin_price
        result['Persistence_score']=0.
        for tag, arr, fields in [('market',market,columns),('weather',augmented,columns+ext)]:
            x,z=fno.normalized(arr,train.feature_index,test.feature_index)
            fr,fq=fno.fit(x,z,train.y_current.to_numpy(),test.current_cut.to_numpy(),'quantile',return_quantiles=True)
            lr,lq=base.fit_lgb(train,test,fields,return_quantiles=True)
            result[f'FNO_{tag}_score']=fr
            result[f'LightGBM_quantile_{tag}_score']=lr
            result[f'Blend_{tag}_score']=(fr+lr)/2
            result[f'FNO_{tag}_price']=test.origin_price.to_numpy()*np.exp(fq[:,q50])
            result[f'LightGBM_quantile_{tag}_price']=test.prior_high.to_numpy()*np.exp(lq[:,q50])
            result[f'Blend_{tag}_price']=(result[f'FNO_{tag}_price']+result[f'LightGBM_quantile_{tag}_price'])/2
        assert np.isfinite(result.select_dtypes('number')).all().all()
        scores.append(result)
        if start.quarter==4:print(crop,horizon,start.year,'complete',flush=True)
    result=pd.concat(scores,ignore_index=True)
    result.to_csv(out/f'{crop}_{horizon}_scores.csv.gz',index=False)
    pd.DataFrame(audit).to_csv(out/f'{crop}_{horizon}_fit_audit.csv',index=False)
    return crop,horizon,result


def evaluate(crop,horizon,full,shared, *, out=OUT):
    partitions=[]
    names=BASE_CLASSIFIERS+REGRESSORS
    for year in range(2022,2027):
        cutoff=pd.Timestamp(year,1,1)
        cal=full.loc[full[DATE].dt.year.eq(year-1)&full.resolved_at.lt(cutoff)]
        block=full.loc[full[DATE].dt.year.eq(year)&full[DATE].isin(shared)].copy()
        cal_scores=cal.rename(columns={name+'_score':name for name in names})
        cuts=model_cuts(cal_scores,names)
        for name in names:
            threshold=cuts[name][crop]
            assert cal_scores.loc[cal_scores.spike_label.eq(0),name].ge(threshold).mean()<=.100000001
            block['alert_'+name]=block[name+'_score'].ge(threshold)
        partitions.append(block)
    combined=pd.concat(partitions,ignore_index=True)
    combined.to_csv(out/f'{crop}_{horizon}_common_evaluation.csv.gz',index=False)
    out=[]
    for year,block in [('all',combined),*combined.groupby(combined[DATE].dt.year)]:
        for name in names:
            m=base.metric(block,name,block[name+'_score'])
            if name in REGRESSORS:
                error=block[name+'_price']-block.endpoint_price
                m.update(mae=np.abs(error).mean(),rmse=np.sqrt(np.mean(error**2)))
            out.append(dict(item=crop,horizon=horizon,year=year,**m))
    return out


def create_inputs():
    manifest = FULL/'protocol.json'
    filenames = [f'{crop}_{suffix}' for crop in c.ITEMS for suffix in ['release.csv.gz','stl.csv']]
    if manifest.exists() and all((FULL/name).exists() for name in filenames):
        cached=json.loads(manifest.read_text(encoding='utf-8'))
        assert cached['data_sha256']==c.sha(SOURCE)
        for name in filenames:
            shutil.copyfile(FULL/name,OUT/name)
        return

    from prep_exact7_stl_inputs import components

    panel=pd.read_csv(SOURCE,parse_dates=[DATE],float_precision='round_trip')
    station=station_fields(pd.read_csv(DATA/'station_observations.csv.gz',parse_dates=['observation_day'],float_precision='round_trip'))
    for crop, rows in panel.groupby('item'):
        prepared=add_lag3(crop,rows.copy().sort_values(DATE),station)
        prepared.to_csv(OUT/f'{crop}_release.csv.gz',index=False)
        _,_,stl,_=components((crop,prepared[KEYS+[PRICE]],7))
        stl.to_csv(OUT/f'{crop}_stl.csv',index=False)


def main():
    OUT.mkdir(exist_ok=False)
    c.writejson(OUT/'protocol.json',dict(data_sha256=c.sha(SOURCE),first_training_origin='first valid 2016 origin after rolling warmup',
        horizons=['calendar7','observations7'],test='2022 to 2026-11-24 on common resolved dates within each crop',
        learning='expand by calendar quarter with all target prices known strictly before quarter',
        alerts='prior year negative predictions, FPR up to 10% separately for each crop and model',
        weather='shipment-weighted observations ending t-1 FNO, t-3 LGB. Alternate lags were researched previously',
        weather_eligibility='strict complete case: all 18 weather features at both lags for all 28 observed dates in every training, calibration and test window, for every model',
        inputs='fixed candidates with shared underlying prices, matched prediction dates, standard model-specific feature encodings',
        methods={'direct classifiers':BASE_CLASSIFIERS,'price forecasters':REGRESSORS}))
    create_inputs()
    outputs={}
    with ProcessPoolExecutor(4,mp_context=multiprocessing.get_context('spawn')) as pool:
        jobs=[(crop,horizon) for horizon in ['calendar7','observations7'] for crop in c.ITEMS]
        for crop,horizon,scores in pool.map(fit_crop,jobs):
            outputs[crop,horizon]=scores
    results=[]
    for crop in c.ITEMS:
        one,two=[outputs[crop,h] for h in ['calendar7','observations7']]
        common=pd.Index(one[DATE]).intersection(two[DATE])
        for horizon,score in [('calendar7',one),('observations7',two)]:
            results.extend(evaluate(crop,horizon,score,common))
    table=pd.DataFrame(results)
    table.to_csv(OUT/'annual_and_total.csv',index=False)
    macro=table.loc[table.year.eq('all')].groupby(['horizon','rule']).agg(
        ap=('ap','mean'),precision=('precision','mean'),mae=('mae','mean'),rmse=('rmse','mean'),
        episodes=('episodes','sum'),actual=('actual_episodes','sum'),fp=('fp','sum'))
    macro.to_csv(OUT/'macro.csv')
    print(macro.round(3).to_string(),flush=True)


if __name__=='__main__':
    main()
