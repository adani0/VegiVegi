"""Run the expanded comparison with causal, complete weather inputs in a new version."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
import multiprocessing
import shutil

import numpy as np
import pandas as pd

from compare_expanded_milestone_models import DATA, DATE, OUT as COMPLETE, WEATHER, c, evaluate, fit_crop, station_fields

INPUTS=c.ROOT/'data/at_four_crop_origin_weather_interpolated_v01'
OUT=COMPLETE.parent/'expanded_milestone_interpolated_weather_v01'
FIELDS=WEATHER+[f'{col}_lag3' for col in WEATHER]
WIN=28


def seed_from_2015():
    """Seed the start before shipment weights exist using the last 2015 station observations."""
    archive=DATA/'kma_raw'
    stations=pd.read_csv(DATA/'origin_station_map.csv').station_id.dropna().astype(int).unique()
    tables=[]
    for sid in sorted(stations):
        raw=pd.read_csv(archive/f'{sid}_2015.csv.gz',parse_dates=['day'],float_precision='round_trip')
        if raw.empty:
            continue
        assert raw.day.dt.year.eq(2015).all()
        tables.append(raw.rename(columns={'day':'observation_day'}).assign(station_id=sid))
    grid=station_fields(pd.concat(tables,ignore_index=True))
    anchor=pd.Timestamp('2015-12-31')
    seed=pd.Series({name:grid[name].reindex([anchor]).iloc[0].median() for name in WEATHER})
    assert np.isfinite(seed).all()
    return pd.concat([seed,seed.add_suffix('_lag3')])


def historical_windows(original, fixed):
    dates=original.index.to_numpy(dtype='datetime64[D]').astype(np.int64)
    data=original.to_numpy()
    observed=np.isfinite(data)
    index_grid=np.maximum(np.arange(len(dates))[:,None]+np.arange(1-WIN,1),0)
    out=fixed.to_numpy(dtype=np.float32)[index_grid].copy()
    changed=np.zeros(data.shape[1],dtype=np.int64)
    for row in range(len(index_grid)):
        # Only both-sided gaps fully before the issue date are interpolated.
        indices=np.arange(max(0,row-WIN+1),row+1)
        window_dates=dates[index_grid[row]]
        for col in np.flatnonzero(~observed[indices].all(axis=0)):
            available=indices[observed[indices,col]]
            if len(available)<2:
                continue
            left,right=dates[available[[0,-1]]]
            missing=(window_dates>left)&(window_dates<right)&~observed[index_grid[row],col]
            if missing.any():
                out[row,missing,col]=np.interp(window_dates[missing],dates[available],data[available,col])
                changed[col]+=missing.sum()
    assert np.isfinite(out).all()
    # The last observation is always the point input known at the issue date.
    np.testing.assert_allclose(out[:,-1,:],fixed.to_numpy(),rtol=1e-6,atol=1e-6)
    return out,changed


def prepare():
    INPUTS.mkdir(exist_ok=False)
    seeds=seed_from_2015()
    audit=[]
    missing_cells=[]
    for crop in c.ITEMS:
        raw=pd.read_csv(COMPLETE/f'{crop}_release.csv.gz',parse_dates=[DATE],float_precision='round_trip').sort_values(DATE).set_index(DATE)
        assert raw.index.is_unique
        original=raw[FIELDS]
        carried=original.ffill()
        fixed=carried.fillna(seeds)
        assert np.isfinite(fixed).all().all()
        np.testing.assert_allclose(fixed.where(original.notna()),original,rtol=0,atol=0,equal_nan=True)
        windows,changed=historical_windows(original[WEATHER],fixed[WEATHER])
        raw[FIELDS]=fixed
        raw.to_csv(INPUTS/f'{crop}_release.csv.gz',index=True)
        np.savez_compressed(INPUTS/f'{crop}_weather_windows.npz',
                            day=raw.index.to_numpy(dtype='datetime64[D]'),lag1=windows)
        shutil.copyfile(COMPLETE/f'{crop}_stl.csv',INPUTS/f'{crop}_stl.csv')
        for col in FIELDS:
            gaps=original[col].isna()
            audit.append(dict(item=crop,feature=col,n=len(raw),original_missing=int(gaps.sum()),
                              carried=int((gaps&carried[col].notna()).sum()),seeded=int(carried[col].isna().sum()),
                              result_missing=int(fixed[col].isna().sum()),
                              interpolated_history_slots=int(changed[WEATHER.index(col)]) if col in WEATHER else 0))
            for day in gaps[gaps].index:
                missing_cells.append(dict(item=crop,date=day.date(),feature=col,filled_value=fixed.at[day,col],
                                           source='2015_station_seed' if pd.isna(carried.at[day,col]) else 'last_available'))
        print(crop,len(raw),'rows; daily weather cells filled',int(original.isna().sum().sum()),'; linear window slots',int(changed.sum()),flush=True)
    pd.DataFrame(audit).to_csv(INPUTS/'weather_imputation_audit.csv',index=False)
    pd.DataFrame(missing_cells).to_csv(INPUTS/'imputed_daily_cells.csv',index=False)
    seeds.rename('value').rename_axis('feature').to_csv(INPUTS/'initial_weather_values.csv')
    c.writejson(INPUTS/'manifest.json',dict(original_protocol_sha=c.sha(COMPLETE/'protocol.json'),
        dates='Preserve all original trade dates and targets. Original values and coverage columns are preserved.',
        last_lag1='last available value if the issue-date weather input is missing',
        last_lag3='last available value if the issue-date lag-3 input is missing',
        cold_start='median across linked stations on 2015-12-31, before first 2016 trade',
        fno='Each 28-observation window is interpolated along calendar days between observed weather values available by its issue date. At an edge use the causal daily fill.',
        target='Only observed target prices are evaluated, never filled.' ))


def train():
    OUT.mkdir(exist_ok=True)
    base=json.loads((COMPLETE/'protocol.json').read_text())
    config={**base,'weather_eligibility':'every weather input is completed without information after the forecast issue date',
            'imputation_manifest_sha':c.sha(INPUTS/'manifest.json')}
    lock=OUT/'protocol.json'
    if lock.exists() and json.loads(lock.read_text())!=config:
        raise ValueError('Existing result protocol differs')
    c.writejson(lock,config)
    outputs={}
    jobs=[(crop,horizon) for horizon in ['calendar7','observations7'] for crop in c.ITEMS]
    pending=[]
    for crop,horizon in jobs:
        file=OUT/f'{crop}_{horizon}_scores.csv.gz'
        if file.exists() and (OUT/f'{crop}_{horizon}_fit_audit.csv').exists():
            outputs[crop,horizon]=pd.read_csv(file,parse_dates=[DATE,'resolved_at'],float_precision='round_trip')
        else:
            pending.append((crop,horizon))
    runner=partial(fit_crop,out=OUT,inputs=INPUTS)
    with ProcessPoolExecutor(6,mp_context=multiprocessing.get_context('spawn')) as pool:
        for crop,horizon,scores in pool.map(runner,pending):
            outputs[crop,horizon]=scores
    rows=[]
    for crop in c.ITEMS:
        one,two=[outputs[crop,h] for h in ('calendar7','observations7')]
        common=pd.Index(one[DATE]).intersection(two[DATE])
        for horizon,scores in [('calendar7',one),('observations7',two)]:
            rows.extend(evaluate(crop,horizon,scores,common,out=OUT))
    table=pd.DataFrame(rows)
    table.to_csv(OUT/'annual_and_total.csv',index=False)
    macro=table.loc[table.year.eq('all')].groupby(['horizon','rule']).agg(
        ap=('ap','mean'),precision=('precision','mean'),mae=('mae','mean'),rmse=('rmse','mean'),
        episodes=('episodes','sum'),actual=('actual_episodes','sum'),fp=('fp','sum'))
    macro.to_csv(OUT/'macro.csv')
    print(macro.round(3).to_string(),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=['prepare','train'])
    args=cli.parse_args()
    (prepare if args.stage=='prepare' else train)()
