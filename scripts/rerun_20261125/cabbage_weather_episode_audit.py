"""Retrospective cabbage audit using frozen scores, thresholds and weather-input substitutions."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / 'model_results/cabbage_paper_multiyear_v01'
OUT = ROOT / 'model_results/cabbage_weather_episodes_v01'
WEATHER = ROOT / 'data/at_daily_external_2018_2026_v02_kma/cabbage_weather_features.csv'
MARKET = ROOT / 'data/at_market_rebuilt_exact7_v01/full_panel/national_exact7_with_market_features.csv'
DATE = '경매일자'
PRICE = '가격_원kg'


def read(path):
    return pd.read_csv(path, parse_dates=[DATE], float_precision='round_trip')


def seasonal_medians(weather, dates, fields):
    # A fixed leap year gives equal month/day coordinates in every calendar year.
    frame = weather[fields].copy()
    day = pd.to_datetime('2000-' + frame.index.strftime('%m-%d')).dayofyear.to_numpy()
    result = []
    for date in dates:
        dist = np.abs(day - date.replace(year=2000).dayofyear)
        past = (frame.index.year < date.year) & (np.minimum(dist, 366-dist) <= 15)
        result.append(frame.loc[past].median())
    return pd.DataFrame(result, index=dates)


def substitute():
    import torch
    import compare_cabbage_kma_weather as kma
    from threadpoolctl import threadpool_limits
    torch.set_num_threads(3)
    eligible, _, variants, fields = kma.prepare(kma.KMA, kma.BASE)
    matrix = variants['long_kma'][0]
    del variants
    weather = read(WEATHER).set_index(DATE).sort_index()
    assert ((weather.index-pd.DatetimeIndex(weather.kma_observation_date)).days == 1).all()
    national = read(MARKET).query("item == '배추'").sort_values(DATE)
    dates = pd.DatetimeIndex(national[DATE])
    all_test = eligible[eligible[DATE].dt.year.eq(2026)]
    needed = np.unique((dates.get_indexer(all_test[DATE])[:, None] + np.arange(-27, 1)).ravel())
    needed_dates = dates[needed]
    seasonal = seasonal_medians(weather, needed_dates, fields)
    previous = weather[fields].reindex(needed_dates - pd.Timedelta(days=364)).set_axis(needed_dates)
    out = []
    with threadpool_limits(limits=2):
        for start in pd.date_range('2026-01-01', periods=4, freq='QS'):
            train = eligible.loc[eligible.resolved_at.lt(start)]
            test = all_test.loc[all_test[DATE].between(start,start+pd.DateOffset(months=3),inclusive='left')]
            ids = test.row_id.to_numpy()
            ids_seq = dates.get_indexer(test[DATE])[:, None] + np.arange(-27, 1)
            seq_dates = dates[ids_seq.ravel()]
            np.testing.assert_allclose(matrix[ids,:,-len(fields):], weather[fields].reindex(seq_dates).to_numpy().reshape(len(ids),28,-1), equal_nan=True,rtol=1e-6)
            real = matrix[ids,:,-len(fields):]
            norm = seasonal.reindex(seq_dates).to_numpy().reshape(real.shape)
            donor = previous.reindex(seq_dates).to_numpy().reshape(real.shape)
            groups = {'temperature': [i for i,s in enumerate(fields) if any(x in s for x in ('temp_','_hot','_frost'))],
                      'rain': [i for i,s in enumerate(fields) if '_rain_' in s],
                      'sky': [i for i,s in enumerate(fields) if any(x in s for x in ('humidity','sunshine','cloud'))]}
            assert sorted(sum(groups.values(),[])) == list(range(len(fields)))
            alternatives = {'seasonal':norm,'prior_year':donor,'seasonal_keep_gaps':np.where(np.isnan(real),np.nan,norm)}
            for name,cols in groups.items():
                changed = real.copy()
                changed[:,:,cols] = norm[:,:,cols]
                alternatives[name] = changed
            blocks = []
            for vals in alternatives.values():
                block = matrix[ids].copy()
                block[:,:,-len(fields):] = vals
                blocks.append(block)
            augmented = np.concatenate([matrix,*blocks])
            query = np.r_[ids,np.arange(len(matrix),len(augmented))]
            x, z = kma.fno.normalized(augmented,train.row_id,query)
            names = ['actual',*alternatives]
            scores = kma.fno.fit(x,z,train.y_current.to_numpy(),np.tile(test.current_cut,len(names)),'quantile')
            score_frame = pd.DataFrame(scores.reshape(len(names),len(ids)).T,columns=names)
            out.append(score_frame.assign(date=test[DATE].to_numpy()))
            print('scored',start.date(),len(ids),flush=True)
    p = pd.concat(out).rename(columns={'date':DATE})
    recorded = read(SRC/'evaluation_predictions.csv').query("경매일자.dt.year == 2026")
    paired = recorded.merge(p,on=DATE,validate='one_to_one')
    assert len(paired)==len(recorded)==len(p)
    np.testing.assert_allclose(paired.actual,paired.fno_weather,rtol=1e-5,atol=1e-5)
    cuts = pd.read_csv(SRC/'thresholds.csv')
    cut = cuts.query("year==2026 and model=='fno_weather'").cut.item()
    assert (paired.actual.ge(cut)==paired.alert_fno_weather).all()
    for name in alternatives:
        paired['alert_'+name] = paired[name].ge(cut)
    paired.to_csv(OUT/'substitution_2026.csv',index=False)


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    substitute()



