"""Evaluate 7-calendar-day price forecasts on the original weather study dates."""
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing

import numpy as np
import pandas as pd
import torch

from paired_origin_weather_release import CROPS, DATE, KEYS, OUT as BASE, WEATHER, base, fno, lgb, prepare_release, sha
from test_origin_weather_lags import OUT as LAGS

OUT = BASE.parent / 'four_crop_origin_weather_price_v01'
LAG3 = LAGS / 'lag3'
MODELS = ['persistence', 'fno_market', 'fno_weather', 'lgb_market', 'lgb_weather', 'blend_market', 'blend_weather']
QUANTILES = (10, 50, 90)
Q_INDEX = [np.flatnonzero(np.isclose(lgb.QUANTILES, q / 100)).item() for q in QUANTILES]
KEY_COLS = KEYS + ['resolved_at', 'spike_label', 'run_id']


def extract(query, reference_price, ratios):
    assert (np.diff(ratios, axis=1) >= -1e-7).all()
    return query[reference_price].to_numpy()[:, None] * np.exp(ratios[:, Q_INDEX])


def prices_for_crop(item):
    torch.set_num_threads(1)
    baseline_file = BASE / item / 'release.csv.gz'
    lagged_file = LAG3 / item / 'release.csv.gz'
    rows, market, recent_weather = prepare_release(baseline_file)
    lagged, _, prior_weather = prepare_release(lagged_file)
    pd.testing.assert_frame_equal(rows[KEY_COLS], lagged[KEY_COLS])
    rows = rows.join(lagged[WEATHER].add_suffix('_lag3'))
    blocks = []
    for start in pd.date_range('2022-01-01', '2026-10-01', freq='QS'):
        fit = rows[rows.resolved_at.lt(start)]
        test = rows[rows[DATE].ge(start) & rows[DATE].lt(start + pd.DateOffset(months=3))]
        assert fit.resolved_at.max() < test[DATE].min()
        baseline = pd.read_csv(BASE / item / f'{start.date()}.csv', parse_dates=[DATE, 'resolved_at'], float_precision='round_trip')
        lag3 = pd.read_csv(LAG3 / item / f'{start.date()}.csv', parse_dates=[DATE, 'resolved_at'], float_precision='round_trip')
        for saved in [baseline, lag3]:
            pd.testing.assert_frame_equal(test[KEY_COLS].reset_index(drop=True), saved[KEY_COLS])
        output = test[KEY_COLS + ['origin_price', 'endpoint_price']].copy()
        realized = fit.y_current.to_numpy()
        # Empirical past return envelope around the persistence forecast.
        multiples = np.exp(np.quantile(realized, [.1, .5, .9]) - np.median(realized))
        forecasts = {'persistence': test.origin_price.to_numpy()[:, None] * multiples}
        for suffix, matrix, lgb_fields in [('market', market, []), ('weather', recent_weather, [field + '_lag3' for field in WEATHER])]:
            train, query = fno.normalized(matrix, fit.feature_index, test.feature_index)
            risk, ratios = fno.fit(train, query, realized, test.current_cut.to_numpy(), 'quantile', return_quantiles=True)
            np.testing.assert_allclose(risk, baseline['fno_' + suffix], rtol=1e-7, atol=1e-9)
            forecasts['fno_' + suffix] = extract(test, 'origin_price', ratios)
            risk, ratios = base.fit_lgb(fit, test, list(lgb.FEATURES) + lgb_fields, return_quantiles=True)
            saved = lag3 if suffix == 'weather' else baseline
            np.testing.assert_allclose(risk, saved['lightgbm_' + suffix], rtol=1e-8, atol=1e-10)
            forecasts['lgb_' + suffix] = extract(test, 'prior_high', ratios)
            forecasts['blend_' + suffix] = (forecasts['fno_' + suffix] + forecasts['lgb_' + suffix]) / 2
        for name, values in forecasts.items():
            assert np.isfinite(values).all() and (values > 0).all()
            for q, column in zip(QUANTILES, values.T, strict=True):
                output[f'{name}_q{q}'] = column
        blocks.append(output)
        if start.quarter == 4:
            print(f'{item} {start.year} price predictions checked', flush=True)
    return pd.concat(blocks, ignore_index=True)


def pinball(actual, forecast, level):
    error = actual - forecast
    return np.maximum(level * error, (level - 1) * error)


def metrics(rows, name):
    true = rows.endpoint_price.to_numpy()
    q10, q50, q90 = [rows[f'{name}_q{q}'].to_numpy() for q in QUANTILES]
    errors = q50 - true
    return dict(model=name, n=len(rows), mae=np.abs(errors).mean(), rmse=np.sqrt(np.mean(errors**2)),
                bias=errors.mean(), pinball90=pinball(true, q90, .9).mean(),
                below_q90=np.mean(true <= q90), coverage80=np.mean((q10 <= true) & (true <= q90)),
                mean_width80=np.mean(q90 - q10))


def difference_interval(rows, losses, statistic):
    # Pair the two models within the same nonoverlapping calendar blocks and years.
    rng = np.random.default_rng(83)
    draws = np.zeros(4000)
    sizes = np.zeros(4000)
    for _, sample in rows.assign(loss=losses).groupby(rows[DATE].dt.year):
        block = (sample[DATE] - sample[DATE].min()).dt.days // 28
        sums = sample.groupby(block).loss.agg(['sum', 'size'])
        ix = rng.integers(0, len(sums), size=(len(draws), len(sums)))
        draws += sums['sum'].to_numpy()[ix].sum(axis=1)
        sizes += sums['size'].to_numpy()[ix].sum(axis=1)
    lo, hi = np.quantile(draws / sizes, [.025, .975])
    return dict(statistic=statistic, difference=np.mean(losses), block_95_lo=lo, block_95_hi=hi)


def main():
    OUT.mkdir(exist_ok=False)
    protocol = dict(reference_protocol=sha(BASE / 'protocol.json'), lag_protocol=sha(LAGS / 'protocol.json'),
                    evaluation='same dates as alert study, exact 7 calendar days',
                    price_ref_fno='current price', price_ref_lgb='preceding 28 trading observations high',
                    forecast_aggregation='after monotonic rearrangement, mean log-relative quantiles across FNO seeds, then inverse log transform. Equal weight across models in won/kg at each quantile.',
                    persistence='current price with an 80% historical return interval centered on the median',
                    interval='exploratory year-stratified paired block bootstrap, 28 calendar days, 4000 draws',
                    weather='lag 1 for FNO and lag 3 for LightGBM, chosen in the prior retrospective alert study')
    (OUT / 'protocol.json').write_text(json.dumps(protocol, ensure_ascii=False, indent=2))
    overall, annual, deltas = [], [], []
    with ProcessPoolExecutor(4, mp_context=multiprocessing.get_context('spawn')) as pool:
        for item, rows in zip(CROPS, pool.map(prices_for_crop, CROPS), strict=True):
            assert not rows.duplicated(KEYS).any()
            rows.to_csv(OUT / f'{item}_price_predictions.csv', index=False)
            overall.extend(dict(item=item, **metrics(rows, name)) for name in MODELS)
            for year, block in rows.groupby(rows[DATE].dt.year):
                annual.extend(dict(item=item, year=year, **metrics(block, name)) for name in MODELS)
            true = rows.endpoint_price
            for name in ['fno', 'lgb', 'blend']:
                old, new = f'{name}_market', f'{name}_weather'
                absolute = np.abs(true - rows[f'{new}_q50']) - np.abs(true - rows[f'{old}_q50'])
                upper = pinball(true, rows[f'{new}_q90'], .9) - pinball(true, rows[f'{old}_q90'], .9)
                for stat, losses in [('mae', absolute), ('pinball90', upper)]:
                    deltas.append(dict(item=item, model=name, **difference_interval(rows, losses, stat)))
    summary = pd.DataFrame(overall)
    summary.to_csv(OUT / 'price_metrics.csv', index=False)
    pd.DataFrame(annual).to_csv(OUT / 'annual_price_metrics.csv', index=False)
    pd.DataFrame(deltas).to_csv(OUT / 'paired_price_changes.csv', index=False)
    print(summary.to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
