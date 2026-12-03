"""Isolate weather families and shipment weighting in the cabbage forecast."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing

import numpy as np
import pandas as pd
import torch

from evaluate_origin_weather_price import BASE, LAG3, OUT as PRICE_RESULTS, WEATHER, extract, metrics, difference_interval
from paired_origin_weather_release import DATE, KEYS, base, fno, lgb, model_cuts, prepare_release
from test_origin_weather_lags import DATA, station_fields

ITEM = '배추'
OUT = BASE.parent / 'cabbage_weather_price_ablation_v01'
VARIANTS = {
    'without_temperature': [col for col in WEATHER if col.startswith(('temp_', 'hot30_', 'frost_'))],
    'without_rain': [col for col in WEATHER if col.startswith('rain_')],
    'without_humidity_sun_cloud': [col for col in WEATHER if col.startswith(('humidity_', 'sunshine_', 'cloud_'))],
    'equal_stations': [],
}
IDS = KEYS + ['resolved_at', 'spike_label', 'run_id']


def equal_station_files():
    observations = pd.read_csv(DATA / 'station_observations.csv.gz', parse_dates=['observation_day'], float_precision='round_trip')
    fields = station_fields(observations)
    weights = pd.read_csv(DATA / 'origin_station_weights.csv.gz', parse_dates=['day'], float_precision='round_trip')
    active = weights.loc[weights.item.eq(ITEM)].pivot(index='day', columns='station_id', values='prior7_national_share').gt(0)
    for lag, root in [(1, BASE), (3, LAG3)]:
        panel = pd.read_csv(root / ITEM / 'release.csv.gz', parse_dates=[DATE], float_precision='round_trip').set_index(DATE)
        sites = active.reindex(panel.index, fill_value=False)
        for col in WEATHER:
            past = fields[col].shift(lag).reindex(index=sites.index, columns=sites.columns)
            alternative = past.where(sites).mean(axis=1)
            np.testing.assert_array_equal(panel[col].notna(), alternative.notna())
            panel[col] = alternative
        panel.to_csv(OUT / f'equal_station_lag{lag}.csv.gz')


def run(variant):
    torch.set_num_threads(1)
    keep = [col for col in WEATHER if col not in VARIANTS[variant]]
    if variant == 'equal_stations':
        one, three = [OUT / f'equal_station_lag{lag}.csv.gz' for lag in [1, 3]]
    else:
        one, three = [root / ITEM / 'release.csv.gz' for root in [BASE, LAG3]]
    rows, _, matrix = prepare_release(one, keep)
    lag3 = pd.read_csv(three, parse_dates=[DATE], float_precision='round_trip').set_index(DATE)
    rows[keep] = lag3[keep].reindex(rows[DATE]).to_numpy()
    blocks = []
    for start in pd.date_range('2021-01-01', '2026-10-01', freq='QS'):
        fit = rows[rows.resolved_at.lt(start)]
        query = rows[rows[DATE].ge(start) & rows[DATE].lt(start + pd.DateOffset(months=3))]
        assert fit.resolved_at.max() < query[DATE].min()
        train, test = fno.normalized(matrix, fit.feature_index, query.feature_index)
        fscore, fq = fno.fit(train, test, fit.y_current.to_numpy(), query.current_cut.to_numpy(), 'quantile', return_quantiles=True)
        lscore, lq = base.fit_lgb(fit, query, list(lgb.FEATURES) + keep, return_quantiles=True)
        fprices = extract(query, 'origin_price', fq)
        lprices = extract(query, 'prior_high', lq)
        out = query[IDS + ['endpoint_price']].copy()
        out['blend'] = (fscore + lscore) / 2
        for model, forecasts in [('fno', fprices), ('lgb', lprices), ('blend', (fprices + lprices) / 2)]:
            for q, values in zip([10, 50, 90], forecasts.T, strict=True):
                out[f'{model}_q{q}'] = values
        blocks.append(out)
    scores = pd.concat(blocks, ignore_index=True)
    evaluated = []
    for year in range(2022, 2027):
        jan = pd.Timestamp(year, 1, 1)
        hist = scores[scores[DATE].dt.year.eq(year-1)&scores.resolved_at.lt(jan)]
        current = scores[scores[DATE].dt.year.eq(year)].copy()
        cut = model_cuts(hist, ['blend'])['blend'][ITEM]
        assert hist.loc[hist.spike_label.eq(0), 'blend'].ge(cut).mean() <= .100000001
        current['alert_blend'] = current.blend.ge(cut)
        evaluated.append(current)
    result = pd.concat(evaluated, ignore_index=True)
    result.to_csv(OUT / f'{variant}.csv', index=False)
    print(variant, 'done', flush=True)
    return variant, result


def main():
    OUT.mkdir(exist_ok=False)
    equal_station_files()
    ref = pd.read_csv(PRICE_RESULTS / f'{ITEM}_price_predictions.csv', parse_dates=[DATE, 'resolved_at'])
    summary = []
    with ProcessPoolExecutor(4, mp_context=multiprocessing.get_context('spawn')) as pool:
        for variant, data in pool.map(run, VARIANTS):
            pd.testing.assert_frame_equal(ref[IDS], data[IDS])
            np.testing.assert_allclose(ref.endpoint_price, data.endpoint_price)
            scores = base.metric(data, 'blend', data.blend)
            for model in ['fno', 'lgb', 'blend']:
                baseline = ref[f'{model}_weather_q50']
                losses = np.abs(data.endpoint_price - data[f'{model}_q50']) - np.abs(data.endpoint_price - baseline)
                stats = metrics(data, model)
                stats.update(difference_interval(data, losses, 'mae'))
                if model == 'blend':
                    stats.update({key: scores[key] for key in ['ap', 'tp', 'fp', 'episodes']})
                summary.append(dict(variant=variant, **stats))
    table = pd.DataFrame(summary)
    table.to_csv(OUT / 'comparison.csv', index=False)
    print(table.to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
