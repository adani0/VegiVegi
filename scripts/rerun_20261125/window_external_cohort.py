"""Frozen origins for the extended-history FNO and Qwen comparison."""
from pathlib import Path

import pandas as pd


DATE = '경매일자'
KEYS = ['item', DATE]
PRICE = '가격_원kg'
VOLUME = '거래물량_kg'
TEST_START = pd.Timestamp('2026-07-01')
WINDOW = pd.Timedelta(days=9)
ROOT = Path(__file__).resolve().parents[2]


def origins(archive, data, endpoint_days=None):
    past = pd.read_csv(archive/'past_predictions.csv', parse_dates=[DATE], float_precision='round_trip')
    test = pd.read_csv(archive/'test_predictions.csv', parse_dates=[DATE], float_precision='round_trip')
    if (len(past), len(test), int(test.spike_label.sum())) != (832, 476, 137):
        raise ValueError('Unexpected reference cohort')
    common = pd.concat([past.assign(split='past'), test.assign(split='test')], ignore_index=True)
    info = common[KEYS+['fold','split','spike_label']].merge(
        data[KEYS+['ifs_available']],on=KEYS,how='left',validate='one_to_one')
    info['resolved_at'] = info[DATE]+WINDOW
    if not info.loc[info.split.eq('past'),'resolved_at'].lt(TEST_START).all():
        raise ValueError('Past calibration includes an outcome resolved on or after the test start')
    if info.ifs_available.isna().any():
        raise ValueError('Joined panel does not include the original origin dates')
    for _, panel in data.groupby('item'):
        item = panel.item.iloc[0]
        prices = panel.set_index(DATE)[PRICE].sort_index()
        issued = info[info.item.eq(item)]
        for origin, label in zip(issued[DATE], issued.spike_label,strict=True):
            window = prices.loc[origin+pd.Timedelta(days=5):origin+WINDOW]
            if not len(window) or prices.index.max()<origin+WINDOW or (window.max()>=1.20*prices.loc[origin])!=bool(label):
                raise ValueError(f'Original target did not reproduce: {item}, {origin}')
    if endpoint_days is not None:
        info = add_endpoint(info, data, endpoint_days)
        info = info.loc[info.endpoint_price.notna()].copy()
        info['spike_window'] = info.spike_label
        info['spike_label'] = info.endpoint_spike.astype(int)
        info['resolved_at'] = info[DATE] + pd.Timedelta(days=endpoint_days)
    return info


def add_endpoint(rows, panel, days):
    prices = panel[KEYS + [PRICE]]
    ahead = prices.rename(columns={PRICE: 'endpoint_price'}).copy()
    ahead[DATE] = ahead[DATE] - pd.Timedelta(days=days)
    key_order = rows.index
    expanded = rows.merge(prices.rename(columns={PRICE:'origin_price'}), on=KEYS, validate='one_to_one')
    expanded = expanded.merge(ahead, on=KEYS, how='left', validate='one_to_one')
    if len(expanded) != len(rows) or not expanded[KEYS].reset_index(drop=True).equals(rows[KEYS].reset_index(drop=True)):
        raise ValueError('The exact-day lookup changed origin dates')
    expanded.index = key_order
    expanded['endpoint_spike'] = expanded.endpoint_price.ge(1.2 * expanded.origin_price)
    return expanded


def read_panel(path):
    data=pd.read_csv(path,parse_dates=[DATE,'report_available_date','origin_observation_date'],
                     float_precision='round_trip').sort_values(KEYS)
    if data.duplicated(KEYS).any():
        raise ValueError('The item/date key must be unique')
    if not data.report_available_date.le(data[DATE]).all() or not data.origin_observation_date.le(data[DATE]).all():
        raise ValueError('Panel includes unavailable external facts')
    return data


def load_groups(path):
    import json
    return json.loads(path.with_name('manifest.json').read_text(encoding='utf-8'))['feature_groups']

