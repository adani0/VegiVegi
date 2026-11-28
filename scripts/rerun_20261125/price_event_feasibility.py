"""Count alternative price events and screen locally available wholesale series."""
from pathlib import Path
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'model_results/price_event_feasibility_20261128'
SOURCE = ROOT / 'model_results/rerun_20261125_v01'
CROPS = ('배추', '무', '양파', '대파')
CANDIDATES = ('토마토', '오이', '호박', '시금치', '감자', '상추', '풋고추', '마늘', '당근')
STARTS = pd.period_range('2024Q4', '2025Q4', freq='Q')
ITEM, DATE, MARKET = '품목명', '경매일자', '도매시장코드'
PRICE, VOLUME, VALUE = '가격_원kg', '거래물량_kg', '거래금액_원'


def aggregate_raw():
    raw = ROOT / 'data/raw'
    key = [DATE, MARKET, ITEM]
    files = sorted((raw / 'wholesale_transactions').glob('*.csv'))
    latest = [pd.read_csv(path, encoding='cp949', usecols=key + ['변경총물량', '경매낙찰총금액'],
                          parse_dates=[DATE]).rename(columns={'변경총물량': VOLUME, '경매낙찰총금액': VALUE})
              for path in files]
    current = pd.concat(latest, ignore_index=True)
    history = pd.read_csv(raw / 'historical_20240731_version.csv', encoding='utf-8-sig',
                          usecols=key + ['물량', '낙찰금액'], parse_dates=[DATE])
    history = history[history[DATE] < current[DATE].min()].rename(columns={'물량': VOLUME, '낙찰금액': VALUE})
    rows = pd.concat([history, current], ignore_index=True)
    daily = rows.groupby(key, as_index=False)[[VOLUME, VALUE]].sum()
    valid = daily[daily[VOLUME].gt(0) & daily[VALUE].gt(0)]
    national = valid.groupby([ITEM, DATE], as_index=False).agg({VOLUME: 'sum', VALUE: 'sum', MARKET: 'nunique'})
    national[PRICE] = national[VALUE] / national[VOLUME]
    return national


def label_series(group, horizon, kind):
    group = group.sort_values(DATE).reset_index(drop=True).copy()
    future = group[PRICE].shift(-horizon)
    if kind == 'within':
        follow = pd.concat([group[PRICE].shift(-i) for i in range(1, horizon+1)], axis=1)
        future = follow.max(axis=1, skipna=False)
    group['return'] = future / group[PRICE] - 1
    group['target_end'] = group[DATE].shift(-horizon)
    return group.dropna(subset=['return', 'target_end'])


def partitions(labels):
    for quarter in STARTS:
        yield str(quarter), labels[(labels[DATE] >= quarter.start_time) & (labels.target_end <= quarter.end_time)]
    yield '2026H1', labels[labels[DATE].ge('2026-01-01') & labels.target_end.le('2026-06-30')]


def counts(item, labels, horizon, kind, thresholds):
    for period, g in partitions(labels):
        for rate in thresholds:
            y = g['return'].ge(rate)
            starts = int((y & (~y.shift(fill_value=False) | g.index.to_series().diff().ne(1))).sum())
            nonoverlapping = 0
            last_end = -1
            for origin in g.index[y]:
                if origin > last_end:
                    nonoverlapping += 1
                    last_end = origin + horizon
            yield dict(item=item, period=period, horizon=horizon, kind=kind, threshold=rate,
                       origins=len(g), positives=int(y.sum()), positive_runs=starts, nonoverlapping=nonoverlapping,
                       prevalence=float(y.mean()) if len(g) else None)


def main():
    OUT.mkdir(exist_ok=True)
    official = pd.read_csv(SOURCE / 'national_prices.csv', parse_dates=[DATE])
    data = aggregate_raw()
    target = official.merge(data, on=[ITEM, DATE], suffixes=('_old', '_scan'), validate='one_to_one')
    discrepancy = (target[PRICE+'_old']-target[PRICE+'_scan']).abs().max()
    if len(target) != len(official) or discrepancy > 1e-6:
        raise ValueError(f'Raw aggregation differs from previously used four-crop prices: {discrepancy}')
    existing, screen = [], []
    for item, g in data.groupby(ITEM, sort=False):
        if item in CROPS or item in CANDIDATES:
            for kind in ('endpoint', 'within'):
                existing.extend(counts(item, label_series(g, 7, kind), 7, kind, (.10,.15,.20)))
        # Restrict the scan to frequently traded commodities before comparing event counts.
        if int(g[MARKET].median()) < 10:
            continue
        parts = list(counts(item, label_series(g, 7, 'endpoint'), 7, 'endpoint', (.20,)))
        if min(row['origins'] for row in parts[:-1]) < 55 or parts[-1]['origins'] < 130:
            continue
        screen.append(dict(item=item, median_markets=float(g[MARKET].median()),
                           past_positives=sum(p['positives'] for p in parts[:-1]),
                           past_positive_runs=sum(p['positive_runs'] for p in parts[:-1]),
                           past_min_quarter_positives=min(p['positives'] for p in parts[:-1]),
                           test_positives=parts[-1]['positives'], test_origins=parts[-1]['origins'],
                           test_positive_runs=parts[-1]['positive_runs']))
    d = pd.DataFrame(existing)
    d.to_csv(OUT / 'threshold_by_quarter.csv', index=False, encoding='utf-8-sig')
    summary = d.assign(split=d.period.where(d.period.eq('2026H1'), '2024Q4-2025Q4')).groupby(
        ['item','kind','threshold','split'], as_index=False)[['origins','positives','positive_runs','nonoverlapping']].sum()
    summary['prevalence'] = summary.positives / summary.origins
    summary.to_csv(OUT / 'threshold_summary.csv', index=False, encoding='utf-8-sig')
    candidates = pd.DataFrame(screen).sort_values(['past_positives', 'past_positive_runs'], ascending=False)
    candidates.to_csv(OUT / 'local_commodity_screen.csv', index=False, encoding='utf-8-sig')
    print('Raw aggregate matched:', len(target), 'rows, max absolute price difference', discrepancy)
    print(summary[summary.item.isin(CROPS)].to_string(index=False))
    print(candidates.head(22).to_string(index=False))


if __name__ == '__main__':
    main()
