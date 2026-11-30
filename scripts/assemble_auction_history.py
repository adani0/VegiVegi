"""Combine validated aT snapshots and summarize trade-level archive coverage."""

import argparse
import csv
from datetime import date
import hashlib
import json
from pathlib import Path
import sqlite3

import pandas as pd


DATE = '경매일자'
ITEMS = {'배추', '무', '양파', '대파'}
START, END = '2018-01-01', '2023-12-31'


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assemble(sources, out):
    known = None
    end = pd.Timestamp(START) - pd.Timedelta(days=1)
    notes = []
    for folder in sources:
        metadata = json.loads((folder / 'collection.json').read_text(encoding='utf-8'))
        if pd.Timestamp(metadata['first']) > end + pd.Timedelta(days=1):
            raise ValueError(f'The requested date ranges do not meet: {folder}')
        if not metadata['checked_overlap'] or metadata['checked_overlap'] != metadata['equal_overlap']:
            raise ValueError(f'The source failed its download-time overlap audit: {folder}')
        path = folder / 'at_daily.csv'
        batch = pd.read_csv(path, parse_dates=[DATE], float_precision='round_trip')
        if batch.duplicated(['item', DATE]).any() or set(batch.item) != ITEMS:
            raise ValueError(f'Unexpected item/date keys in {folder}')
        row_count = batch[DATE].le(END).sum()
        notes.append(dict(file=str(path), sha256=file_hash(path), rows_through_2023=int(row_count),
                          first=metadata['first'], last=metadata['last']))
        if known is None:
            known = batch
        else:
            overlap = batch[DATE].between(known[DATE].min(), known[DATE].max())
            first, last = batch.loc[overlap, DATE].agg(['min', 'max'])
            left = known[known[DATE].between(first, last)].sort_values(['item', DATE]).reset_index(drop=True)
            right = batch[overlap].sort_values(['item', DATE]).reset_index(drop=True)
            if left.empty or not left.equals(right):
                raise ValueError(f'Adjacent snapshots disagree: {folder}')
            known = pd.concat([known, batch[~overlap]], ignore_index=True)
        end = max(end, pd.Timestamp(metadata['last']))
    if end < pd.Timestamp(END):
        raise ValueError('The requested range has not been fetched')

    full = known[known[DATE].between(START, END)].sort_values(['item', DATE])
    coverage = full.groupby([full[DATE].dt.to_period('M').rename('month'), 'item']).agg(
        n=(DATE, 'size'), first=(DATE, 'min'), last=(DATE, 'max')).reset_index()
    expected = set(pd.period_range(START, END, freq='M'))
    for item, group in coverage.groupby('item'):
        if set(group.month) != expected:
            raise ValueError(f'Missing calendar months for {item}')
    out.mkdir(parents=True, exist_ok=True)
    full.to_csv(out / 'at_daily.csv', index=False, encoding='utf-8-sig')
    coverage.to_csv(out / 'monthly_counts.csv', index=False, encoding='utf-8-sig')
    annual = full.groupby([full[DATE].dt.year.rename('year'), 'item']).size().rename('n')
    annual.to_csv(out / 'annual_counts.csv', encoding='utf-8-sig')
    (out / 'sources.json').write_text(json.dumps(dict(sources=notes, observations=len(full)), indent=2) + '\n',
                                     encoding='utf-8')
    print(annual.unstack().to_string(), flush=True)
    print(f'{len(full)} aggregate observations', flush=True)


def raw_audit(root):
    with (root / 'epis_market_names.csv').open(encoding='utf-8-sig', newline='') as fp:
        markets = {row['official_legacy_name'] for row in csv.DictReader(fp)}
    expected = len(markets) * len(ITEMS)
    queries = {
        'EPIS': ('epis_raw.sqlite3', '''
            SELECT day, count(*) = ?, sum(downloaded)
            FROM completed GROUP BY day
        ''', (expected,)),
        'aT': ('at_raw.sqlite3', '''
            SELECT q.day, q.done, coalesce(sum(p.saved), 0)
            FROM queries AS q
            LEFT JOIN pages AS p ON q.day = p.day AND q.market = p.market
            WHERE q.market = '' GROUP BY q.day
        ''', ()),
    }
    rows = []
    for agency, (filename, query, parameters) in queries.items():
        path = (root / filename).absolute()
        with sqlite3.connect(f'{path.as_uri()}?mode=ro', uri=True, timeout=20) as db:
            for day, complete, downloaded in db.execute(query, parameters):
                y, m, d = int(day[:4]), int(day[4:6]), int(day[6:])
                rows.append(dict(agency=agency, day=date(y, m, d), year=y,
                                 complete=bool(complete), transactions=downloaded))
    daily = pd.DataFrame(rows).sort_values(['agency', 'day'])
    full = daily[daily.complete]
    report = daily.groupby(['agency', 'year']).agg(query_dates=('day', 'size'), completed_dates=('complete', 'sum'))
    totals = full.groupby(['agency', 'year']).agg(
        transactions_completed_dates=('transactions', 'sum'), first_complete_date=('day', 'min'),
        last_complete_date=('day', 'max'), nonempty_completed_dates=('transactions', lambda t: int(t.gt(0).sum()))
    )
    summary = report.join(totals)
    for column in ('transactions_completed_dates', 'nonempty_completed_dates'):
        summary[column] = summary[column].astype('Int64')
    daily.to_csv(root / 'raw_coverage_daily.csv', index=False, encoding='utf-8-sig')
    summary.to_csv(root / 'raw_coverage_annual.csv', encoding='utf-8-sig')
    print(summary.to_string(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, action='append', default=[])
    parser.add_argument('--out', type=Path)
    parser.add_argument('--raw', type=Path)
    args = parser.parse_args()
    if bool(args.input) != bool(args.out) or not (args.raw or args.out):
        parser.error('Supply --input and --out together, --raw, or both')
    if args.out:
        assemble(args.input, args.out)
    if args.raw:
        raw_audit(args.raw)


if __name__ == '__main__':
    main()

