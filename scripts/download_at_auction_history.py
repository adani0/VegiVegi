"""Download aT settlement transactions for the four study crops and 32 study markets."""

import argparse
import csv
from datetime import date, timedelta
from gzip import compress
import io
import os
from pathlib import Path
import sqlite3
from urllib.request import build_opener
from xml.etree import ElementTree

from download_epis_auction_history import CROPS, NoRedirect, OUT, fetch_xml_page


GRID = 'Grid_20240625000000000655_1'
PAGE_SIZE = 1000
FIELDS = (
    'ROW_NUM', 'SALEDATE', 'WHSALCD', 'CMPCD', 'SEQ', 'NO1', 'NO2', 'MEJANG', 'MMCD',
    'LARGE', 'MID', 'SMALL', 'CMPGOOD', 'PUMNAME', 'GOODNAME', 'DANQ', 'DANCD',
    'POJCD', 'SIZECD', 'LVCD', 'QTY', 'COST', 'TOTQTY', 'TOTAMT', 'SBIDTIME',
)


def save_query(db, opener, key, day, market, markets):
    query = (day, market)
    state = db.execute('SELECT source_total, done FROM queries WHERE day=? AND market=?', query).fetchone()
    if state and state[1]:
        return
    params = {'SALEDATE': day}
    if market:
        params['WHSALCD'] = market
    expected = state[0] if state else None
    first = db.execute('SELECT coalesce(max(last_row), 0) + 1 FROM pages WHERE day=? AND market=?', query).fetchone()[0]
    while expected is None or first <= expected:
        last = first + PAGE_SIZE - 1
        if expected is not None:
            last = min(last, expected)
        total, rows, _ = fetch_xml_page(opener, key, GRID, params, first, last)
        if expected is not None and total != expected:
            raise RuntimeError(f'Source total changed for {day}, {market or "all markets"}')
        expected = total
        kept = []
        for number, row in enumerate(rows, start=first):
            code = row.findtext('WHSALCD')
            if row.findtext('SALEDATE') != day or row.findtext('ROW_NUM') != str(number) or (market and code != market):
                raise RuntimeError(f'Unexpected source row in {day}, {market or "all markets"}, page {first}')
            if code in markets and row.findtext('PUMNAME', '').strip() in CROPS:
                kept.append([row.findtext(name) for name in FIELDS])
        buffer = io.StringIO(newline='')
        csv.writer(buffer).writerows(kept)
        end = first + len(rows) - 1
        done = end == total
        with db:
            db.execute('INSERT OR IGNORE INTO queries VALUES (?, ?, ?, 0)', (*query, total))
            db.execute('INSERT INTO pages VALUES (?, ?, ?, ?, ?, ?, ?)',
                       (*query, first, end, len(rows), len(kept), compress(buffer.getvalue().encode(), mtime=0)))
            if done:
                scanned, saved = db.execute('SELECT sum(scanned), sum(saved) FROM pages WHERE day=? AND market=?', query).fetchone()
                if scanned != total:
                    raise RuntimeError(f'Incomplete page sequence for {day}, {market or "all markets"}')
                db.execute('UPDATE queries SET done=1 WHERE day=? AND market=?', query)
        if done:
            print(f'{day} {market or "all markets"} scanned {total}, saved {saved}', flush=True)
        elif (first - 1) % (10 * PAGE_SIZE) == 0:
            print(f'{day} {market or "all markets"} scanned {end}/{expected}', flush=True)
        first = end + 1
        if done:
            break


def download(args, key):
    with (OUT / 'epis_market_names.csv').open(encoding='utf-8-sig', newline='') as handle:
        markets = {row['study_code'] for row in csv.DictReader(handle)}
    if len(markets) != 32 or any(code not in markets for code in args.market):
        raise ValueError('Expected the official 32-market mapping and a matching market code')
    path = OUT / ('at_raw_market_checks.sqlite3' if args.market else 'at_raw.sqlite3')
    opener = build_opener(NoRedirect())
    with sqlite3.connect(path) as db:
        db.executescript('''
            CREATE TABLE IF NOT EXISTS queries (
                day TEXT, market TEXT, source_total INTEGER, done INTEGER,
                PRIMARY KEY (day, market)
            );
            CREATE TABLE IF NOT EXISTS pages (
                day TEXT, market TEXT, first_row INTEGER, last_row INTEGER,
                scanned INTEGER, saved INTEGER, csv_gzip BLOB,
                PRIMARY KEY (day, market, first_row)
            );
        ''')
        for offset in range((args.end - args.start).days + 1):
            day = (args.end - timedelta(days=offset)).strftime('%Y%m%d')
            for market in dict.fromkeys(args.market or ['']):
                save_query(db, opener, key, day, market, markets)
    print(path, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start', type=date.fromisoformat, default=date(2020, 1, 1))
    parser.add_argument('--end', type=date.fromisoformat, default=date(2023, 12, 31))
    parser.add_argument('--market', action='append', default=[], help='Optional old market code, repeatable')
    parser.add_argument('--key-file', type=Path)
    args = parser.parse_args()
    if not date(2020, 1, 1) <= args.start <= args.end <= date(2023, 12, 31):
        parser.error('Choose dates within 2020–2023 in chronological order')
    key = (args.key_file.read_text(encoding='utf-8-sig') if args.key_file else os.environ.get('EPIS_API_KEY', '')).strip()
    if not key or key == 'sample':
        parser.error('A personal key approved for the aT raw API is required')
    try:
        download(args, key)
    except (RuntimeError, ValueError, ElementTree.ParseError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
