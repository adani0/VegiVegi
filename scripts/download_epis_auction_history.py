"""Download and resume EPIS transaction XML for selected dates, markets and crops."""

import argparse
from csv import DictReader
from datetime import date, timedelta
from gzip import compress
import os
from pathlib import Path
import sqlite3
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlencode
from urllib.request import HTTPRedirectHandler, build_opener
from xml.etree import ElementTree


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data/historical_auction_2015_2023'
API = 'http://211.237.50.150:7080/openapi'
GRID = 'Grid_20151127000000000311_1'
CROPS = ('배추', '무', '양파', '대파')


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def fetch_xml_page(opener, key, grid, params, first, last):
    url = f'{API}/{quote(key, safe="")}/xml/{grid}/{first}/{last}?{urlencode(params)}'
    for attempt in range(3):
        time.sleep(0.25 + attempt)
        try:
            with opener.open(url, timeout=35) as response:
                raw = response.read()
            break
        except HTTPError as error:
            if error.code not in (429, 500, 502, 503, 504) or attempt == 2:
                raise RuntimeError(f'HTTP {error.code}') from None
        except (TimeoutError, URLError):
            if attempt == 2:
                raise RuntimeError('Could not reach the EPIS endpoint') from None
    root = ElementTree.fromstring(raw)
    code = root.findtext('result/code') or root.findtext('code')
    if code != 'INFO-000':
        safe_code = code if code and code.replace('-', '').isalnum() else 'unrecognized'
        raise RuntimeError(f'EPIS response code {safe_code}')
    total = int(root.findtext('totalCnt'))
    rows = root.findall('row')
    if len(rows) != max(0, min(last, total) - first + 1):
        raise RuntimeError(f'Unexpected row count {len(rows)} for {first}–{last}, total {total}')
    return total, rows, raw


def read_page(opener, key, query, first, last):
    day, market, crop = query
    params = {'DELNG_DE': day, 'WHSAL_MRKT_NM': market, 'STD_PRDLST_NEW_NM': crop}
    total, rows, raw = fetch_xml_page(opener, key, GRID, params, first, last)
    for row in rows:
        if (row.findtext('DELNG_DE'), row.findtext('WHSAL_MRKT_NM'), row.findtext('STD_PRDLST_NEW_NM')) != query:
            raise RuntimeError('Response date, market or crop differs from request')
    return total, len(rows), compress(raw, mtime=0)


def download(args, key, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(path) as db:
        db.executescript('''
            CREATE TABLE IF NOT EXISTS pages (
                day TEXT NOT NULL, market TEXT NOT NULL, crop TEXT NOT NULL,
                first_row INTEGER NOT NULL, rows INTEGER NOT NULL, raw_gzip BLOB NOT NULL,
                PRIMARY KEY (day, market, crop, first_row)
            );
            CREATE TABLE IF NOT EXISTS completed (
                day TEXT NOT NULL, market TEXT NOT NULL, crop TEXT NOT NULL,
                reported_total INTEGER NOT NULL, downloaded INTEGER NOT NULL,
                PRIMARY KEY (day, market, crop)
            );
        ''')
        opener = build_opener(NoRedirect())
        page_size = 5 if args.sample else 1000
        for offset in range((args.end - args.start).days + 1):
            day = (args.start + timedelta(days=offset)).strftime('%Y%m%d')
            for market in dict.fromkeys(args.market):
                for crop in dict.fromkeys(args.item or CROPS):
                    query = day, market, crop
                    if db.execute('SELECT 1 FROM completed WHERE day=? AND market=? AND crop=?', query).fetchone():
                        continue
                    total, count, raw = read_page(opener, key, query, 1, page_size)
                    first_page = (*query, 1, count, raw)
                    with db:
                        db.execute('INSERT INTO pages VALUES (?, ?, ?, ?, ?, ?)', first_page)
                        if not args.sample:
                            for first in range(page_size + 1, total + 1, page_size):
                                current_total, size, raw = read_page(opener, key, query, first, min(total, first + page_size - 1))
                                if current_total != total:
                                    raise RuntimeError(f'Row total changed during download for {query}')
                                db.execute('INSERT INTO pages VALUES (?, ?, ?, ?, ?, ?)', (*query, first, size, raw))
                                count += size
                            if count != total:
                                raise RuntimeError(f'Incomplete download for {query}')
                        db.execute('INSERT INTO completed VALUES (?, ?, ?, ?, ?)', (*query, total, count))
                    print(day, market, crop, f'{count}/{total}', flush=True)
    print(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start', type=date.fromisoformat, default=date(2015, 1, 1))
    parser.add_argument('--end', type=date.fromisoformat, default=date(2023, 12, 31))
    markets = parser.add_mutually_exclusive_group(required=True)
    markets.add_argument('--market', action='append', help='Exact market name used by EPIS, repeatable')
    markets.add_argument('--market-file', type=Path, help='CSV with an official_legacy_name column')
    parser.add_argument('--item', choices=CROPS, action='append', help='Repeatable, defaults to all four crops')
    parser.add_argument('--sample', action='store_true', help='Public five-row-per-query sample, limited to one date')
    parser.add_argument('--key-file', type=Path, help='File containing only the API key. Otherwise read EPIS_API_KEY.')
    args = parser.parse_args()
    if not date(2015, 1, 1) <= args.start <= args.end <= date(2023, 12, 31):
        parser.error('Choose dates within 2015–2023 in chronological order')
    if args.sample and args.start != args.end:
        parser.error('Select a single date for public sampling')
    key = 'sample' if args.sample else (
        args.key_file.read_text(encoding='utf-8-sig').strip() if args.key_file else os.environ.get('EPIS_API_KEY', '').strip()
    )
    if not args.sample and (not key or key == 'sample'):
        parser.error('A personal EPIS API key is required for full pages')
    try:
        if args.market_file:
            with args.market_file.open(encoding='utf-8-sig', newline='') as handle:
                reader = DictReader(handle)
                if 'official_legacy_name' not in (reader.fieldnames or ()):
                    parser.error('--market-file requires the official_legacy_name column')
                args.market = [row['official_legacy_name'].strip() for row in reader]
            if not args.market or not all(args.market):
                parser.error('--market-file contains missing market names')
        download(args, key, OUT / ('epis_public_sample.sqlite3' if args.sample else 'epis_raw.sqlite3'))
    except (RuntimeError, ValueError, ElementTree.ParseError) as error:
        parser.exit(1, f'{error}\n')


if __name__ == '__main__':
    main()
