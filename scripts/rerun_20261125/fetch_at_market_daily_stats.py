"""Download public aT daily statistics for each market in the study panel."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, timedelta
import gzip
from pathlib import Path
from threading import local
from time import sleep

from bs4 import BeautifulSoup
import pandas as pd
import requests

from fetch_at_public_daily_stats import CODES, URL, pages, rows


DATE = '경매일자'
MARKET = '도매시장코드'
NAME = '도매시장명'
ITEM = '품목명'
OUTPUT = [DATE, MARKET, NAME, ITEM, '거래물량_kg', '거래금액_원', '가격_원kg']
CONNECTION = local()
BULK_URL = 'https://at.agromarket.kr/domeinfo/marketTrade.do'


def get(a, b, market, crop, directory):
    path = directory / f'{a}_{b}_{market}_{crop}.html.gz'
    if path.exists():
        return gzip.decompress(path.read_bytes()).decode('utf-8')
    large, mid = CODES[crop]
    if not hasattr(CONNECTION, 'session'):
        CONNECTION.session = requests.Session()
        CONNECTION.session.headers['User-Agent'] = 'agri-price-research daily statistics'
    params = dict(startDate=a.isoformat(), endDate=b.isoformat(), whsalCd=market, largeCd=large, midCd=mid)
    for attempt in range(4):
        try:
            response = CONNECTION.session.get(URL, params=params, timeout=(8, 18))
            response.raise_for_status()
            html = response.content.decode('utf-8')
            if 'table_type_sub' not in html and '조회된 데이터' not in html and '데이터가 없습니다' not in html:
                raise ValueError('Official response lacked a statistics table or no-trade message')
            temporary = path.with_suffix('.part')
            temporary.write_bytes(gzip.compress(response.content, compresslevel=4))
            temporary.replace(path)
            return html
        except (requests.RequestException, ValueError):
            if attempt == 3:
                raise
            sleep(2 ** attempt)


def fallback(day, name, crop, directory):
    """Read one market's total from aT's all-market view for the same day."""
    large, mid = CODES[crop]
    stamp = day.isoformat()
    path = directory / f'{stamp}_{crop}.html.gz'
    params = dict(startDate=stamp, endDate=stamp, largeCd=large, midCd=mid)
    if path.exists():
        content = gzip.decompress(path.read_bytes())
    else:
        for attempt in range(4):
            try:
                response = requests.get(BULK_URL, params=params, timeout=(8, 15))
                response.raise_for_status()
                content = response.content
                break
            except requests.RequestException:
                if attempt == 3:
                    raise
                sleep(2 ** attempt)
    page = BeautifulSoup(content.decode('utf-8'), 'html.parser')
    if any(page.select_one(f'input[name="{key}Before"]') is None or
           page.select_one(f'input[name="{key}Before"]').get('value') != value for key, value in params.items()):
        raise ValueError('The all-market page did not confirm the requested day and crop')
    path.write_bytes(gzip.compress(content, compresslevel=4))
    short_name = name.removesuffix('도매시장').removesuffix('도매')
    values = []
    for table in page.select('table.table_type_sub'):
        cells = [[cell.get_text(strip=True) for cell in tr.select('th,td')] for tr in table.select('tr')]
        if len(cells) > 2 and cells[1][0] == short_name and cells[-1][0] == '합계':
            values.append(cells[-1][1:])
    if not values:
        return []
    if len(values) != 1:
        raise ValueError('The all-market page contains more than one matched market total')
    quantity, total = (float(value.replace(',', '')) for value in values[0])
    return [{DATE: day, '거래물량_kg': quantity, '거래금액_원': total, '가격_원kg': total / quantity}] if quantity > 0 and total > 0 else []


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start', required=True, type=date.fromisoformat)
    parser.add_argument('--end', required=True, type=date.fromisoformat)
    parser.add_argument('--markets', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    previous = pd.read_csv(args.markets, usecols=[MARKET, NAME], dtype={MARKET: str}).drop_duplicates(MARKET)
    market_names = previous.set_index(MARKET)[NAME].to_dict()
    archive = args.out / 'raw_html'
    archive.mkdir(parents=True, exist_ok=True)
    bulk = args.out / 'raw_all_market_fallback'
    bulk.mkdir(exist_ok=True)
    jobs = [(a, b, market, crop) for a, b in pages(args.start, args.end) for crop in CODES for market in market_names]

    def download(job):
        a, b, market, crop = job
        try:
            html = get(a, b, market, crop, archive)
            results = rows(crop, a, b, html, allow_blank_days=True)
        except requests.HTTPError:
            if a == b:
                results = fallback(a, market_names[market], crop, bulk)
            else:
                middle = a + (b - a) // 2
                return download((a, middle, market, crop)) + download((middle + timedelta(days=1), b, market, crop))
        return [dict(row, **{MARKET: market, NAME: market_names[market], ITEM: crop}) for row in results]

    retrieved, failures = [], []
    with ThreadPoolExecutor(max_workers=args.workers) as queue:
        requests_by_job = {queue.submit(download, job): job for job in jobs}
        for i, request in enumerate(as_completed(requests_by_job), 1):
            try:
                retrieved.extend(request.result())
            except (KeyError, ValueError, requests.RequestException) as error:
                failures.append((*requests_by_job[request], type(error).__name__))
            if i % 64 == 0 or i == len(jobs):
                print(f'{i}/{len(jobs)} responses; {len(retrieved)} observations; {len(failures)} failures', flush=True)
    pd.DataFrame(failures, columns=['start', 'end', MARKET, ITEM, 'error']).to_csv(args.out / 'failures.csv', index=False)
    if failures:
        raise SystemExit('Incomplete download. Rerun with the same output path to reuse the successful requests.')
    frame = pd.DataFrame(retrieved, columns=OUTPUT).sort_values([ITEM, DATE, MARKET])
    if frame.empty or frame.duplicated([ITEM, DATE, MARKET]).any():
        raise ValueError('No market observations or duplicate market-day keys')
    path = args.out / 'at_market_daily.csv'
    temporary = path.with_suffix('.part')
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


if __name__ == '__main__':
    main()
