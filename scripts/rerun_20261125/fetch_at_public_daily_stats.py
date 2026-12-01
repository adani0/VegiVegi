"""Archive the public aT daily statistics, using the site's five-day date range."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from html import unescape
from pathlib import Path
import re
import time
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd


URL = 'https://at.agromarket.kr/domeinfo/statsDay.do'
CODES = {'배추': ('10', '01'), '무': ('11', '01'), '양파': ('12', '01'), '대파': ('12', '02')}


def pages(start, end):
    while start <= end:
        finish = min(end, start + timedelta(days=4))
        yield start, finish
        start = finish + timedelta(days=1)


def get_page(item, start, end, file):
    if file.is_file():
        return file.read_text(encoding='utf-8')
    large, mid = CODES[item]
    query = urlencode(dict(startDate=start, endDate=end, largeCd=large, midCd=mid))
    request = Request(f'{URL}?{query}', headers={'User-Agent': 'agri-price-research daily statistics'})
    for attempt in range(3):
        try:
            with urlopen(request, timeout=25) as response:
                page = response.read().decode('utf-8')
            return page
        except (OSError, TimeoutError):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def rows(item, start, end, page, *, allow_blank_days=False, signed_totals=False):
    for table in re.findall(r'<table\b[^>]*>.*?</table>', page, re.DOTALL | re.IGNORECASE):
        if 'table_type_sub' not in table or '거래물량(kg)' not in table:
            continue
        cells = [[unescape(re.sub(r'<[^>]+>', '', cell)).strip() for cell in re.findall(r'<t[dh]\b[^>]*>(.*?)</t[dh]>', line, re.DOTALL)]
                 for line in re.findall(r'<tr\b[^>]*>(.*?)</tr>', table, re.DOTALL)]
        indexed = {line[0]: line[1:] for line in cells if line}
        for day, volume, amount in zip(indexed['항목'], indexed['거래물량(kg)'], indexed['거래금액(원)'], strict=True):
            origin = date.fromisoformat(str(day))
            if not start <= origin <= end:
                raise ValueError('The server returned a date outside the requested range')
            if allow_blank_days and not volume and not amount:
                continue
            volume = float(volume.replace(',', ''))
            amount = float(amount.replace(',', ''))
            valid_price = volume > 0 and amount > 0
            if valid_price or (signed_totals and (volume or amount)):
                yield dict(item=item, 경매일자=origin, 거래물량_kg=volume, 거래금액_원=amount,
                           가격_원kg=amount/volume if valid_price else float('nan'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start', required=True, type=date.fromisoformat)
    parser.add_argument('--end', required=True, type=date.fromisoformat)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    raw = args.out / 'raw_html'
    raw.mkdir(exist_ok=True)
    def fetch(job):
        start, end, item = job
        file = raw / f'{start}_{end}_{item}.html'
        page = get_page(item, start, end, file)
        result = list(rows(item, start, end, page))
        if not result:
            raise ValueError(f'Could not parse the aT table for {item} from {start} to {end}')
        if not file.exists():
            file.write_text(page, encoding='utf-8')
            time.sleep(.30)
        return result

    data = []
    jobs = [(start, end, item) for start, end in pages(args.start, args.end) for item in CODES]
    with ThreadPoolExecutor(max_workers=2) as queue:
        for index, batch in enumerate(queue.map(fetch, jobs), start=1):
            data.extend(batch)
            if index % 40 == 0 or index == len(jobs):
                print(f'{index}/{len(jobs)} pages, {len(data)} daily observations', flush=True)
    frame = pd.DataFrame(data).sort_values(['item', '경매일자'])
    if frame.duplicated(['item', '경매일자']).any():
        raise ValueError('Duplicate item/date in public statistics')
    frame.to_csv(args.out / 'at_daily.csv', index=False, encoding='utf-8-sig')


if __name__ == '__main__':
    main()
