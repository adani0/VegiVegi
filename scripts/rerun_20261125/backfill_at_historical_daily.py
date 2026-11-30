import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
import gzip
import json
from pathlib import Path
import re
from threading import local

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from fetch_at_public_daily_stats import CODES, URL, pages, rows

THREAD = local()
KEYS = ['item', '경매일자']
VALUES = ['거래물량_kg', '거래금액_원']


def session():
    if not hasattr(THREAD, 'client'):
        client = requests.Session()
        client.headers['User-Agent'] = 'agri-price-research historical daily statistics'
        client.mount('https://', HTTPAdapter(max_retries=Retry(
            total=4, backoff_factor=1., status_forcelist=(429, 500, 502, 503, 504)
        )))
        THREAD.client = client
    return THREAD.client


def fetch(job, archive):
    start, end, item = job
    file = archive / f'{start}_{end}_{item}.html.gz'
    cached = file.exists()
    if cached:
        page = gzip.decompress(file.read_bytes()).decode('utf-8')
    else:
        large, mid = CODES[item]
        reply = session().get(URL, params=dict(startDate=start, endDate=end, largeCd=large, midCd=mid), timeout=30)
        reply.raise_for_status()
        page = reply.content.decode('utf-8')
    tables = [table for table in re.findall(r'<table\b[^>]*>.*?</table>', page, re.DOTALL | re.IGNORECASE)
              if 'table_type_sub' in table and '거래물량(kg)' in table]
    if len(tables) != 1:
        raise ValueError(f'Expected one official daily statistics table: {job}')
    returned = re.findall(r'\b\d{4}-\d{2}-\d{2}\b', tables[0])
    expected = set(map(str, pd.date_range(start, end).date))
    if not returned or not set(returned).issubset(expected):
        raise ValueError(f'Returned dates differ from requested dates: {job}: {returned}')
    records = list(rows(item, start, end, page, allow_blank_days=True))
    if not cached:
        tmp = file.with_suffix('.tmp')
        tmp.write_bytes(gzip.compress(page.encode('utf-8'), compresslevel=4))
        tmp.replace(file)
    return records


def main():
    parser = argparse.ArgumentParser(description='Backfill official nationwide aT trading totals.')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--start', type=date.fromisoformat, required=True)
    parser.add_argument('--end', type=date.fromisoformat, required=True)
    args = parser.parse_args()
    archive = args.out / 'raw_html'
    archive.mkdir(parents=True, exist_ok=True)
    jobs = [(start, end, item) for start, end in pages(args.start, args.end) for item in CODES]
    records = []
    with ThreadPoolExecutor(max_workers=5) as pool:
        pending = [pool.submit(fetch, job, archive) for job in jobs]
        for index, task in enumerate(as_completed(pending), 1):
            records.extend(task.result())
            if index % 50 == 0 or index == len(jobs):
                print(f'{index}/{len(jobs)} pages, {len(records)} trading rows', flush=True)
    data = pd.DataFrame(records)
    data['경매일자'] = data['경매일자'].astype(str)
    data = data.sort_values(KEYS)
    if data.duplicated(KEYS).any() or set(data.item) != set(CODES):
        raise ValueError('Historical daily trade keys are invalid')
    reference = pd.read_csv(args.reference)
    overlap = data[data['경매일자'].ge(reference['경매일자'].min())]
    old = reference[reference['경매일자'].between(overlap['경매일자'].min(), overlap['경매일자'].max())]
    compare = old[KEYS + VALUES].merge(overlap[KEYS + VALUES], on=KEYS, how='outer', indicator=True,
                                       suffixes=('_reference', '_new'), validate='one_to_one')
    same = compare['_merge'].eq('both')
    for col in VALUES:
        same &= compare[f'{col}_reference'].eq(compare[f'{col}_new'])
    data.to_csv(args.out / 'at_daily.csv', index=False, encoding='utf-8-sig')
    compare.loc[~same].to_csv(args.out / 'overlap_differences.csv', index=False, encoding='utf-8-sig')
    annual = data.assign(year=data['경매일자'].str[:4]).groupby(['year', 'item']).size().rename('n')
    annual.to_csv(args.out / 'annual_counts.csv', encoding='utf-8-sig')
    meta = dict(source=URL, first=str(args.start), last=str(args.end), requests=len(jobs),
                observations=len(data), checked_overlap=len(compare), equal_overlap=int(same.sum()))
    (args.out / 'collection.json').write_text(json.dumps(meta, indent=2) + '\n', encoding='utf-8')
    print(meta, flush=True)
    if not len(compare) or not same.all():
        raise ValueError('The source overlap requires manual review before pooling')


if __name__ == '__main__':
    main()

