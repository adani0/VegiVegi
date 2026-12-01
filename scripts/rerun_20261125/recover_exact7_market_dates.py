"""Try the public per-market endpoint for dates that an all-market page did not reconcile."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
from pathlib import Path

from bs4 import BeautifulSoup
import pandas as pd
import requests

import audit_exact7_markets as audit
from fetch_at_market_daily_stats import NAME, get, rows
from probe_exact7_market_source import market_lookup, validate_page_query
from rebuild_exact7_market_panel import atomic_csv, exact_totals


def market_day(day, crop, code, name, cache):
    page = get(day, day, code, crop, cache)
    return [dict(row, **{audit.MARKET:code, NAME:name}) for row in
            rows(crop,day,day,page,allow_blank_days=True,signed_totals=True)]


def displayed_zero_volume_totals(errors, archive):
    lookup = market_lookup()
    for (crop, day), group in errors.groupby(audit.KEYS):
        saved = archive/f'{day.isoformat()}_{crop}.html.gz'
        if not saved.is_file():
            continue
        raw = gzip.decompress(saved.read_bytes()).decode('utf-8')
        validate_page_query(raw,day.isoformat(),crop)
        page = BeautifulSoup(raw,'html.parser')
        unavailable = set(group[audit.MARKET])
        for table in page.select('table.table_type_sub'):
            cells = [[cell.get_text(strip=True) for cell in tr.select('th,td')] for tr in table.select('tr')]
            if len(cells) <= 2 or cells[-1][0] != '합계':
                continue
            name = cells[1][0]
            code = lookup.get(name)
            if code not in unavailable:
                continue
            quantity, amount = [float(value.replace(',','')) for value in cells[-1][1:]]
            if quantity == 0 and amount != 0:
                yield {'item':crop,audit.DATE:day,audit.MARKET:code,NAME:name,
                       audit.VOLUME:quantity,audit.AMOUNT:amount,audit.PRICE:float('nan')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('national','audit','out'):
        parser.add_argument('--'+key,type=Path,required=True)
    parser.add_argument('--bulk-response',type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    cache = args.out/'raw_stats_day'
    cache.mkdir(exist_ok=True)
    unmatched = pd.read_csv(args.audit,parse_dates=[audit.DATE]).loc[lambda frame:~frame.exact_national_totals,audit.KEYS]
    if unmatched.empty:
        print('All dates reconciled already.',flush=True)
        return
    national = pd.read_csv(args.national,parse_dates=[audit.DATE])[audit.PANEL_FIELDS].merge(unmatched,on=audit.KEYS,validate='one_to_one')
    lookup = pd.read_csv(audit.audit.MARKETS[0][1],usecols=[audit.MARKET,NAME],dtype={audit.MARKET:str}).drop_duplicates(audit.MARKET)
    jobs = [(day.date(),crop,code,name,cache) for crop,day in unmatched.itertuples(index=False,name=None)
            for code,name in lookup.itertuples(index=False,name=None)]
    records, errors = [], []
    with ThreadPoolExecutor(max_workers=8) as pool:
        work = {pool.submit(market_day,*job):job for job in jobs}
        for task in as_completed(work):
            day,crop,code,_,_ = work[task]
            try:
                records.extend(task.result())
            except (ValueError,KeyError,OSError,requests.RequestException) as exc:
                errors.append((crop,day,code,str(exc)))
    errors = pd.DataFrame(errors,columns=[*audit.KEYS,audit.MARKET,'error'])
    atomic_csv(errors,args.out/'unverified_requests.csv')
    if args.bulk_response:
        records.extend(displayed_zero_volume_totals(errors,args.bulk_response))
    frame = pd.DataFrame(records).sort_values(audit.KEYS+[audit.MARKET]) if records else pd.DataFrame(
        columns=audit.PANEL_FIELDS+[audit.MARKET,NAME])
    frame[audit.DATE] = pd.to_datetime(frame[audit.DATE])
    comparisons = audit.daily_check(national,frame,'at_market_daily')
    matched = comparisons.loc[exact_totals(comparisons),audit.KEYS]
    print(f'Recovered {len(matched)}/{len(unmatched)} date-crop totals; {len(errors)} rejected requests',flush=True)
    atomic_csv(comparisons,args.out/'candidate_totals.csv')
    atomic_csv(frame.merge(matched,on=audit.KEYS,validate='many_to_one'),args.out/'verified_market_rows.csv')


if __name__=='__main__':
    main()
