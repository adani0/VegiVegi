"""Rebuild and reconcile aT daily market totals without rounding or dropping signed rows."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import gzip
from pathlib import Path
import time

import numpy as np
import pandas as pd
import requests

import audit_exact7_markets as audit
from fetch_at_market_daily_stats import BULK_URL, CODES, CONNECTION
from probe_exact7_market_source import market_lookup, parse_market_page


def fetch(stamp, crop, cache, seeds, lookup):
    path = cache / f'{stamp}_{crop}.html.gz'
    for source in [path, *(directory / path.name for directory in seeds)]:
        if source.is_file():
            raw = gzip.decompress(source.read_bytes()).decode('utf-8')
            return parse_market_page(raw, stamp, crop, lookup), 'cached'

    if not hasattr(CONNECTION, 'session'):
        CONNECTION.session = requests.Session()
        CONNECTION.session.headers['User-Agent'] = 'agri-price-research daily statistics'
    large, mid = CODES[crop]
    query = {'startDate': stamp, 'endDate': stamp, 'largeCd': large, 'midCd': mid}
    for attempt in range(3):
        try:
            response = CONNECTION.session.get(BULK_URL, params=query, timeout=(6, 12))
            if response.status_code == 429:
                raise ValueError('Rate limited by aT; resume later with the existing cache')
            response.raise_for_status()
            verified = parse_market_page(response.content.decode('utf-8'), stamp, crop, lookup)
            temporary = path.with_suffix('.part')
            temporary.write_bytes(gzip.compress(response.content, compresslevel=3))
            temporary.replace(path)
            return verified, 'downloaded'
        except (requests.ConnectionError, requests.Timeout, requests.HTTPError):
            if attempt == 2:
                raise
            time.sleep(2**attempt)


def atomic_csv(table, path):
    temporary = path.with_suffix('.part')
    table.to_csv(temporary, index=False, encoding='utf-8-sig')
    temporary.replace(path)


def exact_totals(comparison):
    return (np.isclose(comparison.market_volume, comparison[audit.VOLUME], rtol=0, atol=1e-6)
            & comparison.market_amount.eq(comparison[audit.AMOUNT]))


def fill_from_archives(national, frame, visited, paths):
    primary = audit.daily_check(national, frame, 'at_all_market_chart') if not frame.empty else pd.DataFrame(columns=audit.KEYS)
    good = primary.loc[exact_totals(primary), audit.KEYS] if not primary.empty else primary
    for path in paths:
        remaining = national.merge(good.assign(found=True), on=audit.KEYS, how='left', validate='one_to_one')
        remaining = remaining[remaining.found.isna()][audit.PANEL_FIELDS]
        archive = audit.read_markets(path)
        optional = audit.daily_check(remaining, archive, 'market_archive')
        exact = optional.loc[exact_totals(optional), audit.KEYS]
        if exact.empty:
            continue
        replacement = archive.merge(exact, on=audit.KEYS, validate='many_to_one')
        replacement['website_market'] = replacement['도매시장명']
        replacement['valid_market_price'] = replacement[audit.PRICE].gt(0)
        remaining = frame.merge(exact.assign(replaced=True), on=audit.KEYS, how='left', validate='many_to_one')
        frame = pd.concat([remaining[remaining.replaced.isna()].drop(columns='replaced'),
                           replacement.reindex(columns=frame.columns)], ignore_index=True)
        visited = visited.merge(exact.assign(replaced=True), on=audit.KEYS, how='outer', validate='one_to_one')
        visited.loc[visited.replaced.eq(True), ['retrieval','error']] = ['verified_market_archive', '']
        visited = visited.drop(columns='replaced')
        good = pd.concat([good, exact], ignore_index=True)
    return frame, visited


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('national', 'out', 'cache'):
        parser.add_argument('--' + name, type=Path, required=True)
    for name in ('start', 'end'):
        parser.add_argument('--' + name, type=pd.Timestamp, required=True)
    parser.add_argument('--seed-cache', type=Path, action='append', default=[])
    parser.add_argument('--fallback-archive', type=Path, action='append', default=[])
    parser.add_argument('--workers', type=int, choices=range(1, 9), default=6)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    args.cache.mkdir(exist_ok=True, parents=True)

    raw = pd.read_csv(args.national, parse_dates=[audit.DATE])[audit.PANEL_FIELDS]
    national = raw[raw[audit.DATE].between(args.start, args.end)].copy()
    if national.empty or national.duplicated(audit.KEYS).any():
        raise ValueError('Expected national source keys must be present and unique')
    jobs = [(day.date().isoformat(), crop) for crop, day in national.sort_values(audit.DATE)[audit.KEYS].itertuples(index=False, name=None)]
    lookup = market_lookup()
    markets, manifest = [], []
    stop_for_rate_limit = False
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        work = {pool.submit(fetch, day, crop, args.cache, args.seed_cache, lookup): (day, crop) for day, crop in jobs}
        for done, job in enumerate(as_completed(work), start=1):
            stamp, crop = work[job]
            try:
                batch, status = job.result()
                markets.extend(batch)
                manifest.append((crop, stamp, status, ''))
            except (OSError, ValueError, requests.RequestException) as exc:
                error = str(exc)
                manifest.append((crop, stamp, 'unverified', error))
                if error.startswith('Rate limited'):
                    stop_for_rate_limit = True
                    break
            if done % 100 == 0 or done == len(jobs):
                print(f'{done}/{len(jobs)} pages; {len(markets)} market rows', flush=True)
        if stop_for_rate_limit:
            for job in work:
                job.cancel()

    visited = pd.DataFrame(manifest, columns=[*audit.KEYS, 'retrieval', 'error'])
    visited[audit.DATE] = pd.to_datetime(visited[audit.DATE])
    frame = pd.DataFrame(markets).sort_values(audit.KEYS + [audit.MARKET]) if markets else pd.DataFrame(
        columns=[*audit.PANEL_FIELDS, audit.MARKET, 'website_market', 'valid_market_price'])
    if args.fallback_archive:
        frame, visited = fill_from_archives(national, frame, visited, args.fallback_archive)
    frame = frame.sort_values(audit.KEYS + [audit.MARKET])
    if frame.duplicated(audit.KEYS + [audit.MARKET]).any():
        raise ValueError('Duplicate market code after normalization')
    comparison = audit.daily_check(national, frame, 'at_all_market_chart') if not frame.empty else national[audit.KEYS].iloc[:0]
    checked = national[audit.KEYS].merge(visited, on=audit.KEYS, how='left', validate='one_to_one').merge(
        comparison, on=audit.KEYS, how='left', validate='one_to_one')
    if frame.empty:
        checked['exact_national_totals'] = False
    else:
        checked['exact_national_totals'] = exact_totals(checked)
    checked['retrieval'] = checked.retrieval.fillna('not_completed')
    checked.loc[checked.retrieval.eq('verified_market_archive'), 'source'] = 'market_archive'
    atomic_csv(frame, args.out / 'market_rows.csv')
    atomic_csv(checked.sort_values(audit.KEYS), args.out / 'daily_reconciliation.csv')
    exact = checked.exact_national_totals.sum()
    print(f'{exact}/{len(national)} exact national matches; {len(frame)} market rows', flush=True)
    if checked.retrieval.isin(['unverified', 'not_completed']).any():
        print('Unverified pages are listed in daily_reconciliation.csv', flush=True)


if __name__ == '__main__':
    main()
