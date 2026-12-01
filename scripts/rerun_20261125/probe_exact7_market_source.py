"""Reconcile selected aT all-market pages at the precision of the published chart data."""
import argparse
from datetime import date
import gzip
from pathlib import Path
import re

from bs4 import BeautifulSoup, SoupStrainer
import numpy as np
import pandas as pd

import audit_exact7_markets as audit
from fetch_at_market_daily_stats import CODES, NAME, fallback


MARKET_TOTAL = re.compile(
    r'''"category"\s*:\s*'([^']+)'\s*,\s*"totalQty"\s*:\s*'([^']+)'\s*,\s*"totalAmt"\s*:\s*'([^']+)' ''',
    re.VERBOSE,
)
CASES = {
    '2018-01-03': ('대파', '배추'),
    '2022-01-03': tuple(CODES),
    '2023-07-03': tuple(CODES),
    '2024-02-04': ('배추',),
    '2025-05-19': ('양파',),
    '2026-04-22': ('양파',),
    '2026-11-05': ('배추',),
    '2026-11-13': ('대파',),
    '2026-11-16': ('대파',),
    '2026-11-20': ('대파',),
    '2026-11-23': tuple(CODES),
}


def validate_page_query(raw, stamp, crop):
    page = BeautifulSoup(raw, 'html.parser', parse_only=SoupStrainer('input'))
    large, mid = CODES[crop]
    query = {'startDate': stamp, 'endDate': stamp, 'largeCd': large, 'midCd': mid}
    for key, value in query.items():
        field = page.select_one(f'input[name="{key}Before"]')
        if field is None or field.get('value') != value:
            raise ValueError(f'Unexpected page query: {stamp} {crop}: {key}')


def parse_market_page(raw, stamp, crop, lookup):
    validate_page_query(raw, stamp, crop)
    totals = MARKET_TOTAL.findall(raw)
    if not totals or len({market for market, _, _ in totals}) != len(totals):
        raise ValueError(f'No market totals or duplicate market names: {stamp} {crop}')

    rows = []
    for name, quantity, amount in totals:
        if name not in lookup:
            raise ValueError(f'Unknown market name: {name}')
        q, a = float(quantity), float(amount)
        if not np.isfinite([q, a]).all():
            raise ValueError(f'Invalid market totals: {stamp} {crop} {name}')
        valid_price = q > 0 and a > 0
        rows.append({'item': crop, audit.DATE: pd.Timestamp(stamp), 'website_market': name,
                     audit.MARKET: lookup[name], audit.VOLUME: q, audit.AMOUNT: a,
                     'valid_market_price': valid_price, audit.PRICE: a/q if valid_price else np.nan})
    return rows


def read_case(stamp, crop, cache, lookup):
    archive = cache / f'{stamp}_{crop}.html.gz'
    if not archive.is_file():
        fallback(date.fromisoformat(stamp), '서울가락', crop, cache)
    raw = gzip.decompress(archive.read_bytes()).decode('utf-8')
    return parse_market_page(raw, stamp, crop, lookup)


def market_lookup():
    markets = pd.read_csv(audit.audit.MARKETS[0][1], usecols=[audit.MARKET, NAME], dtype={audit.MARKET: str})
    markets['short_name'] = markets[NAME].str.replace(r'(도매시장|도매)$', '', regex=True)
    lookup = markets.drop_duplicates('short_name').set_index('short_name')[audit.MARKET].to_dict()
    # The municipality records Guwol wholesale market's move to Namchon in 2020.
    lookup['인천남촌'] = lookup['인천구월']
    return lookup


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    cache = args.out / 'market_public_probe_html'
    cache.mkdir(parents=True, exist_ok=True)
    lookup = market_lookup()

    frame = pd.DataFrame([row for stamp, crops in CASES.items() for crop in crops
                          for row in read_case(stamp, crop, cache, lookup)])
    if frame.duplicated(audit.KEYS + [audit.MARKET]).any():
        raise ValueError('Duplicate market code after name normalization')
    national = pd.read_csv(args.out / 'exact7_audited_panel.csv', parse_dates=[audit.DATE, 'target_date'])
    comparisons = audit.daily_check(national, frame, '2026-12-01_public_all_market_probe')
    if len(comparisons) != sum(map(len, CASES.values())):
        raise ValueError('A probe case did not have a national trade record')
    comparisons['exact_national_totals'] = (
        np.isclose(comparisons.market_volume, comparisons[audit.VOLUME], rtol=0, atol=1e-6)
        & comparisons.market_amount.eq(comparisons[audit.AMOUNT])
    )
    basket = audit.decomposition(national, frame, comparisons)
    dapa_dates = pd.to_datetime(['2026-11-13', '2026-11-16'])
    dapa = basket[basket['item'].eq('대파') & basket[audit.DATE].isin(dapa_dates)]
    for name, data in [('market_public_validated_rows', frame), ('market_public_validated_totals', comparisons),
                       ('market_public_dapa_cases', dapa)]:
        data.to_csv(args.out / f'{name}.csv', index=False, encoding='utf-8-sig')
    print(comparisons[audit.KEYS + ['strict_reconciled', 'exact_national_totals']].to_string(index=False))
    print(dapa.to_string(index=False))


if __name__ == '__main__':
    main()
