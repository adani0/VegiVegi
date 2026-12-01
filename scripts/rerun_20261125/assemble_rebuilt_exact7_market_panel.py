"""Assemble dated market releases and attach causal features to the refreshed national data."""
import argparse
from pathlib import Path

import pandas as pd

import audit_exact7_data_design as national_audit
import audit_exact7_markets as market_audit
from rebuild_exact7_market_panel import atomic_csv, exact_totals, fill_from_archives
from compare_exact7_market_breadth import features


DATE, KEYS = market_audit.DATE, market_audit.KEYS
FIELDS = market_audit.PANEL_FIELDS


def merge_national(base, update):
    old = pd.read_csv(base, parse_dates=[DATE])[FIELDS]
    new = pd.read_csv(update, parse_dates=[DATE])[FIELDS]
    if old.duplicated(KEYS).any() or new.duplicated(KEYS).any():
        raise ValueError('Each national release must be unique by crop and date')
    changes = new.merge(old, on=KEYS, how='left', suffixes=('_refreshed','_previous'), validate='one_to_one')
    prev = changes[f'{market_audit.AMOUNT}_previous']
    same = prev.eq(changes[f'{market_audit.AMOUNT}_refreshed']) & changes[f'{market_audit.VOLUME}_previous'].eq(
        changes[f'{market_audit.VOLUME}_refreshed'])
    changes['status'] = 'revised'
    changes.loc[same,'status'] = 'same'
    changes.loc[prev.isna(),'status'] = 'new'
    updated = pd.concat([old,new], ignore_index=True).drop_duplicates(KEYS,keep='last').sort_values(KEYS)
    return updated, changes


def assemble(national, folders, archive=()):
    frames, manifests = [], []
    for folder in folders:
        manifest = pd.read_csv(folder/'daily_reconciliation.csv', parse_dates=[DATE])
        markets = pd.read_csv(folder/'market_rows.csv', parse_dates=[DATE], dtype={market_audit.MARKET:str})
        if manifest.duplicated(KEYS).any() or markets.duplicated(KEYS+[market_audit.MARKET]).any():
            raise ValueError(f'Duplicate source keys: {folder}')
        frames.append(markets.assign(partition=folder.name))
        manifests.append(manifest[KEYS+['retrieval','error','source']].assign(partition=folder.name))
    source = pd.concat(manifests,ignore_index=True)
    if source.duplicated(KEYS).any():
        raise ValueError('Input partitions overlap')
    rows = pd.concat(frames,ignore_index=True).sort_values(KEYS+[market_audit.MARKET])
    if archive:
        rows, source = fill_from_archives(national,rows,source,archive)
        rows['partition'] = rows.partition.fillna('historical_recovery')
        recovered = source.retrieval.eq('verified_market_archive') & source.partition.eq('historical')
        source.loc[recovered,'source'] = 'aT_per_market_daily'
    check = market_audit.daily_check(national,rows,'refreshed_national_release').drop(columns='source')
    audit = national[KEYS].merge(source,on=KEYS,how='left',validate='one_to_one').merge(
        check,on=KEYS,how='left',validate='one_to_one')
    audit['exact_national_totals'] = exact_totals(audit)
    audit['retrieval'] = audit.retrieval.fillna('outside_market_download')
    return rows.sort_values(KEYS+[market_audit.MARKET]), audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('national','release','out'):
        parser.add_argument('--'+name,type=Path,required=True)
    parser.add_argument('--parts',type=Path,nargs='+',required=True)
    parser.add_argument('--recovered-market',type=Path,action='append',default=[])
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    national,changes = merge_national(args.national,args.release)
    rows, audit = assemble(national,args.parts,args.recovered_market)
    revised_panel = national_audit.targets(national)
    signals = features(revised_panel,rows,audit)
    panel = revised_panel.merge(signals.drop(columns='volume_vs_same_weekday'),on=KEYS,validate='one_to_one')
    eligible = audit.assign(year=audit[DATE].dt.year).groupby('year').agg(
        national_days=(DATE,'size'),exact_market_days=('exact_national_totals','sum')).reset_index()
    eligible['coverage'] = eligible.exact_market_days/eligible.national_days
    for name,table in [('national_revisions',changes),('market_rows',rows),('daily_reconciliation',audit),
        ('national_exact7_with_market_features',panel),('coverage_by_year',eligible)]:
        atomic_csv(table,args.out/f'{name}.csv')
    print(eligible.to_string(index=False))
    print(f'{audit.exact_national_totals.sum()}/{len(audit)} verified day-crop totals; {len(rows)} market rows',flush=True)
    print(f'{signals.market_available.sum()}/{len(signals)} days have at least one causal market signal',flush=True)


if __name__=='__main__':
    main()
