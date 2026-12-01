"""Compare official national labels with matched-market prices and a fixed basket."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import audit_exact7_data_design as audit


DATE,KEYS,PRICE,VOLUME,AMOUNT=(audit.DATE,audit.KEYS,audit.PRICE,audit.VOLUME,audit.AMOUNT)
MARKET='도매시장코드'
PANEL_FIELDS=KEYS+[PRICE,VOLUME,AMOUNT]


def read_markets(path):
    f=pd.read_csv(path,parse_dates=[DATE],dtype={MARKET:str})
    if 'item' not in f:
        f=f.rename(columns={'품목명':'item'})
    if f.duplicated(KEYS+[MARKET]).any():
        raise ValueError('Market date and crop key duplicates')
    return f


def daily_check(national,separate,source):
    totals=separate.groupby(KEYS).agg(markets=(MARKET,'nunique'),market_amount=(AMOUNT,'sum'),
           market_volume=(VOLUME,'sum'),equal_market_price=(PRICE,'mean')).reset_index()
    a=totals.merge(national[PANEL_FIELDS],on=KEYS,validate='one_to_one')
    a['market_price']=a.market_amount/a.market_volume
    a['volume_ratio']=a.market_volume/a[VOLUME]
    a['amount_ratio']=a.market_amount/a[AMOUNT]
    a['abs_price_error']=a.market_price.div(a[PRICE]).sub(1).abs()
    a['equal_vs_weighted_error']=a.equal_market_price.div(a.market_price).sub(1).abs()
    a['strict_reconciled']=a.volume_ratio.between(.95,1.05)&a.amount_ratio.between(.95,1.05)&a.abs_price_error.le(.01)
    a['wide_reconciled']=a.volume_ratio.between(.9,1.1)&a.amount_ratio.between(.9,1.1)&a.abs_price_error.le(.05)
    a['source']=source
    return a


def decomposition(national,market,daily):
    result=[]
    for item,g in market.groupby('item'):
        data=national[national.item.eq(item)].sort_values(DATE)
        dates=pd.DatetimeIndex(data[DATE])
        end_dates=dates+audit.D7
        p=g.pivot(index=DATE,columns=MARKET,values=PRICE).reindex(dates)
        q=g.pivot(index=DATE,columns=MARKET,values=VOLUME).reindex(dates)
        p1=p.reindex(end_dates).set_axis(dates)
        q1=q.reindex(end_dates).set_axis(dates)
        common=p.gt(0)&p1.gt(0)&q.gt(0)&q1.gt(0)
        active0=q.where(common).sum(axis=1,min_count=1)
        active1=q1.where(common).sum(axis=1,min_count=1)
        share0=active0/q.sum(axis=1,min_count=1)
        share1=active1/q1.sum(axis=1,min_count=1)
        w0=q.where(common).div(active0,axis=0)
        w1=q1.where(common).div(active1,axis=0)
        pp=p.where(common)
        pp1=p1.where(common)
        p0common=(w0*pp).sum(axis=1,min_count=1)
        p1common=(w1*pp1).sum(axis=1,min_count=1)
        current=(p1common-p0common)/p0common
        within=(((pp1-pp)*(w0+w1)/2).sum(axis=1,min_count=1))/p0common
        mix=(((w1-w0)*(pp+pp1)/2).sum(axis=1,min_count=1))/p0common
        fixed=((w0*pp1).sum(axis=1,min_count=1)-p0common)/p0common
        market_median=(pp1/pp-1).median(axis=1)
        if not np.allclose((within+mix).to_numpy(),current.to_numpy(),equal_nan=True,rtol=1e-10,atol=1e-10):
            raise ValueError('The two price components do not reconstruct the common-basket change')
        qcheck=daily[daily.item.eq(item)].set_index(DATE)
        owner=qcheck.strict_reconciled.reindex(dates).eq(True).to_numpy()
        next_owner=qcheck.strict_reconciled.reindex(end_dates).eq(True).to_numpy()
        within_coverage=common.sum(axis=1).ge(10)&share0.ge(.8)&share1.ge(.8)
        result.append(data[KEYS+['return7','spike20','target_date']].reset_index(drop=True).assign(
            common_markets=common.sum(axis=1).to_numpy(),overlap_origin=share0.to_numpy(),
            overlap_target=share1.to_numpy(),strict_reconciled_both=(owner&next_owner),
            valid_basket=within_coverage.to_numpy()&owner&next_owner,
            common_market_weighted=current.to_numpy(),within_market=within.to_numpy(),market_mix=mix.to_numpy(),
            fixed_basket=fixed.to_numpy(),median_market_return=market_median.to_numpy()))
    return pd.concat(result,ignore_index=True)


def stats_daily(data):
    result=[]
    for source,g in data.groupby('source'):
        for item,b in [('ALL',g),*g.groupby('item')]:
            result.append(dict(source=source,item=item,n=len(b),strict=int(b.strict_reconciled.sum()),
                wide=int(b.wide_reconciled.sum()),median_ratio=b.volume_ratio.median(),
                median_price_error=b.abs_price_error.median(),p95_price_error=b.abs_price_error.quantile(.95),
                max_price_error=b.abs_price_error.max(),mean_vs_weighted_median=b.equal_vs_weighted_error.median()))
    return pd.DataFrame(result)


def stats_baskets(source,data):
    output=[]
    scoped=data[data.return7.notna() & data.overlap_origin.notna() & data.overlap_target.notna()]
    for item,g in [('ALL',scoped),*scoped.groupby('item')]:
        b=g[g.valid_basket]
        match=b.spike20.eq(1)
        x=b.fixed_basket.ge(.20)
        y=b.median_market_return.ge(.20)
        output.append(dict(source=source,item=item,matched_dates_with_market_rows=len(g),with_adequate_coverage=len(b),
            national_spikes=int(match.sum()),fixed_basket_spikes=int(x.sum()),median_market_spikes=int(y.sum()),
            fixed_basket_disagreements=int(x.ne(match).sum()),median_disagreements=int(y.ne(match).sum()),
            national_only_vs_fixed=int((match&~x).sum()),fixed_only=int((~match&x).sum()),
            median_abs_mix=b.market_mix.abs().median(),p90_abs_mix=b.market_mix.abs().quantile(.9)))
    return pd.DataFrame(output)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    p=pd.read_csv(args.out/'exact7_audited_panel.csv',parse_dates=[DATE,'target_date'])
    summaries=[]
    diagnostics=[]
    baskets=[]
    inputs=list(audit.MARKETS)
    cleaned=audit.ROOT/'model_results/rerun_20261125_v01/clean_markets.csv'
    if cleaned.is_file():
        inputs.append(('2024_to_2026H1_M2_clean',cleaned))
    for source,file in inputs:
        rows=read_markets(file)
        r=daily_check(p,rows,source)
        diagnostics.append(r)
        d=decomposition(p,rows,r)
        d['source']=source
        baskets.append(d)
        summaries.append(stats_baskets(source,d))
    daily=pd.concat(diagnostics,ignore_index=True)
    market=pd.concat(baskets,ignore_index=True)
    for name,table in [('market_day_reconciliation',daily),('market_source_summary',stats_daily(daily)),
        ('market_basket_exact7',market),('market_basket_summary',pd.concat(summaries,ignore_index=True))]:
        table.to_csv(args.out/f'{name}.csv',index=False,encoding='utf-8-sig')
    worst=daily.nlargest(12,'abs_price_error')
    worst.to_csv(args.out/'market_largest_source_gaps.csv',index=False,encoding='utf-8-sig')
    print(stats_daily(daily).query("item=='ALL'").to_string(index=False),flush=True)
    print(pd.concat(summaries,ignore_index=True).query("item=='ALL'").to_string(index=False),flush=True)
    print(worst[KEYS+['source','volume_ratio','amount_ratio','abs_price_error']].to_string(index=False),flush=True)


if __name__=='__main__':
    main()
