"""Origin-time market-price, volume and composition features for exact-day prediction."""
import numpy as np
import pandas as pd

from audit_exact7_markets import MARKET, read_markets
from window_external_cohort import DATE, KEYS, PRICE, VOLUME, ROOT


DATA = ROOT/'data/at_market_rebuilt_exact7_v01/full_panel'
NATIONAL = DATA/'national_exact7_with_market_features.csv'
TRADES = DATA/'market_rows.csv'
RECONCILIATION = DATA/'daily_reconciliation.csv'
LAGS = ('lag1','lag3','day7')
MOTION = ('up_share_lag1','up_share_lag3','up_share_day7','up_weight_day7',
          'median_price_lag1','median_price_day7','price_iqr_day7','within_lag1','within_day7',
          'fixed_day7','common_coverage_day7')
VOLUME_MIX = ('volume_vs_28','volume_vs_weekday','active_markets','largest_share','effective_count',
              'up_volume_day7','mix_lag1','mix_day7','absolute_mix_day7','share_shift_lag1',
              'share_shift_day7','new_share_day7')


def market_matrices(market, dates):
    valid = market.valid_market_price & market[PRICE].gt(0) & market[VOLUME].gt(0)
    market = market.loc[valid]
    prices = market.pivot(index=DATE,columns=MARKET,values=PRICE).reindex(dates)
    volume = market.pivot(index=DATE,columns=MARKET,values=VOLUME).reindex(
        index=dates,columns=prices.columns).fillna(0.)
    return prices, volume


def decompose(p0, q0, p1, q1):
    total0 = q0.sum(axis=1).replace(0,np.nan)
    total1 = q1.sum(axis=1).replace(0,np.nan)
    w0all,w1all = q0.div(total0,axis=0),q1.div(total1,axis=0)
    common = p0.notna() & p1.notna()
    active0 = q0.where(common).sum(axis=1,min_count=1)
    active1 = q1.where(common).sum(axis=1,min_count=1)
    p0,p1 = p0.where(common),p1.where(common)
    w0,w1 = q0.where(common).div(active0,axis=0),q1.where(common).div(active1,axis=0)
    dprice = p1/p0-1.
    p0basket = (p0*w0).sum(axis=1,min_count=1)
    within = ((p1-p0)*(w0+w1)/2).sum(axis=1,min_count=1)/p0basket
    mix = ((w1-w0)*(p0+p1)/2).sum(axis=1,min_count=1)/p0basket
    fixed = ((p1-p0)*w0).sum(axis=1,min_count=1)/p0basket
    actual = (p1*w1).sum(axis=1,min_count=1)/p0basket-1.
    np.testing.assert_allclose(within+mix,actual,atol=1e-10)
    return pd.DataFrame({
        'common_markets': common.sum(axis=1), 'coverage_before': active0/total0,
        'coverage_after': active1/total1, 'common_coverage': np.minimum(active0/total0,active1/total1),
        'up_share': dprice.gt(0).sum(axis=1)/common.sum(axis=1).replace(0,np.nan),
        'up_weight': w0.where(dprice.gt(0),0.).sum(axis=1).where(active0.notna()),
        'median_price': dprice.median(axis=1), 'price_iqr': dprice.quantile(.75,axis=1)-dprice.quantile(.25,axis=1),
        'within':within, 'mix':mix, 'absolute_mix':mix.abs(), 'fixed':fixed,
        'whole_common':actual,
        'up_volume': q1.gt(q0).where(common).mean(axis=1),
        'share_shift':((w1all-w0all).abs().sum(axis=1,min_count=1)/2).where(total0.notna()&total1.notna()),
        'new_share':w1all.where(q0.eq(0),0.).sum(axis=1).where(total0.notna()&total1.notna()),
    })


def load(national_path=NATIONAL, trade_path=TRADES, reconciled_path=RECONCILIATION):
    national = pd.read_csv(national_path,usecols=KEYS+[PRICE,VOLUME],parse_dates=[DATE],
                           float_precision='round_trip').sort_values(KEYS)
    trades = read_markets(trade_path)
    reconcile = pd.read_csv(reconciled_path,usecols=KEYS+['exact_national_totals'],parse_dates=[DATE])
    national = national.merge(reconcile,on=KEYS,validate='one_to_one')
    features = []
    endpoints = []
    for item, group in national.groupby('item'):
        g = group.set_index(DATE).sort_index()
        p,q = market_matrices(trades.loc[trades.item.eq(item)],g.index)
        matched = g.exact_national_totals.eq(True)
        p,q = p.where(matched,axis=0),q.where(matched,axis=0)
        weights = q.div(q.sum(axis=1,min_count=1).replace(0,np.nan),axis=0)
        volume = g[VOLUME]
        base = pd.DataFrame(dict(item=item, price= g[PRICE], total_volume=volume,
                                 volume_vs_28=volume/volume.shift().rolling(28,min_periods=14).median(),
                                 volume_vs_weekday=volume/volume.groupby(g.index.dayofweek).transform(
                                     lambda s:s.shift().rolling(8,min_periods=4).median()),
                                 active_markets=q.gt(0).sum(axis=1).where(matched),
                                 largest_share=weights.max(axis=1), effective_count=1/weights.pow(2).sum(axis=1,min_count=1)))
        for lag in (1,3):
            base = base.join(decompose(p.shift(lag),q.shift(lag),p,q).add_suffix(f'_lag{lag}'))
        prior = g.index-pd.Timedelta(days=7)
        base = base.join(decompose(p.reindex(prior).set_axis(g.index),q.reindex(prior).set_axis(g.index),
                                   p,q).add_suffix('_day7'))
        features.append(base.reset_index())
        later = g.index+pd.Timedelta(days=7)
        future = decompose(p,q,p.reindex(later).set_axis(g.index),q.reindex(later).set_axis(g.index))
        future['item'] = item
        future['actual_return'] = g[PRICE].reindex(later).set_axis(g.index)/g[PRICE]-1.
        future['future_volume_ratio'] = volume.reindex(later).set_axis(g.index)/volume
        endpoints.append(future.reset_index())
    return pd.concat(features,ignore_index=True),pd.concat(endpoints,ignore_index=True),trades
