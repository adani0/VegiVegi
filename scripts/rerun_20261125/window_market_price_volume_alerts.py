"""Test price-and-volume co-movements at the same market as alert corroboration."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import window_market_composition_veto as veto
import window_market_diffusion_alerts as diffusion
import window_market_influence_alerts as influence


c = veto.c
DATE, KEYS, RULE = veto.DATE, veto.KEYS, veto.RULE
MARKET, VOLUME, PRICE = influence.MARKET, influence.VOLUME, influence.PRICE
STATES = ('price_up_volume_down', 'price_up_volume_up', 'price_down_volume_up', 'price_down_volume_down',
          'volume_down_share_in_price_rise', 'rising_price_share_from_shrinking_markets', 'median_negative_volume_price_return')
GROUPS = {m: diffusion.NATIONAL + diffusion.CROSS + tuple(f'{state}_{lag}' for state in STATES for lag in (1, 3, 7))
          for m in ('joint_price_volume_lr', 'joint_price_volume_hgb')}
CUTS = (.05, .075, .10, .125, .15, .20, .25, .30, .35)
OPTIONS = [None, *product(GROUPS, CUTS, ('all', 'additional'))]


def joint_states(raw, markets):
    features = []
    for item, crop in markets.groupby('item'):
        dates = pd.DatetimeIndex(raw.loc[raw.item.eq(item), DATE].sort_values())
        p = crop.pivot(index=DATE, columns=MARKET, values=PRICE).reindex(dates)
        q = crop.pivot(index=DATE, columns=MARKET, values=VOLUME).reindex(dates)
        states = pd.DataFrame({DATE: dates, 'item': item})
        for k in (1, 3, 7):
            p0, q0 = p.shift(k), q.shift(k)
            usable = p.gt(0) & p0.gt(0) & q.gt(0) & q0.gt(0)
            ret, volume_change = (p.where(usable) / p0.where(usable) - 1), (q.where(usable) / q0.where(usable) - 1)
            total = usable.sum(axis=1).where(usable.sum(axis=1).ge(10))
            up, down, grows, shrinks = ret.ge(.02), ret.le(-.02), volume_change.ge(.10), volume_change.le(-.10)
            scarcity = up & shrinks
            directional_weight = (ret.clip(lower=0) * q0.where(usable)).sum(axis=1, min_count=1)
            contributions = ((ret * q0).where(scarcity).sum(axis=1) / directional_weight).where(directional_weight.gt(0))
            rising_total = up.sum(axis=1).where(up.sum(axis=1).gt(0))
            readings = (scarcity.sum(axis=1) / total, (up & grows).sum(axis=1) / total, (down & grows).sum(axis=1) / total,
                        (down & shrinks).sum(axis=1) / total, scarcity.sum(axis=1) / rising_total,
                        contributions, ret.where(shrinks).median(axis=1))
            for name, values in zip(STATES, readings, strict=True):
                states[f'{name}_{k}'] = values.where(total.notna()).to_numpy()
        features.append(states)
    return pd.concat(features, ignore_index=True)


def prepare(rows, raw, markets):
    dated = diffusion.features(raw, markets).merge(joint_states(raw, markets), on=KEYS, validate='one_to_one')
    merged = diffusion.prepare(rows, dated)
    if not merged.market_ready.notna().all():
        raise ValueError('The market data is incomplete at a forecast date')
    return merged


def score(known, new):
    past = known[known[RULE] & known.market_ready]
    if past.future_date.max() >= new[DATE].min() or past.spike_label.nunique() < 2:
        raise ValueError('Insufficient past examples of correct and incorrect alarms')
    test = new.copy()
    eligible = test[RULE] & test.market_ready
    for name, cols in GROUPS.items():
        if name.endswith('lr'):
            model = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), LogisticRegression(C=.075, max_iter=1000))
        else:
            model = make_pipeline(SimpleImputer(strategy='median'), HistGradientBoostingClassifier(max_iter=75, max_leaf_nodes=5,
                              min_samples_leaf=15, l2_regularization=3., random_state=c.SEED))
        model.fit(past[list(cols)], past.spike_label)
        values = np.full(len(test), np.nan)
        if eligible.any():
            values[eligible] = model.predict_proba(test.loc[eligible, list(cols)])[:, 1]
        test[name] = values
    return test


def apply_rule(rows, spec):
    if spec is None:
        return rows[RULE]
    model, cut, scope = spec
    eligible = ~rows[veto.BASE] if scope == 'additional' else True
    return rows[RULE] & ~(rows[model].lt(cut) & eligible)


def select(past):
    grid, chosen = [], []
    for anchor in influence.TEST_COUNTS:
        rows = past.assign(**{RULE: past[anchor]})
        results = [dict(index=i, anchor=anchor, spec=opt, **veto.evaluate(rows, apply_rule(rows, opt))[0])
                   for i, opt in enumerate(OPTIONS)]
        grid.extend(results)
        eligible = [r for r in results if not r['lost'] and r['early'] == r['early_kept']]
        for kind, candidates in [('same_dates', [r for r in eligible if not r['later']]), ('keep_early', eligible)]:
            best = min(candidates, key=lambda r: (r['fp'], r['later'], r['index']))
            chosen.append(dict(anchor=anchor, kind=kind, spec=best['spec'], past_before=results[0]['fp'], past_after=best['fp']))
    return chosen, pd.DataFrame(grid)


@threadpool_limits.wrap(limits=2)
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('data', 'markets', 'market-update', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    raw = veto.read(args.data)
    markets = veto.read(args.markets).rename(columns={'품목명': 'item'})
    anchored = influence.historic_candidates(args.data)
    historic = veto.historical(args.data).merge(anchored[KEYS + list(influence.TEST_COUNTS)], on=KEYS, how='left', validate='one_to_one')
    past = prepare(historic, raw[raw[DATE].lt(veto.START)], markets[markets[DATE].lt(veto.START)])
    fold_order = sorted(past.fold.unique())
    oof = pd.concat([score(past[past.future_date.lt(fold)], past[past.fold.eq(fold)]) for fold in fold_order[1:]], ignore_index=True)
    if len(oof) != influence.PAST_N or not oof.future_date.lt(veto.START).all():
        raise ValueError('The trained comparison does not match the previous three-quarter set')
    options, sweep = select(oof)
    sweep.to_csv(args.out / 'past_candidates.csv', index=False)
    oof[KEYS + ['fold', 'spike_label', *influence.TEST_COUNTS, *GROUPS]].to_csv(args.out / 'past_scores.csv', index=False)
    c.writejson(args.out / 'protocol_before_test.json', dict(days=[5, 9], rise=.20, selected=options,
        data=c.sha(args.data), markets=c.sha(args.markets), script=c.sha(Path(__file__)), latest_result=past.future_date.max()))
    recent = veto.read(args.market_update).rename(columns={'품목명': 'item'})
    extended = pd.concat([markets[markets[DATE].lt(recent[DATE].min())], recent], ignore_index=True)
    origins = veto.test_reference()
    prepared = prepare(origins, raw[raw[DATE].le(origins[DATE].max())], extended)
    test = score(past, prepared)
    baseline = veto.read(influence.ANCHOR / 'test_decisions.csv')[KEYS + ['reference_78', 'reference_76_fixed_basket_same_dates']]
    test = test.merge(baseline.rename(columns={'reference_76_fixed_basket_same_dates': 'reference_75'}), on=KEYS, validate='one_to_one')
    summary, timings = [], []
    for cfg in options:
        anchor, kind = cfg['anchor'], cfg['kind']
        rows = test.assign(**{RULE: test[anchor]})
        base, _ = veto.evaluate(rows, rows[RULE])
        if [base[k] for k in ('n', 'detected', 'early', 'fp')] != [476, 36, 6, influence.TEST_COUNTS[anchor]]:
            raise ValueError('The earlier alert reference changed')
        alerts = apply_rule(rows, cfg['spec'])
        result, dates = veto.evaluate(rows, alerts)
        summary.append(dict(**cfg, before=base['fp'], **result))
        timings.append(dates.assign(anchor=anchor, kind=kind))
        test[f'{anchor}_{kind}'] = alerts
    test.to_csv(args.out / 'test_decisions.csv', index=False)
    pd.concat(timings, ignore_index=True).to_csv(args.out / 'test_first_alerts.csv', index=False)
    result = pd.DataFrame(summary)
    result.to_csv(args.out / 'test_summary.csv', index=False)
    print(result.to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
