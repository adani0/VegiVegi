"""Stress test alert support by withholding individual large markets from the inputs."""

import argparse
import json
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

import window_fixed_basket_alerts as basket
import window_market_composition_veto as veto
import window_episode_alerts as event


c = veto.c
DATE, KEYS, RULE = veto.DATE, veto.KEYS, veto.RULE
MARKET, PRICE, VOLUME = basket.MARKET, basket.PRICE, basket.VOLUME
ANCHOR = veto.screen.RESULTS / 'window_fixed_basket_alerts_v01'
PAST_N = 832
TEST_COUNTS = {'reference_78': 78, 'reference_75': 75}
LAGS = (1, 3, 7, 14)
INPUTS = tuple(f'{name}{lag}' for lag in LAGS for name in ('price_ret', 'volume_ret')) + ('month_sin', 'month_cos')
ENCODINGS = ('full', 'minus_top1', 'minus_second', 'minus_third', 'minus_top3', 'equal_market')
SCOPES = ('all', 'additional')
RISKS = (.10, .15, .20, .25, .30)
CHOICES = [None, *product(('lr', 'hgb'), ('top1', 'worst_top3', 'without_top3', 'equal_market'), RISKS, (.0, .05, .10), SCOPES)]


def market_views(raw, trades):
    frames = []
    for item, crop in trades.groupby('item'):
        dates = pd.DatetimeIndex(raw.loc[raw.item.eq(item), DATE].sort_values())
        price = crop.pivot(index=DATE, columns=MARKET, values=PRICE).reindex(dates)
        volume = crop.pivot(index=DATE, columns=MARKET, values=VOLUME).reindex(dates)
        price, volume = price.where(price.gt(0)), volume.where(volume.gt(0))
        ranks = volume.shift(1).rolling(14, min_periods=4).mean().rank(axis=1, ascending=False, method='first')
        total = volume.sum(axis=1, min_count=1)
        angle = 2 * np.pi * dates.dayofyear / 365.25
        specs = {'full': ranks.le(np.inf) | ranks.isna(), 'minus_top1': ~ranks.eq(1), 'minus_second': ~ranks.eq(2),
                 'minus_third': ~ranks.eq(3), 'minus_top3': ~ranks.le(3), 'equal_market': ranks.le(np.inf) | ranks.isna()}
        for name, mask in specs.items():
            derived = pd.DataFrame({DATE: dates, 'item': item, 'view': name, 'month_sin': np.sin(angle), 'month_cos': np.cos(angle)})
            for lag in LAGS:
                older_price, older_volume = price.shift(lag), volume.shift(lag)
                both = mask & price.gt(0) & older_price.gt(0) & volume.gt(0) & older_volume.gt(0)
                q, q0 = volume.where(both), older_volume.where(both)
                coverage = both.sum(axis=1).ge(10) & q.sum(axis=1, min_count=1).ge(total * .40)
                if name not in {'full', 'equal_market'}:
                    coverage &= ranks.notna().sum(axis=1).ge(10)
                if name == 'equal_market':
                    change = (np.log(price) - np.log(older_price)).where(both).median(axis=1)
                else:
                    here = (price * q).sum(axis=1, min_count=1) / q.sum(axis=1, min_count=1)
                    before = (older_price * q0).sum(axis=1, min_count=1) / q0.sum(axis=1, min_count=1)
                    change = np.log(here) - np.log(before)
                derived[f'price_ret{lag}'] = change.where(coverage).to_numpy()
                volume_change = np.log(q.sum(axis=1, min_count=1)) - np.log(q0.sum(axis=1, min_count=1))
                derived[f'volume_ret{lag}'] = volume_change.where(coverage).to_numpy()
            frames.append(derived)
    views = pd.concat(frames, ignore_index=True)
    views['sufficient'] = views[[f'price_ret{lag}' for lag in (1, 3, 7)]].notna().all(axis=1)
    return views


def auxiliary_scores(panels, past_views, issue_views, origins, start):
    all_scores = []
    for item, sample in origins.groupby('item'):
        train = panels[item].loc[panels[item].all_resolved.lt(start), KEYS + ['spike_label', 'all_resolved']]
        train = train.merge(past_views[past_views.view.eq('full')], on=KEYS, validate='one_to_one')
        train = train[train.sufficient]
        if train.empty or train.all_resolved.max() >= sample[DATE].min():
            raise ValueError('A market influence model trained on an outcome from the issue period')
        valid = sample[KEYS].merge(issue_views, on=KEYS, validate='one_to_many')
        weights = train.spike_label
        risk = valid[KEYS + ['view']].copy()
        for method in ('lr', 'hgb'):
            if method == 'lr':
                model = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), LogisticRegression(C=.2, max_iter=1000))
            else:
                model = make_pipeline(SimpleImputer(strategy='median'), HistGradientBoostingClassifier(max_iter=150, max_leaf_nodes=7,
                                       min_samples_leaf=20, l2_regularization=2., random_state=c.SEED))
            model.fit(train[list(INPUTS)], weights)
            risk[method] = np.nan
            if valid.sufficient.any():
                risk.loc[valid.sufficient, method] = model.predict_proba(valid.loc[valid.sufficient, list(INPUTS)])[:, 1]
        values = risk.pivot(index=KEYS, columns='view', values=['lr', 'hgb'])
        for name in ('lr', 'hgb'):
            values[(name, 'worst_top3')] = values[name][['minus_top1', 'minus_second', 'minus_third']].min(axis=1, skipna=False)
        values.columns = [f'{model}_{view}' for model, view in values]
        all_scores.append(values.reset_index())
    scores = origins.merge(pd.concat(all_scores, ignore_index=True), on=KEYS, validate='one_to_one')
    if len(scores) != len(origins):
        raise ValueError('A market influence score did not match its original forecast date')
    return scores


def apply_rule(rows, spec):
    if spec is None:
        return rows[RULE]
    model, signal, low, drop, scope = spec
    enc = {'top1': 'minus_top1', 'without_top3': 'minus_top3'}.get(signal, signal)
    alternate = rows[f'{model}_{enc}']
    downgrade = ((rows[f'{model}_full'] - alternate).ge(drop) & alternate.lt(low))
    eligible = ~rows[veto.BASE] if scope == 'additional' else True
    return rows[RULE] & ~(eligible & downgrade)


def historic_candidates(path):
    before = json.loads((ANCHOR / 'protocol_before_test.json').read_text(encoding='utf-8'))
    selected = next(row['spec'] for row in before['selected'] if row['anchor'] == 'reference_76' and
                    row['family'] == 'fixed_basket' and row['objective'] == 'same_dates')
    archive = veto.read(ANCHOR / 'past_forecasts.csv')
    history = veto.historical(path)
    need = [*KEYS, 'reference_78', 'reference_76', 'basket_hgb']
    merged = history.merge(archive[need], on=KEYS, validate='one_to_one')
    if len(merged) != PAST_N or not merged.future_date.lt(veto.START).all():
        raise ValueError('The archived 75 and 78 alarm references have a different training period')
    forward = merged.assign(**{RULE: merged.reference_76})
    return merged.assign(reference_75=basket.decide(forward, selected))


def paired(forecasts):
    rows, options = [], []
    for anchor in TEST_COUNTS:
        strict = forecasts.assign(**{RULE: forecasts[anchor]})
        by_spec = []
        for i, spec in enumerate(CHOICES):
            m, _ = veto.evaluate(strict, apply_rule(strict, spec))
            by_spec.append(dict(i=i, anchor=anchor, spec=spec, **m))
        rows.extend(by_spec)
        eligible = [x for x in by_spec if x['lost'] == 0 and x['early'] == x['early_kept']]
        for rule, sets in [('all_first_dates', [x for x in eligible if not x['later']]), ('same_early', eligible)]:
            best = min(sets, key=lambda x: (x['fp'], x['later'], x['i']))
            options.append(dict(anchor=anchor, rule=rule, spec=best['spec'], past_fp=best['fp'], past_before=by_spec[0]['fp']))
    return options, pd.DataFrame(rows)


@threadpool_limits.wrap(limits=2)
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('data', 'markets', 'market-update', 'out'):
        parser.add_argument('--' + arg, type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    raw = veto.read(args.data)
    old_market = veto.read(args.markets).rename(columns={'품목명': 'item'})
    past_view = market_views(raw[raw[DATE].lt(veto.START)], old_market[old_market[DATE].lt(veto.START)])
    panels = {item: frame for item, (frame, _) in event.load_crops(args.data).items()}
    past = pd.concat([auxiliary_scores(panels, past_view, past_view, fold_rows, pd.Timestamp(fold))
                      for fold, fold_rows in historic_candidates(args.data).groupby('fold')], ignore_index=True)
    options, all_past = paired(past)
    all_past.to_csv(args.out / 'past_candidates.csv', index=False)
    past.to_csv(args.out / 'past_scores.csv', index=False)
    c.writejson(args.out / 'protocol_before_test.json', dict(days=[5, 9], rise=.20, chosen=options,
        last_calibration_target=past.future_date.max(), configurations=len(CHOICES)-1,
        inputs_sha={str(f): c.sha(f) for f in [args.data, args.markets, ANCHOR / 'past_forecasts.csv', Path(__file__)]}))

    new_market = veto.read(args.market_update).rename(columns={'품목명': 'item'})
    market = pd.concat([old_market[old_market[DATE].lt(new_market[DATE].min())], new_market], ignore_index=True)
    origins = veto.test_reference()
    current_view = market_views(raw[raw[DATE].le(origins[DATE].max())], market)
    test = auxiliary_scores(panels, past_view, current_view, origins, veto.START)
    reference = veto.read(ANCHOR / 'test_decisions.csv')[KEYS + ['reference_78', 'reference_76_fixed_basket_same_dates']]
    reference = reference.rename(columns={'reference_76_fixed_basket_same_dates': 'reference_75'})
    test = test.merge(reference, on=KEYS, validate='one_to_one')
    records, firsts = [], []
    for cfg in options:
        anchor, rule = cfg['anchor'], cfg['rule']
        active = test.assign(**{RULE: test[anchor]})
        baseline, _ = veto.evaluate(active, active[RULE])
        expected = TEST_COUNTS[anchor]
        if [baseline[x] for x in ('n', 'fp', 'detected', 'early')] != [476, expected, 36, 6]:
            raise ValueError('The archived alarm reference could not be reproduced')
        sent = apply_rule(active, cfg['spec'])
        result, dates = veto.evaluate(active, sent)
        records.append(dict(**cfg, previous_fp=expected, **result))
        firsts.append(dates.assign(anchor=anchor, rule=rule))
        test[f'{anchor}_{rule}'] = sent
    test.to_csv(args.out / 'test_decisions.csv', index=False)
    pd.concat(firsts, ignore_index=True).to_csv(args.out / 'test_first_alerts.csv', index=False)
    summary = pd.DataFrame(records)
    summary.to_csv(args.out / 'test_summary.csv', index=False)
    print(summary.to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
