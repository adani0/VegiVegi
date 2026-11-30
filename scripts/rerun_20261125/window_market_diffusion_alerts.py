"""Test whether the spread of rising prices helps reject existing false alerts."""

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


c = veto.c
DATE, KEYS, RULE = veto.DATE, veto.KEYS, veto.RULE
VOLUME, PRICE, MARKET = veto.market.VOLUME, veto.market.PRICE, veto.market.MARKET
NATIONAL = ('base_tabpfn', 'base_hgb', 'plus_required_tabpfn', 'ordinary_alert', 'national_ret1', 'national_ret3',
            'national_ret7', 'national_volatility', 'national_volume_change', 'season_sin', 'season_cos',
            *(f'item_{name}' for name in c.ITEMS))
CROSS = tuple(f'{col}_{lag}' for col in ('fraction_up', 'median_return', 'iqr_return', 'within_market_price', 'mix')
              for lag in (1, 3))
DIFFUSION = ('persistent_up', 'newly_up', 'stopped_rising', 'net_breadth_growth', 'durable_big_rises',
             'active_market_concentration', 'breadth_growth_3', 'median_return_growth_3')
GROUPS = {
    'national_lr': NATIONAL,
    'market_lr': NATIONAL + CROSS,
    'diffusion_lr': NATIONAL + CROSS + DIFFUSION,
    'diffusion_hgb': NATIONAL + CROSS + DIFFUSION,
}
THRESHOLDS = tuple(np.round(np.arange(.10, .71, .05), 2))


def diffusion(raw, markets):
    parts = []
    for item, data in markets.groupby('item'):
        dates = raw.loc[raw.item.eq(item), DATE].sort_values().unique()
        p = data.pivot(index=DATE, columns=MARKET, values=PRICE).reindex(dates)
        v = data.pivot(index=DATE, columns=MARKET, values=VOLUME).reindex(dates)
        ret = p / p.shift(1) - 1.
        up = ret.gt(0)
        eligible = ret.notna() & ret.shift(1).notna() & ret.shift(2).notna()
        breadth_sample = eligible.sum(axis=1).where(eligible.sum(axis=1).ge(10))
        share = lambda mask: (mask & eligible).sum(axis=1).div(breadth_sample)
        p1 = up.shift(1, fill_value=False)
        p2 = up.shift(2, fill_value=False)
        weight = v.div(v.sum(axis=1, min_count=1), axis=0)
        parts.append(pd.DataFrame({DATE: dates, 'item': item, 'persistent_up': share(up & (p1 | p2)).to_numpy(),
            'newly_up': share(up & ~p1 & ~p2).to_numpy(), 'stopped_rising': share(~up & p1).to_numpy(),
            'net_breadth_growth': (share(up) - share(p1)).to_numpy(),
            'durable_big_rises': share(ret.ge(.02) & (ret.shift(1).ge(.02) | ret.shift(2).ge(.02))).to_numpy(),
            'active_market_concentration': weight.pow(2).sum(axis=1, min_count=1).to_numpy()}))
    return pd.concat(parts, ignore_index=True)


def features(raw, markets):
    national = raw[KEYS + [PRICE, VOLUME]].sort_values(KEYS).copy()
    price = np.log(national[PRICE]); volume = np.log(national[VOLUME])
    for span in (1, 3, 7):
        national[f'national_ret{span}'] = price.groupby(national.item).diff(span)
    national['national_volatility'] = national.groupby('item').national_ret1.transform(lambda x: x.rolling(7, min_periods=4).std())
    national['national_volume_change'] = volume.groupby(national.item).diff(3)
    phase = 2 * np.pi * national[DATE].dt.dayofyear / 365.25
    national['season_sin'], national['season_cos'] = np.sin(phase), np.cos(phase)
    markets = markets.rename(columns={'품목명': 'item'})
    market = veto.signal(raw, markets).sort_values(KEYS)
    for field, name in [('fraction_up_1', 'breadth_growth_3'), ('median_return_1', 'median_return_growth_3')]:
        market[name] = market.groupby('item')[field].diff(3)
    market['market_ready'] = (market.share_of_national_volume_available.between(.8, 1.2) &
                              market.common_markets_1.ge(10) & market.common_markets_3.ge(10) &
                              market.share_of_current_volume_matched_1.ge(.8) & market.share_of_prior_volume_matched_1.ge(.8))
    records = national.drop(columns=[PRICE, VOLUME]).merge(market, on=KEYS, validate='one_to_one')
    return records.merge(diffusion(raw, markets), on=KEYS, validate='one_to_one')


def prepare(rows, inputs):
    result = rows.merge(inputs, on=KEYS, validate='one_to_one').sort_values(KEYS)
    if len(result) != len(rows):
        raise ValueError('Feature assembly changed the original cohort')
    result['ordinary_alert'] = result[veto.BASE].astype(int)
    for item in c.ITEMS:
        result[f'item_{item}'] = result.item.eq(item).astype(int)
    return result


def predict(known, valid):
    if known.future_date.max() >= valid[DATE].min():
        raise ValueError('An unresolved outcome entered the false-alert model')
    output = valid.copy()
    for name, columns in GROUPS.items():
        subset = known[known[RULE] & (True if name == 'national_lr' else known.market_ready)]
        keep = valid[RULE] & (True if name == 'national_lr' else valid.market_ready)
        output[name] = np.nan
        if subset.spike_label.nunique() < 2 or not keep.any():
            continue
        if name.endswith('hgb'):
            model = make_pipeline(SimpleImputer(strategy='median'), HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=5,
                                  min_samples_leaf=15, l2_regularization=2., random_state=c.SEED))
        else:
            model = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), LogisticRegression(C=.1, max_iter=1000))
        model.fit(subset[list(columns)], subset.spike_label)
        output.loc[keep, name] = model.predict_proba(valid.loc[keep, list(columns)])[:, 1]
    return output


def decide(rows, spec):
    if spec is None:
        return rows[RULE]
    model, cutoff, scope = spec
    available = ~rows[veto.BASE] if scope == 'additional' else True
    return rows[RULE] & ~(available & rows[model].lt(cutoff))


def select(past):
    configs = [None, *product(GROUPS, THRESHOLDS, ('all', 'additional'))]
    reports = []
    for index, spec in enumerate(configs):
        metrics, _ = veto.evaluate(past, decide(past, spec))
        reports.append(dict(index=index, **metrics, model=spec[0] if spec else 'off',
                            cutoff=spec[1] if spec else np.nan, scope=spec[2] if spec else 'off'))
    result = pd.DataFrame(reports)
    protected = result[result.lost.eq(0) & result.early.eq(result.early_kept)]
    choices = {}
    for label, eligible in [('exact_first_dates', protected[protected.later.eq(0)]), ('retain_early', protected)]:
        best = int(eligible.sort_values(['fp', 'later', 'index']).iloc[0]['index'])
        choices[label] = configs[best]
    return choices, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('data', 'markets', 'market-update', 'out'):
        parser.add_argument('--' + field, type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    raw = veto.read(args.data)
    market = veto.read(args.markets)
    past = prepare(veto.historical(args.data), features(raw[raw[DATE].lt(veto.START)], market[market[DATE].lt(veto.START)]))
    if not past.future_date.lt(veto.START).all():
        raise ValueError('The historical cohort contains a later outcome')
    folds = sorted(past.fold.unique())
    oof = []
    walk_forward = []
    for fold in folds[1:]:
        today = predict(past[past.future_date.lt(fold)], past[past.fold.eq(fold)])
        if oof:
            earlier = pd.concat(oof)
            earlier = earlier[earlier.future_date.lt(fold)]
            previous_choices, _ = select(earlier)
            for rule, spec in previous_choices.items():
                measures, _ = veto.evaluate(today, decide(today, spec))
                walk_forward.append(dict(fold=fold, policy=rule, chosen=spec, **measures))
        oof.append(today)
    scored = pd.concat(oof, ignore_index=True)
    choices, selection = select(scored)
    pd.DataFrame(walk_forward).to_csv(args.out / 'earlier_only_threshold_replays.csv', index=False)
    selection.to_csv(args.out / 'past_candidates.csv', index=False)
    scored[KEYS + ['fold', 'future_date', 'spike_label', RULE, *GROUPS]].to_csv(args.out / 'past_scores.csv', index=False)
    c.writejson(args.out / 'protocol_before_test.json', dict(days=[5, 9], rise=.20, selected=choices, features=GROUPS,
        calibration_folds=folds[1:], latest_training_result=past.future_date.max(),
        sources={str(p): c.sha(p) for p in [args.data, args.markets, Path(__file__)]}))
    # Open the new market records and evaluate fixed candidates after the freeze.
    new = veto.read(args.market_update)
    markets = pd.concat([market[market[DATE].lt(new[DATE].min())], new], ignore_index=True)
    archive = veto.test_reference()
    holdout = prepare(archive, features(raw[raw[DATE].le(archive[DATE].max())], markets))
    if len(holdout) != 476 or not holdout.share_of_national_volume_available.notna().all():
        raise ValueError('The full set of market and alert observations is required')
    assessed = predict(past, holdout)
    rows = []
    for label, spec in dict(reference_78=None, **choices).items():
        sent = decide(assessed, spec)
        counts, dates = veto.evaluate(assessed, sent)
        rows.append(dict(policy=label, selected=spec, **counts))
        dates.to_csv(args.out / f'{label}_first_alerts.csv', index=False)
        assessed[f'alert_{label}'] = sent
    if [rows[0][key] for key in ('n', 'detected', 'early', 'fp')] != [476, 36, 6, 78]:
        raise ValueError('Reference alerts do not reproduce the published comparison')
    assessed.to_csv(args.out / 'test_decisions.csv', index=False)
    report = pd.DataFrame(rows)
    report.to_csv(args.out / 'test_summary.csv', index=False)
    print(report.to_string(index=False), flush=True)


if __name__ == '__main__':
    with threadpool_limits(limits=2):
        main()
