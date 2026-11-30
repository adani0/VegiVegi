"""Test whether past-only warning gates can remove false alerts without losing true ones."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler
from threadpoolctl import threadpool_limits

import window_market_composition_veto as veto
import window_market_price_volume_alerts as joint


c = veto.c
DATE, KEYS, RULE = veto.DATE, veto.KEYS, veto.RULE
PRICE, VOLUME = joint.PRICE, joint.VOLUME
ARCHIVE = veto.screen.RESULTS / 'window_market_price_volume_alerts_v01'
SCORE_INPUTS = ('base_tabpfn', 'plus_required_tabpfn', 'base_hgb')
CHANGES = ('price1', 'price3', 'price7', 'price14', 'volume1', 'volume7', 'turn', 'price_jump', 'reversion_gap',
           'volatility', 'price_season_residual', 'volume_season_residual')
MODEL_COLUMNS = (*SCORE_INPUTS, *CHANGES, 'month_sin', 'month_cos', 'ordinary_alert')
MODELS = ('seasonal_lr', 'seasonal_hgb', 'analog_5', 'analog_9', 'historical_positive_proximity')
FAMILIES = {'seasonal_reversal': MODELS[:2], 'analogue_corroboration': MODELS[2:], 'dual_confirmation': ('dual',)}
MODES = ('pooled', 'crop')
MARGINS = (0., .025, .05, .10)
SCOPES = ('all', 'additional')


def seasonal_median(series, doys, dates):
    values = series.to_numpy(dtype=float)
    days = dates.to_numpy(dtype='datetime64[D]')
    out = np.full(len(days), np.nan)
    for i, day in enumerate(days):
        end = days.searchsorted(day - np.timedelta64(180, 'D'), side='right')
        distance = np.abs(doys[:end] - doys[i])
        near = np.minimum(distance, 366 - distance) <= 21
        if near.sum() >= 12:
            out[i] = np.median(values[:end][near])
    return out


def states(prices):
    blocks = []
    for item, crop in prices.sort_values(KEYS).groupby('item'):
        crop = crop.reset_index(drop=True)
        days = crop[DATE].dt.dayofyear.to_numpy()
        phase = 2 * np.pi * days / 365.25
        p, q = np.log(crop[PRICE]), np.log(crop[VOLUME])
        daily = p.diff()
        vol = daily.shift(1).rolling(28, min_periods=14).std().clip(lower=.02)
        ref = p.shift(1).rolling(28, min_periods=14).median()
        features = crop[KEYS].assign(price1=daily, price3=p.diff(3), price7=p.diff(7), price14=p.diff(14),
            volume1=q.diff(), volume7=q.diff(7), turn=daily-p.diff(3).shift(1)/3,
            price_jump=daily/vol, reversion_gap=(p-ref)/vol, volatility=vol,
            price_season_residual=p-seasonal_median(p, days, crop[DATE]),
            volume_season_residual=q-seasonal_median(q, days, crop[DATE]),
            month_sin=np.sin(phase), month_cos=np.cos(phase))
        blocks.append(features)
    return pd.concat(blocks, ignore_index=True)


def load_history(path, feature_table):
    previous = veto.read(ARCHIVE / 'past_scores.csv')
    settings = json.loads((ARCHIVE / 'protocol_before_test.json').read_text(encoding='utf-8'))
    locked = next(row['spec'] for row in settings['selected'] if row['anchor'] == 'reference_75' and row['kind'] == 'same_dates')
    if locked != ['joint_price_volume_lr', .10, 'all']:
        raise ValueError('The earlier 74-false-alert anchor differs from the archived experiment')
    keep = KEYS + ['reference_75', 'joint_price_volume_lr']
    result = veto.historical(path).merge(previous[keep], on=KEYS, how='left', validate='one_to_one')
    result = result.merge(feature_table, on=KEYS, validate='one_to_one')
    result['scored_anchor'] = result.reference_75.notna()
    result['anchor_74'] = result.reference_75.eq(True) & ~result.joint_price_volume_lr.lt(.10)
    result['training_alert'] = result.anchor_74.where(result.scored_anchor, result[RULE])
    result['ordinary_alert'] = result[veto.BASE].astype(int)
    return result.sort_values(KEYS)


def nearest_distinct(distances, dates, items, k):
    scans = []
    for ix in np.argsort(distances, kind='stable'):
        if any(items[ix] == items[j] and abs((dates[ix] - dates[j]).days) < 24 for j in scans):
            continue
        scans.append(ix)
        if len(scans) == k:
            break
    return np.asarray(scans, dtype=int)


def predictions(history, future, cutoff):
    train = history[history.training_alert & history.future_date.lt(cutoff)]
    if train.empty or train.future_date.max() >= future[DATE].min() or train.spike_label.nunique() != 2:
        raise ValueError('New gates require both true and false alerts known before the prediction date')
    filtered = future[future.anchor_74]
    merged = future.copy()
    merged[list(MODELS)] = np.nan
    if filtered.empty:
        return merged
    years = pd.get_dummies(pd.concat([train.item, filtered.item]), dtype=float)
    data = train[list(MODEL_COLUMNS)].assign(**{f'crop_{i}': years.iloc[:len(train)][i].to_numpy() for i in years})
    inference = filtered[list(MODEL_COLUMNS)].assign(**{f'crop_{i}': years.iloc[len(train):][i].to_numpy() for i in years})
    label = train.spike_label.to_numpy(dtype=int)
    for code, classifier in [('seasonal_lr', LogisticRegression(C=.075, max_iter=1000)),
                             ('seasonal_hgb', HistGradientBoostingClassifier(max_iter=80, max_leaf_nodes=5,
                               min_samples_leaf=16, l2_regularization=3., random_state=c.SEED))]:
        model = make_pipeline(SimpleImputer(strategy='median', add_indicator=True), RobustScaler(), classifier)
        merged.loc[filtered.index, code] = model.fit(data, label).predict_proba(inference)[:, 1]
    scaler = make_pipeline(SimpleImputer(strategy='median'), RobustScaler())
    x = scaler.fit_transform(train[list(MODEL_COLUMNS)]).clip(-6, 6)
    z = scaler.transform(filtered[list(MODEL_COLUMNS)]).clip(-6, 6)
    items, dates = train.item.to_numpy(), train[DATE].to_list()
    for ix, candidate, vector in zip(filtered.index, filtered.item, z, strict=True):
        distances = np.sqrt(np.mean((x-vector)**2, axis=1)) + .25 * (items != candidate)
        picked = nearest_distinct(distances, dates, items, 9)
        for k in (5, 9):
            if len(picked) >= k:
                chosen = picked[:k]
                weight = 1/(.25 + distances[chosen])
                merged.loc[ix, f'analog_{k}'] = np.average(label[chosen], weights=weight)
        positive = distances[label == 1].min()
        negative = distances[label == 0].min()
        merged.loc[ix, 'historical_positive_proximity'] = negative / (positive + negative + 1e-12)
    merged['dual'] = merged[['seasonal_lr', 'historical_positive_proximity']].max(axis=1, skipna=False)
    return merged


def cutoff_table(known, score, mode, margin, scope):
    alerts = known[known.anchor_74 & (True if scope == 'all' else ~known[veto.BASE])]
    groups = [('all', alerts)] if mode == 'pooled' else list(alerts.groupby('item'))
    cuts = {}
    for item, sample in groups:
        valid = sample[score].dropna()
        good = sample.loc[sample.spike_label.eq(1), score].dropna()
        if len(good) < 8:
            continue
        iqr = valid.quantile(.75)-valid.quantile(.25)
        cuts[item] = float(good.min() - margin*iqr)
    return cuts


def issue(rows, spec):
    if spec is None:
        return rows.anchor_74.copy()
    scope, score, cuts = spec['scope'], spec['score'], spec['cuts']
    target = cuts.get('all') if spec['mode'] == 'pooled' else rows.item.map(cuts)
    if target is None:
        return rows.anchor_74.copy()
    active = True if scope == 'all' else ~rows[veto.BASE]
    return rows.anchor_74 & ~(active & rows[score].lt(target))


def counts(rows, actions):
    dropped = rows.anchor_74 & ~actions
    observed = rows.assign(**{RULE: rows.anchor_74})
    summary, timing = veto.evaluate(observed, actions)
    return dict(**summary, removed_tp=int((dropped & rows.spike_label.eq(1)).sum()),
                removed_fp=int((dropped & rows.spike_label.eq(0)).sum())), timing


def select(past):
    base, _ = counts(past, past.anchor_74)
    results = []
    selected = {}
    for family, names in FAMILIES.items():
        choices = [dict(family=family, spec=None, **base)]
        for name, mode, margin, scope in product(names, MODES, MARGINS, SCOPES):
            cuts = cutoff_table(past, name, mode, margin, scope)
            spec = dict(score=name, mode=mode, margin=margin, scope=scope, cuts=cuts)
            evaluation, _ = counts(past, issue(past, spec))
            if evaluation['removed_tp'] or evaluation['lost'] or evaluation['later']:
                raise ValueError('A future candidate must preserve all historical true alerts and first dates')
            choices.append(dict(family=family, spec=spec, **evaluation))
        best = max(choices, key=lambda row: row['removed_fp'])
        selected[family] = best['spec']
        results.extend(choices)
    return selected, pd.DataFrame(results)


@threadpool_limits.wrap(limits=2)
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('data', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    raw = veto.read(a.data)
    past_states = states(raw[raw[DATE].lt(veto.START)])
    history = load_history(a.data, past_states)
    folds = sorted(history.loc[history.scored_anchor, 'fold'].unique())
    past = pd.concat([predictions(history, history[history.fold.eq(f)], pd.Timestamp(f)) for f in folds], ignore_index=True)
    if len(past) != 832 or not past.future_date.lt(veto.START).all():
        raise ValueError('Calibration must use the three archived past folds only')
    selected, scenarios = select(past)
    scenarios.to_csv(a.out / 'past_candidates.csv', index=False)
    past.to_csv(a.out / 'past_scores.csv', index=False)
    protocols = []
    for family, spec in selected.items():
        evidence, _ = counts(past, issue(past, spec))
        protocols.append(dict(family=family, spec=spec, past_removed_fp=evidence['removed_fp'], past_removed_tp=evidence['removed_tp']))
    c.writejson(a.out / 'protocol_before_test.json', dict(horizon=[5, 9], threshold=.20, family_selections=protocols,
        past_folds=folds, latest_calibration_target=past.future_date.max(), min_success_examples=8,
        hashes={str(p): c.sha(p) for p in (a.data, ARCHIVE / 'past_scores.csv', Path(__file__))}))

    archived = veto.read(ARCHIVE / 'test_decisions.csv')[KEYS + ['reference_75_same_dates']]
    origins = veto.test_reference()
    test_states = states(raw[raw[DATE].le(origins[DATE].max())])
    test = origins.merge(archived.rename(columns={'reference_75_same_dates': 'anchor_74'}), on=KEYS, validate='one_to_one')
    test = test.merge(test_states, on=KEYS, validate='one_to_one').assign(ordinary_alert=test[veto.BASE].astype(int))
    assessed = predictions(history, test, veto.START)
    original, _ = counts(assessed, assessed.anchor_74)
    if [original[k] for k in ('n', 'detected', 'early', 'fp', 'tp')] != [476, 36, 6, 74, 72]:
        raise ValueError('The exact 74-false-alert and 72-true-alert anchor did not reproduce')
    results, timings = [], []
    for name, spec in dict(reference_74=None, **selected).items():
        active = issue(assessed, spec)
        metrics, dates = counts(assessed, active)
        results.append(dict(method=name, spec=spec, **metrics))
        timings.append(dates.assign(method=name))
        assessed[f'alert_{name}'] = active
    assessed.to_csv(a.out / 'test_decisions.csv', index=False)
    pd.concat(timings, ignore_index=True).to_csv(a.out / 'test_first_alerts.csv', index=False)
    table = pd.DataFrame(results)
    table.to_csv(a.out / 'test_summary.csv', index=False)
    print(table.drop(columns='spec').to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
