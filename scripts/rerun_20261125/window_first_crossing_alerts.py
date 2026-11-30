"""Estimate first 20% crossings by calendar lead and protect all earlier true alerts."""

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

import window_preserve_true_alerts as prior


c, DATE, KEYS = prior.c, prior.DATE, prior.KEYS
HORIZONS = (5, 6, 7, 8, 9)
BASE = prior.CHANGES + ('month_sin', 'month_cos', *(f'item_{x}' for x in c.ITEMS))
TIMING = (*BASE, 'lead', 'weekday_sin', 'weekday_cos', 'sunday')
GROUPS = {'interval_direct': ('direct_lr', 'direct_hgb'), 'first_crossing': ('hazard_lr', 'hazard_hgb', 'require_agreement')}


def classify(name):
    if name == 'lr':
        return make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), LogisticRegression(C=.1, max_iter=1000))
    return make_pipeline(SimpleImputer(strategy='median'), HistGradientBoostingClassifier(max_iter=125, max_leaf_nodes=7,
                         min_samples_leaf=30, l2_regularization=2., random_state=c.SEED))


def frame(raw):
    table = prior.states(raw).merge(raw[KEYS + [prior.PRICE]], on=KEYS, validate='one_to_one')
    for item in c.ITEMS:
        table[f'item_{item}'] = table.item.eq(item).astype(int)
    return table


def expand(origin):
    records = []
    for lead in HORIZONS:
        simulated = origin[DATE] + pd.Timedelta(days=lead)
        weekday = simulated.dt.dayofweek
        angle = 2 * np.pi * weekday / 7
        records.append(origin.assign(lead=lead, target_date=simulated, weekday_sin=np.sin(angle), weekday_cos=np.cos(angle),
                                    sunday=weekday.eq(6).astype(int)))
    return pd.concat(records, ignore_index=True).sort_values(KEYS + ['lead'])


def labels(inputs):
    raw_prices = inputs[KEYS + [prior.PRICE]].rename(columns={DATE: 'target_date', prior.PRICE: 'target_price'})
    long = expand(inputs).merge(raw_prices, on=['item', 'target_date'], how='left', validate='many_to_one')
    long['crossed'] = (long.target_price / long[prior.PRICE] - 1).ge(.20)
    prior_hit = long.groupby(KEYS).crossed.cumsum() - long.crossed.astype(int)
    hazard = long[prior_hit.eq(0)].copy()
    response = long.groupby(KEYS).crossed.any().rename('label').reset_index()
    available = long.groupby(KEYS).target_price.count().gt(0).rename('included').reset_index()
    raw = inputs.merge(response, on=KEYS, validate='one_to_one').merge(available, on=KEYS, validate='one_to_one')
    at_risk = hazard.merge(available, on=KEYS, validate='many_to_one')
    return raw[raw.included], at_risk[at_risk.included]


def scores(known, at_risk, features, rows, cutoff):
    current = rows.merge(features[KEYS + list(BASE)], on=KEYS, validate='one_to_one')
    available = current[current.anchor_74]
    trial = expand(available)
    most_recent = cutoff - pd.Timedelta(days=9)
    past = known[known[DATE].lt(most_recent)]
    past_hazard = at_risk[at_risk[DATE].lt(most_recent)]
    if past[DATE].max() + pd.Timedelta(days=9) >= current[DATE].min():
        raise ValueError('The last forecast-window outcome is not available at issue time')
    latest = {}
    for learner in ('lr', 'hgb'):
        model = classify(learner).fit(past[list(BASE)], past.label.astype(int))
        latest[f'direct_{learner}'] = model.predict_proba(available[list(BASE)])[:, 1]
        model = classify(learner).fit(past_hazard[list(TIMING)], past_hazard.crossed.astype(int))
        trial[f'survival_{learner}'] = 1 - model.predict_proba(trial[list(TIMING)])[:, 1]
        probability = 1 - trial.groupby(KEYS)[f'survival_{learner}'].prod()
        latest[f'hazard_{learner}'] = available[KEYS].set_index(KEYS).index.map(probability)
    panel = current.merge(available[KEYS].assign(**latest), on=KEYS, how='left', validate='one_to_one')
    panel['require_agreement'] = panel[['hazard_lr', 'direct_lr']].max(axis=1, skipna=False)
    return panel


def selections(past):
    baseline = prior.counts(past, past.anchor_74)[0]
    table, chosen = [], {}
    for tag, group in GROUPS.items():
        alternatives = [dict(**baseline, family=tag, spec=None)]
        for model, mode, margin, scope in product(group, prior.MODES, prior.MARGINS, prior.SCOPES):
            bounds = prior.cutoff_table(past, model, mode, margin, scope)
            spec = dict(score=model, mode=mode, margin=margin, scope=scope, cuts=bounds)
            count = prior.counts(past, prior.issue(past, spec))[0]
            if count['removed_tp'] or count['lost'] or count['later']:
                raise ValueError('Historical calibration removed a true alert')
            alternatives.append(dict(**count, family=tag, spec=spec))
        table.extend(alternatives)
        best = max(alternatives, key=lambda row: row['removed_fp'])
        chosen[tag] = best
    return chosen, pd.DataFrame(table)


@threadpool_limits.wrap(limits=2)
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('data', 'archive', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    raw = prior.veto.read(a.data)
    inputs = frame(raw[raw[DATE].lt(prior.veto.START)])
    date_outcomes, hazards = labels(inputs)
    passed_scores = set(prior.MODELS) | {'dual'} | set(prior.CHANGES) | {'month_sin', 'month_cos', 'ordinary_alert'}
    old = prior.veto.read(a.archive / 'past_scores.csv').drop(columns=list(passed_scores), errors='ignore')
    assert len(old) == 832
    valid = old.merge(date_outcomes[KEYS + ['label']], on=KEYS, validate='one_to_one')
    if not valid.label.eq(valid.spike_label.astype(bool)).all() or len(valid) != len(old):
        raise ValueError('The new first-crossing labels do not match the original interval outcomes')
    backtest = pd.concat([scores(date_outcomes, hazards, inputs, q, pd.Timestamp(f)) for f, q in old.groupby('fold')], ignore_index=True)
    selected, runs = selections(backtest)
    runs.to_csv(a.out / 'past_candidates.csv', index=False)
    backtest[KEYS + ['fold', 'future_date', 'spike_label', 'anchor_74', *[s for values in GROUPS.values() for s in values]]].to_csv(
        a.out / 'past_scores.csv', index=False)
    c.writejson(a.out / 'protocol_before_test.json', dict(lead=HORIZONS, threshold=.2, selected=selected,
        latest_past_target=old.future_date.max(), hashes={str(p): c.sha(p) for p in (a.data, a.archive / 'past_scores.csv', Path(__file__))}))

    archived = prior.veto.read(a.archive / 'test_decisions.csv')
    archived = archived.drop(columns=list(passed_scores), errors='ignore')
    assessed = scores(date_outcomes, hazards, frame(raw[raw[DATE].le(archived[DATE].max())]), archived, prior.veto.START)
    base, _ = prior.counts(assessed, assessed.anchor_74)
    if [base[k] for k in ('n', 'detected', 'early', 'fp', 'tp')] != [476, 36, 6, 74, 72]:
        raise ValueError('The prior 74/72 reference did not reproduce')
    results, timing = [], []
    for family, spec in selected.items():
        actions = prior.issue(assessed, spec['spec'])
        outcome, pairs = prior.counts(assessed, actions)
        results.append(dict(family=family, spec=spec['spec'], past_fp_reduction=spec['removed_fp'], **outcome))
        timing.append(pairs.assign(method=family))
        assessed[f'alert_{family}'] = actions
    table = pd.DataFrame(results)
    table.to_csv(a.out / 'test_summary.csv', index=False)
    pd.concat(timing).to_csv(a.out / 'test_first_alerts.csv', index=False)
    assessed.to_csv(a.out / 'test_decisions.csv', index=False)
    print(table.drop(columns='spec').to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
