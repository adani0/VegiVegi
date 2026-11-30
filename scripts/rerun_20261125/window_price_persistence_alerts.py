"""Check whether a forecast of repeated price exceedance improves existing alerts."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import window_market_composition_veto as veto
import window_episode_alerts as event


c = veto.c
DATE, KEYS, RULE = veto.DATE, veto.KEYS, veto.RULE
PRICE = event.screen.PRICE
TARGETS = {'one_day': 1, 'two_days': 2}
SCORES = (*TARGETS, 'expected_exceedance_share')
CHOICES = [None, *product(SCORES, np.round(np.arange(.075, .401, .025), 3), ('all', 'additional'))]


def counts(price):
    groups = []
    for item, frame in price.sort_values(KEYS).groupby('item'):
        dates = frame[DATE].to_numpy(dtype='datetime64[D]')
        values = frame[PRICE].to_numpy(dtype=float)
        begin = np.searchsorted(dates, dates + np.timedelta64(5, 'D'))
        end = np.searchsorted(dates, dates + np.timedelta64(9, 'D'), side='right')
        rising = [int((values[a:b] / current - 1. >= .20).sum()) for a, b, current in zip(begin, end, values, strict=True)]
        groups.append(frame[KEYS].assign(days_above_20=rising, window_trading_days=end - begin))
    return pd.concat(groups, ignore_index=True)


def announced_scores(panels, valid):
    predictions = []
    for item, rows in valid.groupby('item'):
        fold = rows.fold.iloc[0]
        date_boundary = veto.START if fold == 'test' else pd.Timestamp(fold)
        panel, keys = panels[item]
        train = panel.loc[panel.all_resolved.lt(date_boundary)]
        if train.empty or train.all_resolved.max() >= date_boundary:
            raise ValueError('The forecast model used an unresolved training event')
        wanted = rows[KEYS].merge(panel[KEYS + keys], on=KEYS, validate='one_to_one')
        prediction = wanted[KEYS].copy()
        for name, threshold in TARGETS.items():
            target = train.days_above_20.ge(threshold).astype(int)
            if target.nunique() < 2:
                prediction[name] = target.mean()
                continue
            model = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), LogisticRegression(C=.1, max_iter=1000))
            prediction[name] = model.fit(train[keys], target).predict_proba(wanted[keys])[:, 1]
        share = train.days_above_20 / train.window_trading_days
        regressor = make_pipeline(SimpleImputer(strategy='median'), HistGradientBoostingRegressor(max_iter=120, max_leaf_nodes=7,
                                   min_samples_leaf=20, l2_regularization=2., random_state=c.SEED))
        prediction['expected_exceedance_share'] = regressor.fit(train[keys], share).predict(wanted[keys]).clip(0, 1)
        prediction['latest_training_result'] = train.all_resolved.max()
        predictions.append(prediction)
    merged = valid.merge(pd.concat(predictions, ignore_index=True), on=KEYS, validate='one_to_one')
    if len(merged) != len(valid) or merged.latest_training_result.ge(merged[DATE]).any():
        raise ValueError('Auxiliary forecasts do not correspond to the original alert dates')
    return merged


def flag(rows, option):
    if option is None:
        return rows[RULE]
    name, cutoff, scope = option
    eligible = ~rows[veto.BASE] if scope == 'additional' else True
    return rows[RULE] & ~(eligible & rows[name].lt(cutoff))


def select(past):
    table = []
    for i, option in enumerate(CHOICES):
        outcome, _ = veto.evaluate(past, flag(past, option))
        table.append(dict(index=i, name=option[0] if option else 'current', **outcome))
    result = pd.DataFrame(table)
    eligible = result[result.lost.eq(0) & result.early.eq(result.early_kept)]
    options = {}
    for label, pool in [('exact_first_dates', eligible[eligible.later.eq(0)]), ('retain_early', eligible),
                        ('two_days_only', eligible[eligible.name.isin(['current', 'two_days'])])]:
        preferred = int(pool.sort_values(['fp', 'later', 'index']).iloc[0]['index'])
        options[label] = CHOICES[preferred]
    return options, result


def make_panel(path):
    counts_by_date = counts(veto.read(path))
    panels = {}
    for item, (frame, groups) in event.load_crops(path).items():
        target = frame.merge(counts_by_date, on=KEYS, validate='one_to_one')
        if not target.days_above_20.ge(1).eq(target.spike_label.astype(bool)).all():
            raise ValueError('The original 20% target differs from the auxiliary labels')
        panels[item] = target, groups['original']
    return panels, counts_by_date


@threadpool_limits.wrap(limits=2)
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    panels, cert = make_panel(args.data)
    history = veto.historical(args.data)
    if not history.future_date.lt(veto.START).all():
        raise ValueError('A calibration label belongs to the test period')
    past = pd.concat([announced_scores(panels, fold) for _, fold in history.groupby('fold')], ignore_index=True)
    options, candidates = select(past)
    candidates.to_csv(args.out / 'past_candidates.csv', index=False)
    past.to_csv(args.out / 'past_scores.csv', index=False)
    c.writejson(args.out / 'protocol_before_test.json', dict(days=[5, 9], label=.20, selected=options,
                latest_calibration_result=history.future_date.max(), data_sha256=c.sha(args.data), script_sha256=c.sha(Path(__file__))))
    test = announced_scores(panels, veto.test_reference()).merge(cert, on=KEYS, validate='one_to_one')
    if not test.days_above_20.ge(1).eq(test.spike_label.astype(bool)).all():
        raise ValueError('An archived test label changed')
    results = []
    for name, option in dict(reference_78=None, **options).items():
        test[f'alert_{name}'] = flag(test, option)
        summary, times = veto.evaluate(test, test[f'alert_{name}'])
        times.to_csv(args.out / f'{name}_first_alerts.csv', index=False)
        results.append(dict(policy=name, option=option, **summary))
    test.to_csv(args.out / 'test_decisions.csv', index=False)
    table = pd.DataFrame(results)
    table.to_csv(args.out / 'test_summary.csv', index=False)
    print(table.to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
