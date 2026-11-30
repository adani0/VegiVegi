"""Require several weak scores under past-only, true-alert-preserving calibration."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

import window_preserve_true_alerts as earlier


c, DATE, KEYS = earlier.c, earlier.DATE, earlier.KEYS
RESULTS = earlier.veto.screen.RESULTS
FILES = {
    'window_market_diffusion_alerts_v01': ('past_scores.csv', 'test_decisions.csv', ['diffusion_lr']),
    'window_fixed_basket_alerts_v01': ('past_forecasts.csv', 'test_decisions.csv', ['basket_hgb', 'two_days']),
}
VOTES = ('seasonal_lr', 'historical_positive_proximity', 'diffusion_lr', 'basket_hgb', 'two_days')
PURGE_RATES = (.05, .10, .15, .20, .25, .30, .35)
CONFIGS = list(product(('past_crop_percentile', 'recent_rank'), PURGE_RATES, (2, 3, 4), ('all', 'additional')))


def score_sources(folder, phase):
    data = earlier.veto.read(folder / ('past_scores.csv' if phase == 'past' else 'test_decisions.csv'))
    for name, (past_name, test_name, columns) in FILES.items():
        src = earlier.veto.read(RESULTS / name / (past_name if phase == 'past' else test_name))
        previous = len(data)
        data = data.merge(src[KEYS + columns], on=KEYS, validate='one_to_one')
        if len(data) != previous:
            raise ValueError('One of the prior scores did not match to its original forecast date')
    return data.sort_values(KEYS)


def add_recent_rank(frame):
    groups = []
    for _, rows in frame.sort_values(DATE).groupby('item'):
        rows = rows.copy()
        for model in VOTES:
            values = rows[model].where(rows.anchor_74).to_numpy()
            rank = np.full(len(values), np.nan)
            trailing = []
            for i, score in enumerate(values):
                if not np.isfinite(score):
                    continue
                recent = np.asarray(trailing[-24:])
                if len(recent) >= 8:
                    rank[i] = ((recent < score).sum() + .5*(recent == score).sum()) / len(recent)
                trailing.append(score)
            rows[f'{model}_rank'] = rank
        groups.append(rows)
    return pd.concat(groups, ignore_index=True)


def calibration(rows, tail, style):
    if style == 'recent_rank':
        return None
    alerts = rows[rows.anchor_74]
    bounds = {}
    for item, group in alerts.groupby('item'):
        sufficient = group[list(VOTES)].notna().sum().ge(10)
        bounds[item] = group[list(VOTES)].loc[:, sufficient].quantile(tail).to_dict()
    return bounds


def decide(rows, rule):
    if rule is None:
        return rows.anchor_74.copy()
    votes = np.zeros(len(rows), dtype=int)
    for model in VOTES:
        if rule['style'] == 'recent_rank':
            below = rows[f'{model}_rank'].le(rule['tail'])
        else:
            limit = rows.item.map({item: values.get(model) for item, values in rule['bounds'].items()}).astype(float)
            below = rows[model].lt(limit)
        votes += below.to_numpy(dtype=int)
    eligible = ~rows[earlier.veto.BASE] if rule['scope'] == 'additional' else True
    return rows.anchor_74 & ~(eligible & (votes >= rule['votes']))


def candidates(past):
    result = []
    for style, tail, votes, scope in CONFIGS:
        rule = dict(style=style, tail=tail, votes=votes, scope=scope, bounds=calibration(past, tail, style))
        actions = decide(past, rule)
        result_row, _ = earlier.counts(past, actions)
        removed = past[past.anchor_74 & ~actions & past.spike_label.eq(0)]
        result.append(dict(**result_row, supporting_folds=removed.fold.nunique(), rule=rule))
    fallback = dict(**earlier.counts(past, past.anchor_74)[0], supporting_folds=0, rule=None)
    eligible = [r for r in result if not r['removed_tp'] and not r['lost'] and not r['later']]
    frozen = {}
    frozen['two_or_more_past_folds'] = max([fallback, *(r for r in eligible if r['supporting_folds'] >= 2)],
                                           key=lambda r: (r['removed_fp'], r['supporting_folds']))
    for style in ('past_crop_percentile', 'recent_rank'):
        frozen[style] = max([fallback, *(r for r in eligible if r['rule']['style'] == style)],
                            key=lambda r: (r['removed_fp'], r['supporting_folds']))
    return frozen, pd.DataFrame(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    past = add_recent_rank(score_sources(a.archive, 'past'))
    if len(past) != 832 or not pd.to_datetime(past.future_date).lt(earlier.veto.START).all():
        raise ValueError('Calibration sources did not match the three past folds')
    frozen, grid = candidates(past)
    grid.to_csv(a.out / 'past_candidates.csv', index=False)
    c.writejson(a.out / 'protocol_before_test.json', dict(frozen=frozen, window_days=[5, 9], rise=.20,
        past_hash=c.sha(a.archive / 'past_scores.csv'), script_hash=c.sha(Path(__file__))))
    test = score_sources(a.archive, 'test')
    assessed = add_recent_rank(pd.concat([past, test], ignore_index=True)).loc[lambda rows: rows.fold.eq('test')].copy()
    baseline, _ = earlier.counts(assessed, assessed.anchor_74)
    if [baseline[k] for k in ('n', 'detected', 'early', 'fp', 'tp')] != [476, 36, 6, 74, 72]:
        raise ValueError('Test baseline does not match the 74/72 alert list')
    results, timings = [], []
    for method, selected in frozen.items():
        active = decide(assessed, selected['rule'])
        summary, dates = earlier.counts(assessed, active)
        results.append(dict(method=method, past_removed_fp=selected['removed_fp'], past_folds=selected['supporting_folds'], **summary))
        timings.append(dates.assign(method=method))
        assessed[f'alert_{method}'] = active
    table = pd.DataFrame(results)
    table.to_csv(a.out / 'test_summary.csv', index=False)
    pd.concat(timings).to_csv(a.out / 'test_first_alerts.csv', index=False)
    assessed.to_csv(a.out / 'test_decisions.csv', index=False)
    print(table.to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
