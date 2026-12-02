"""Compare first alerts and missed exact-day price-spike episodes on matched dates."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from compare_exact7_tail_models import MARKET, dataset
from evaluate_window_external_fno_qwen import paired_ranges
from window_external_cohort import DATE, KEYS, ROOT


ARMS = {
    'quantile_no_market': ('no_market', 'quantile_high'),
    'quantile_market': ('market', 'quantile_high'),
    'quantile_current_no_market': ('no_market', 'quantile_current'),
    'quantile_current_market': ('market', 'quantile_current'),
    'laplace_no_market': ('no_market', 'laplace_high'),
    'laplace_market': ('market', 'laplace_high'),
    'lightgbm_market': ('market', 'tail_high'),
}
COMPARE = (
    ('quantile_no_market', 'quantile_market'),
    ('quantile_current_no_market', 'quantile_current_market'),
    ('laplace_no_market', 'laplace_market'),
    ('lightgbm_market', 'quantile_market'),
    ('lightgbm_market', 'quantile_current_market'),
    ('lightgbm_market', 'laplace_market'),
)


def read(path):
    return pd.read_csv(path, parse_dates=[DATE,'resolved_at'], float_precision='round_trip')


def verify_alerts(frame, thresholds, model):
    cutoff = frame.item.map(thresholds[model])
    if cutoff.isna().any() or not frame[model].ge(cutoff).eq(frame['alert_'+model]).all():
        raise ValueError(f'Archived alerts differ from the past-only thresholds for {model}')
    return cutoff


def diagnostics(past, test, models, thresholds, features, reference):
    headers = [*KEYS,'run_id','spike_label','resolved_at']
    pd.testing.assert_frame_equal(test['market'][headers], test['no_market'][headers])
    pd.testing.assert_frame_equal(test['market'][headers], reference[headers])
    expected = test['market'][headers].merge(features[KEYS+['return7',*MARKET]], on=KEYS,
                                             validate='one_to_one')
    if (len(expected), int(expected.spike_label.sum())) != (464,68):
        raise ValueError('The evaluation dates changed')
    for name, (source, model) in models.items():
        cutoff = verify_alerts(test[source], thresholds[source], model)
        verify_alerts(past[source], thresholds[source], model)
        expected[name+'_score'] = test[source][model]
        expected[name+'_threshold'] = cutoff
        expected[name+'_margin'] = test[source][model]-cutoff
        expected[name+'_alert'] = test[source]['alert_'+model]
    expected['original_alert'] = reference.reference_84
    actual = expected[expected.spike_label.eq(1)].copy()
    episodes = []
    for (item, number), group in actual.groupby(['item','run_id']):
        record = dict(item=item, run_id=number, first_origin=group[DATE].min(),
                      last_origin=group[DATE].max(), first_endpoint=group.resolved_at.min(),
                      last_endpoint=group.resolved_at.max(), positive_dates=len(group),
                      max_actual_return=group.return7.max())
        for name in (*models, 'original'):
            record[name+'_first_alert'] = group.loc[group[name+'_alert'],DATE].min()
            record[name+'_positive_alerts'] = int(group[name+'_alert'].sum())
            if name != 'original':
                closest = group.loc[group[name+'_margin'].idxmax()]
                record[name+'_best_margin'] = closest[name+'_margin']
                record[name+'_best_margin_date'] = closest[DATE]
        episodes.append(record)
    by_episode = pd.DataFrame(episodes).sort_values(['item','first_origin'])
    if len(by_episode) != 33 or by_episode.original_first_alert.notna().sum() != 27:
        raise ValueError('The archived price-spike episode grid changed')
    return actual, by_episode


def comparisons(episodes):
    counts, changes = [], []
    for baseline, proposed in COMPARE:
        ref = episodes[baseline+'_first_alert']
        new = episodes[proposed+'_first_alert']
        earlier = new.lt(ref)
        later = new.gt(ref)
        status = np.select(
            [ref.notna() & new.isna(), ref.isna() & new.notna(), earlier, later, ref.notna() & new.notna()],
            ['baseline_only','proposed_only','both_earlier','both_later','both_same_date'],
            default='neither')
        pair = episodes[['item','run_id','first_origin','last_origin','first_endpoint','last_endpoint',
                         'positive_dates','max_actual_return']].assign(
            baseline=baseline, proposed=proposed, status=status,
            baseline_first_alert=ref, proposed_first_alert=new,
            proposed_best_margin=episodes[proposed+'_best_margin'])
        changes.append(pair)
        for item, group in [('ALL', pair), *pair.groupby('item')]:
            statuses = group.status.value_counts()
            counts.append(dict(baseline=baseline, proposed=proposed, item=item, episodes=len(group),
                               baseline_detected=int(group.baseline_first_alert.notna().sum()),
                               proposed_detected=int(group.proposed_first_alert.notna().sum()),
                               **{name:int(statuses.get(name,0)) for name in (
                                   'baseline_only','proposed_only','both_earlier','both_later',
                                   'both_same_date','neither')}))
    return pd.DataFrame(counts), pd.concat(changes, ignore_index=True)


def ranking_changes(past, test):
    changes = []
    for split, tables in [('past',past), ('test',test)]:
        columns = [*KEYS,'spike_label']
        pd.testing.assert_frame_equal(tables['no_market'][columns], tables['market'][columns])
        scores = tables['market'][columns].copy()
        for model in ('quantile_high','quantile_current','laplace_high','laplace_current','tail_high'):
            scores['old'] = tables['no_market'][model]
            scores['new'] = tables['market'][model]
            if model == 'tail_high':
                np.testing.assert_array_equal(scores.old,scores.new)
                continue
            change, low, high = paired_ranges(scores, 'old', 'new', np.random.default_rng(61))
            changes.append(dict(model=model, split=split, delta_ap=change, lower=low, upper=high))
    return pd.DataFrame(changes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--market', type=Path, required=True)
    parser.add_argument('--no-market', type=Path, default=ROOT/'model_results/exact7_fno_high_v02')
    parser.add_argument('--archive', type=Path, default=ROOT/'model_results/exact7_tail_models_v01')
    parser.add_argument('--data', type=Path,
                        default=ROOT/'data/at_market_rebuilt_exact7_v01/full_panel/national_exact7_with_market_features.csv')
    args = parser.parse_args()
    paths = dict(market=args.market, no_market=args.no_market)
    past, test = ({name:read(path/f'{split}_predictions.csv') for name,path in paths.items()}
                  for split in ('past','test'))
    thresholds = {name:json.loads((path/'protocol_before_test.json').read_text(encoding='utf-8'))['thresholds']
                  for name,path in paths.items()}
    days, episodes = diagnostics(past, test, ARMS, thresholds, dataset(args.data),
                                 read(args.archive/'test_predictions.csv'))
    counts, cases = comparisons(episodes)
    for name, table in [('positive_day_diagnostics',days), ('episode_comparison',episodes),
                        ('episode_overlap',counts), ('episode_pairwise_cases',cases),
                        ('market_paired_ap',ranking_changes(past,test))]:
        table.to_csv(args.market/f'{name}.csv', index=False, encoding='utf-8-sig')
    print(counts[counts.item.eq('ALL')].to_string(index=False))


if __name__ == '__main__':
    main()
