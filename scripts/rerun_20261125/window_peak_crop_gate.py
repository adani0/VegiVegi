"""Replay the frozen peak rule only for crops eligible in the historical folds."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import core as c
import window_episode_alerts as ep
import window_peak_frozen as peak


BASELINE = 0
MIN_IMPROVED_FOLDS = 2
CABBAGE = '배추'


def load_prior(prior):
    return json.loads((prior / 'frozen_policy.json').read_text(encoding='utf-8'))


def frozen_inputs(prior, raw):
    paths = (prior / 'frozen_policy.json', prior / 'historical_per_crop_fold.csv')
    return {**peak.history_digest(raw), **{str(p): c.sha(p) for p in paths}}


def freeze(raw, prior, out):
    out.mkdir(parents=True, exist_ok=False)
    locked = load_prior(prior)
    if locked['history_sha256'] != peak.history_digest(raw):
        raise ValueError('The past inputs no longer match the frozen rule')
    rows = pd.read_csv(prior / 'historical_per_crop_fold.csv', parse_dates=['fold'])
    compare_keys = ['item', 'fold']
    baseline = rows[rows.rule.eq(BASELINE)]
    selected = rows[rows.rule.eq(locked['rule_id'])]
    matched = baseline.merge(selected, on=compare_keys, suffixes=('_base', '_peak'), validate='one_to_one')
    if len(matched) != len(baseline) or set(matched.item) != set(c.ITEMS) or not matched.n_base.eq(matched.n_peak).all():
        raise ValueError('The historical crop samples differ')
    # These are calendar quarters in the deployment season, independent of outcomes.
    issue_month = pd.Timestamp(peak.TEST_START).month
    matched['same_season'] = matched.fold.dt.month.ge(issue_month)
    matched['false_saved'] = matched.fp_base - matched.fp_peak
    matched['first_and_episodes_kept'] = matched.first_lost_peak.eq(0) & matched.lost_peak.eq(0)
    decisions = []
    for item, group in matched.groupby('item'):
        improvement = group.false_saved.gt(0)
        kept = bool(group.first_and_episodes_kept.all())
        recurring = int(improvement.sum())
        seasonal = int((improvement & group.same_season).sum())
        use = kept and recurring >= MIN_IMPROVED_FOLDS and seasonal >= 1 and bool(group.false_saved.ge(0).all())
        decisions.append(dict(item=item, apply_peak=use, past_episodes=int(group.detected_base.sum()),
                              past_fp_baseline=int(group.fp_base.sum()), past_fp_peak=int(group.fp_peak.sum()),
                              improved_folds=recurring, improved_same_season=seasonal, all_first_kept=kept))
    decisions = pd.DataFrame(decisions)
    picks = decisions.loc[decisions.apply_peak, 'item'].tolist()
    config = dict(schema=1, frozen_rule_id=locked['rule_id'], rule=locked['rule'], thresholds=locked['thresholds'],
                  crops=picks, eligibility='No historical losses of episodes, first alerts or false-alert savings in any quarter. '
                  'False alerts must decrease in at least two historical quarters, including at least one July–December quarter.',
                  same_season_start_month=issue_month, minimum_improved_quarters=MIN_IMPROVED_FOLDS,
                  inputs=frozen_inputs(prior, raw), script_sha256=c.sha(Path(__file__)))
    matched.to_csv(out / 'past_crop_quarters.csv', index=False)
    decisions.to_csv(out / 'past_crop_selection.csv', index=False)
    c.writejson(out / 'frozen_crop_policy.json', config)
    print(decisions.to_string(index=False), flush=True)


def test_decisions(raw, config, prior, out):
    blind = pd.read_csv(prior / 'frozen_test_actions.csv', usecols=peak.CROP_DATE + ['repeat_alarm', 'issued'],
                        parse_dates=[peak.DATE]).rename(columns={'issued': 'previous_peak'})
    prices = peak.price_features(raw, historical=False)
    history = peak.history_rows(prices[prices[peak.DATE].lt(peak.TEST_START)])
    scored = peak.score_ranks(blind.merge(prices, on=peak.CROP_DATE, validate='one_to_one'), history)
    actions = []
    for item, part in scored.groupby('item'):
        mask = peak.decide(part, config['rule'], config['thresholds'][item])
        if not np.array_equal(mask, part.previous_peak.to_numpy(dtype=bool)):
            raise ValueError('The previous frozen rule did not reproduce on the same alert dates')
        issued = mask if item in config['crops'] else part.repeat_alarm.to_numpy(dtype=bool)
        actions.append(part[peak.CROP_DATE + ['repeat_alarm', 'previous_peak']].assign(issued=issued))
    actions = pd.concat(actions).sort_values(peak.CROP_DATE)
    if len(actions) != 476:
        raise ValueError('The test date set changed')
    actions.to_csv(out / 'test_actions_before_outcomes.csv', index=False)
    return actions, scored, history


def test_outcomes(actions):
    reference = pd.read_csv(peak.PREVIOUS / 'test_alerts.csv', usecols=ep.KEY + ['model', 'tab_alert'],
                            parse_dates=[peak.DATE, 'future_date'])
    reference = reference[reference.model.eq('TabPFN')].drop(columns='model').rename(columns={'tab_alert': 'tab_alarm'})
    positions = pd.read_csv(peak.WINDOW / 'test_scores.csv', usecols=peak.CROP_DATE + ['observation_index'],
                            parse_dates=[peak.DATE])
    match = actions.merge(reference, on=peak.CROP_DATE, validate='one_to_one').merge(positions, on=peak.CROP_DATE, validate='one_to_one')
    if len(match) != len(actions):
        raise ValueError('Incomplete test outcomes')
    return match.assign(fold='test').sort_values(peak.CROP_DATE)


def diagnose_cabbage(raw, match, scores, history, config, out):
    item = CABBAGE
    crop = match[match.item.eq(item)].merge(scores[peak.CROP_DATE + ['recent_weighted14', 'rank_recent_weighted14']],
                                          on=peak.CROP_DATE, validate='one_to_one').sort_values(peak.DATE)
    crop['run'] = ep.episodes(crop)
    hits = crop[crop.repeat_alarm & crop.run.ge(0)]
    raw = pd.read_csv(raw, usecols=peak.CROP_DATE + [peak.PRICE], parse_dates=[peak.DATE])
    series = raw[raw.item.eq(item)].set_index(peak.DATE)[peak.PRICE].sort_index()
    rows = []
    for run, run_hits in hits.groupby('run'):
        members = crop[crop.run.eq(run)]
        for _, row in run_hits.iterrows():
            date = row[peak.DATE]
            current = series.at[date]
            trailing = series[(series.index >= date - pd.Timedelta(days=14)) & (series.index < date)]
            future = series.loc[date + pd.Timedelta(days=5):date + pd.Timedelta(days=9)]
            if future.empty or future.max() < current * peak.TARGET:
                raise ValueError('A positive warning does not match the price path')
            rank = row.rank_recent_weighted14
            rows.append(dict(run=run, episode_first_day=members[peak.DATE].min(), episode_last_day=members[peak.DATE].max(),
                             issue_date=date, first_hit=date == run_hits[peak.DATE].min(), repeat_hits=len(run_hits),
                             episode_lost=not run_hits.previous_peak.any(), alert_kept=row.previous_peak,
                             asof_price=current, trailing_high14=trailing.max(),
                             weighted_high14=current * np.exp(row.recent_weighted14),
                             weighted_drawdown=1 - np.exp(-row.recent_weighted14), rank=rank,
                             cutoff=config['thresholds'][item], realized_peak=future.max(), realized_peak_date=future.idxmax(),
                             realized_max_return=future.max() / current - 1., above_trailing_peak=bool(future.max() > trailing.max())))
    details = pd.DataFrame(rows)
    if details.loc[details.episode_lost, 'run'].nunique() != 6:
        raise ValueError('The cabbage episode count did not reproduce')
    details.to_csv(out / 'cabbage_episode_audit.csv', index=False)
    firsts = details[details.first_hit]
    counts = firsts.groupby('episode_lost').agg(n=('run', 'size'), rank_median=('rank', 'median'),
             weighted_drawdown_median=('weighted_drawdown', 'median'), above_14d_high=('above_trailing_peak', 'sum'))
    counts.to_csv(out / 'cabbage_first_hit_summary.csv')

    folds = sorted(history.fold.unique())
    historical = [peak.first_hit_rows(peak.score_ranks(history[history.fold.eq(fold) & history.item.eq(item)],
                   history[history.future_date.lt(fold)])) for fold in folds[1:]]
    old_firsts = pd.concat(historical).copy()
    old_firsts['weighted_drawdown'] = 1 - np.exp(-old_firsts.recent_weighted14)
    keep = [peak.DATE, 'fold', 'run', 'rank_recent_weighted14', 'weighted_drawdown']
    old_firsts[keep].to_csv(out / 'cabbage_past_first_hits.csv', index=False)
    print(counts.to_string(), flush=True)


def replay(raw, prior, out):
    path = out / 'frozen_crop_policy.json'
    frozen_hash = c.sha(path)
    config = json.loads(path.read_text(encoding='utf-8'))
    if config['inputs'] != frozen_inputs(prior, raw) or config['script_sha256'] != c.sha(Path(__file__)):
        raise ValueError('The frozen policy inputs changed')
    actions, scores, history = test_decisions(raw, config, prior, out)
    match = test_outcomes(actions)
    details = pd.DataFrame([dict(item=item, method=method, **peak.metrics(part, part[method].to_numpy(dtype=bool)))
                            for item, part in match.groupby('item') for method in ('repeat_alarm', 'previous_peak', 'issued')])
    summary = details.groupby('method').sum(numeric_only=True)
    if summary.loc['repeat_alarm', ['n', 'detected', 'fp']].tolist() != [476, 36, 78] or c.sha(path) != frozen_hash:
        raise ValueError('The same sample or frozen crop policy did not reproduce')
    details.to_csv(out / 'test_per_crop.csv', index=False)
    summary.to_csv(out / 'test_summary.csv')
    match[match.repeat_alarm & ~match.issued].to_csv(out / 'test_removed_alarms.csv', index=False)
    diagnose_cabbage(raw, match, scores, history, config, out)
    print(summary.to_string(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('freeze', 'replay'))
    parser.add_argument('raw', type=Path)
    parser.add_argument('prior', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    (freeze if args.stage == 'freeze' else replay)(args.raw, args.prior, args.out)


if __name__ == '__main__':
    main()
