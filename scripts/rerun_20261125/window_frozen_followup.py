"""Extend the exact frozen alert pipeline to newly resolved aT origins."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

import core as c
import window_cabbage_breakout as breakout
import window_cabbage_overheat_veto as overheat
import window_episode_alerts as window
import window_peak_frozen as peak
import window_tabpfn_policy_search as tab


DATE = peak.DATE
FINAL = 'overheat_guard'
CROP_DATE = peak.CROP_DATE
PRICE = peak.PRICE
METHODS = ('tab_alarm', 'repeat_alarm', 'breakout_override', FINAL)
RESULTS = c.ROOT / 'model_results'
PEAK = RESULTS / 'window_peak_frozen_v01/frozen_policy.json'
BREAKOUT = RESULTS / 'window_cabbage_breakout_v01/frozen_breakout_policy.json'
OVERHEAT = RESULTS / 'window_cabbage_overheat_veto_v01/frozen_overheat_policy.json'
OLD_ACTIONS = OVERHEAT.with_name('test_actions_before_outcomes.csv')
OLD_OUTCOMES = peak.WINDOW / 'test_scores.csv'
HISTORY = peak.WINDOW / 'oof_scores.csv'
MODEL_PROTOCOL = peak.WINDOW / 'protocol.json'


def archived_policies(base, checkpoint):
    proto = json.loads(MODEL_PROTOCOL.read_text(encoding='utf-8'))
    expected = proto['inputs_sha256']
    for path, suffix in [(base, '/at_daily.csv'), (checkpoint, '.ckpt')]:
        fingerprint, = [digest for filename, digest in expected.items() if filename.endswith(suffix)]
        if c.sha(path) != fingerprint:
            raise ValueError(f'The frozen input did not match: {path.name}')
    policies = [json.loads(path.read_text(encoding='utf-8')) for path in (PEAK, BREAKOUT, OVERHEAT)]
    if policies[1]['signal'] != 'near_high_momentum' or policies[2]['rule'][0] != 'price_only':
        raise ValueError('The archived price-based rules changed')
    return policies


def combine_sources(base, updates, complete_through):
    old = pd.read_csv(base, parse_dates=[DATE])
    datasets = [old, *(pd.read_csv(path, parse_dates=[DATE]) for path in updates)]
    all_rows = pd.concat(datasets, ignore_index=True)
    all_rows = all_rows[all_rows[DATE].le(complete_through)]
    duplicate = all_rows[all_rows.duplicated(CROP_DATE, keep=False)]
    if duplicate.groupby(CROP_DATE)[['거래물량_kg', '거래금액_원']].nunique().gt(1).any().any():
        raise ValueError('Overlapping official snapshots disagree on amount or volume')
    combined = all_rows.drop_duplicates(CROP_DATE).sort_values(CROP_DATE).reset_index(drop=True)
    if not combined.groupby('item')[DATE].max().eq(complete_through).all():
        raise ValueError('The completed-through trading date is missing in an official snapshot')
    return combined, len(duplicate[CROP_DATE].drop_duplicates()), len(combined) - len(old)


def eligible_origins(raw, archive, complete_through):
    rows = []
    for item, crop in raw.groupby('item'):
        trade_dates = pd.DatetimeIndex(crop[DATE])
        prior = archive[archive.item.eq(item)][DATE].max()
        relevant = crop[crop[DATE].gt(prior) & (crop[DATE] + pd.Timedelta(days=9)).le(complete_through)]
        for date in relevant[DATE]:
            i = trade_dates.searchsorted(date + pd.Timedelta(days=5))
            if i < len(trade_dates) and trade_dates[i] <= date + pd.Timedelta(days=9):
                rows.append((item, date))
    return pd.DataFrame(rows, columns=CROP_DATE)


def predict_new(base, expanded, archive, origins, checkpoint):
    from tabpfn import TabPFNClassifier
    import torch

    torch.set_num_threads(2)
    old_crops = window.load_crops(base)
    current_crops = window.load_crops(expanded)
    records, checks = [], []
    for item, new in origins.groupby('item'):
        old, original_features = old_crops[item]
        panel, now_features = current_crops[item]
        columns = original_features['original']
        if columns != now_features['original']:
            raise ValueError('The frozen feature list changed')
        train = old[old.all_resolved.lt(peak.TEST_START)].sort_values(DATE)
        reference = archive[archive.item.eq(item)].sort_values(DATE)
        archived_features = old.set_index(DATE).loc[reference[DATE], columns]
        requested = pd.Index(reference[DATE]).union(new[DATE])
        target = panel.set_index(DATE, drop=False).loc[requested]
        if not train.all_resolved.lt(peak.TEST_START).all() or not train.all_resolved.lt(target[DATE].min()).all():
            raise ValueError('A training label crossed the original training boundary')
        pd.testing.assert_frame_equal(target.loc[reference[DATE], window.KEY].reset_index(drop=True),
                                      reference[window.KEY].reset_index(drop=True), check_dtype=False)
        # CSV round trips can change accumulated rolling statistics by a few ulps.
        np.testing.assert_allclose(target.loc[reference[DATE], columns], archived_features, equal_nan=True, rtol=1e-9, atol=1e-8)
        model = make_pipeline(SimpleImputer(strategy='median'), TabPFNClassifier(n_estimators=2, model_path=checkpoint,
                              device='cpu', n_jobs=2, random_state=c.SEED, fit_mode='fit_preprocessors'))
        model.fit(train[columns], train.spike_label.astype(int))
        baseline = model.predict_proba(archived_features)[:, 1]
        difference = np.max(np.abs(baseline - reference.base_tabpfn.to_numpy()))
        if difference > 2e-5:
            raise ValueError(f'TabPFN score reproduction differs for {item}: max {difference:g}')
        # Keep the archived batch unchanged. Score each new day by itself so a
        # future prediction row cannot influence the current day's score.
        probability = [model.predict_proba(target.loc[[date], columns])[0, 1] for date in new[DATE]]
        calculated = target.loc[new[DATE], ['item', 'observation_index']].assign(base_tabpfn=probability)
        checks.append(dict(item=item, archived_origins=len(reference), max_absolute_score_difference=float(difference)))
        records.append(calculated.reset_index().assign(fold='test'))
        print(f'{item}: {len(new)} new origins, archived TabPFN score difference {difference:g}', flush=True)
    return pd.concat(records, ignore_index=True), checks


def apply_frozen(raw, expanded, archived, new_scores, policies):
    peak_policy, breakout_policy, overheat_policy = policies
    past = pd.read_csv(HISTORY, parse_dates=[DATE, 'future_date'], float_precision='round_trip')
    present = pd.concat([archived[new_scores.columns], new_scores], ignore_index=True).sort_values(CROP_DATE)
    blocks = []
    for item, part in present.groupby('item'):
        history = past[past.item.eq(item)].sort_values(DATE)
        base = tab.original_alerts(history, part, tab.TAB)
        repeated = tab.suppress_repeats(part, base, 2, .75)
        blocks.append(part.assign(tab_alarm=base, repeat_alarm=repeated))
    decisions = pd.concat(blocks, ignore_index=True)
    price_data = peak.price_features(expanded, historical=False)
    reference = peak.history_rows(peak.price_features(raw, historical=True))
    ranked = peak.score_ranks(decisions.merge(price_data, on=CROP_DATE, validate='one_to_one'), reference)
    chunks = [part.assign(peak_only=peak.decide(part, peak_policy['rule'], peak_policy['thresholds'][item]))
              for item, part in ranked.groupby('item')]
    decided = pd.concat(chunks, ignore_index=True)
    cabbage = breakout.signals_asof(breakout.cabbage_prices(expanded))
    cabbage = cabbage[['near_high', 'near_high_momentum', 'ret1', 'ret3']].reset_index().assign(item=breakout.CABBAGE)
    decided = decided.merge(cabbage, on=CROP_DATE, how='left', validate='one_to_one')
    decided['breakout_override'] = breakout.evaluate_qualification(decided, breakout_policy['signal'], breakout_policy['cutoff'])
    decided[FINAL] = overheat.issue(decided, overheat_policy['rule'], overheat_policy['cutoff'], {})
    cols = CROP_DATE + ['repeat_alarm', 'peak_only', 'breakout_override', FINAL]
    known_actions = pd.read_csv(OLD_ACTIONS, usecols=cols, parse_dates=[DATE]).sort_values(CROP_DATE)
    paired = known_actions.merge(decided, on=CROP_DATE, suffixes=('_known', '_calculated'), validate='one_to_one')
    if len(paired) != len(known_actions) or not all(paired[f'{col}_known'].equals(paired[f'{col}_calculated']) for col in cols[2:]):
        raise ValueError('A frozen alert state changed on archived origins')
    return decided[CROP_DATE + ['observation_index', 'fold', 'base_tabpfn', *METHODS]].sort_values(CROP_DATE)


def outcome_table(expanded, archived, new, decisions):
    panels = window.load_crops(expanded)
    new_outcomes = pd.concat([panels[item][0][window.KEY + ['future_return']].merge(origins, on=CROP_DATE, validate='one_to_one')
                              for item, origins in new.groupby('item')], ignore_index=True)
    old = archived[window.KEY].copy()
    outcomes = pd.concat([old, new_outcomes]).merge(decisions, on=CROP_DATE, validate='one_to_one').sort_values(CROP_DATE)
    if len(outcomes) != len(decisions) or len(new_outcomes) != len(new):
        raise ValueError('A complete new target did not match its forecast')
    old_final_target = old.future_date.max()
    outcomes['whole_window_after_old_labels'] = (outcomes[DATE] + pd.Timedelta(days=5)).gt(old_final_target)
    outcomes = outcomes.merge(new.assign(new_key=True), on=CROP_DATE, how='left', validate='one_to_one').sort_values(CROP_DATE)
    outcomes['new_origin'] = outcomes.new_key.eq(True)
    for item, part in outcomes.groupby('item'):
        episodes = window.episodes(part)
        outcomes.loc[part.index, 'run_id'] = episodes
        new_starts = part.assign(run_id=episodes).loc[lambda frame: frame.run_id.ge(0)].groupby('run_id').new_origin.first()
        outcomes.loc[part.index, 'episode_starts_in_new_period'] = pd.Series(episodes, index=part.index).map(new_starts).eq(True)
    return outcomes, old_final_target


def summary_for(rows, group):
    positives = rows[rows.spike_label.eq(1)]
    runs = positives[['item', 'run_id']].drop_duplicates()
    result = []
    key = ['item', 'run_id']
    baseline_first = positives[positives.tab_alarm].groupby(key)[DATE].min()
    for name in METHODS:
        sent = rows[rows[name]]
        hits = sent[sent.spike_label.eq(1)]
        first = hits.groupby(key)[DATE].min()
        result.append(dict(group=group, method=name, origins=len(rows), positive_origins=len(positives), episodes=len(runs),
                           detected=len(first), fp=int(sent.spike_label.eq(0).sum()), tp=len(hits),
                           original_episodes_lost=len(baseline_first.index.difference(first.index)),
                           original_first_alerts_kept=int(first.reindex(baseline_first.index).eq(baseline_first).sum())))
    return result


@threadpool_limits.wrap(limits=2)
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', required=True, type=Path)
    parser.add_argument('--updates', required=True, nargs='+', type=Path)
    parser.add_argument('--completed-through', required=True, type=pd.Timestamp)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    a = parser.parse_args()
    policies = archived_policies(a.base, a.checkpoint)
    a.out.mkdir(parents=True, exist_ok=False)
    expanded, overlap, added = combine_sources(a.base, a.updates, a.completed_through)
    path = a.out / 'merged_at_daily.csv'
    expanded.to_csv(path, index=False)
    archived = pd.read_csv(OLD_OUTCOMES, parse_dates=[DATE, 'future_date'], float_precision='round_trip')
    origins = eligible_origins(expanded, archived, a.completed_through)
    if origins.empty:
        raise ValueError('No unseen origin has a closed 5–9-day window')
    c.writejson(a.out / 'validation_protocol.json', dict(original_training_cutoff=peak.TEST_START,
        new_source_completed_through=a.completed_through, n_new_forecast_origins=len(origins),
        comparison='Same checkpoint and rules. Maintain the previous notification state. No tuning. '
                   'Reproduce the archived prediction batch and score each new origin individually.',
        sources={str(p): c.sha(p) for p in (a.base, *a.updates, PEAK, BREAKOUT, OVERHEAT, OLD_OUTCOMES, HISTORY, a.checkpoint)},
        script_sha256=c.sha(Path(__file__))))
    new, checks = predict_new(a.base, path, archived, origins, a.checkpoint)
    decisions = apply_frozen(a.base, path, archived, new, policies)
    decisions.merge(origins, on=CROP_DATE, validate='one_to_one').to_csv(a.out / 'new_actions_before_outcomes.csv', index=False)
    outcomes, old_target = outcome_table(path, archived, origins, decisions)
    fresh = outcomes[outcomes.new_origin]
    summary = pd.DataFrame([*summary_for(fresh, 'new_origins'),
                            *summary_for(fresh[fresh.whole_window_after_old_labels], 'whole_window_after_old_labels'),
                            *(m for item, group in fresh.groupby('item') for m in summary_for(group, item))])
    fresh.to_csv(a.out / 'new_outcomes_and_alerts.csv', index=False)
    summary.to_csv(a.out / 'new_period_summary.csv', index=False)
    c.writejson(a.out / 'verification.json', dict(matched_snapshot_overlap=overlap, appended_crop_dates=added,
          previous_latest_origin=archived[DATE].max(), previous_latest_resolved_target_date=old_target,
          forecast_first=fresh[DATE].min(), forecast_last=fresh[DATE].max(),
          previous_alert_actions_reproduced=len(archived), reproduced_scores=checks,
          episodes_started_in_new_period=len(fresh[fresh.episode_starts_in_new_period][['item', 'run_id']].drop_duplicates())))
    print(summary.to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
