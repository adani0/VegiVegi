"""Seal the 65th-percentile policy and evaluate only disjoint forecast windows."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

import core as c
import window_cabbage_two_model_rescue as rescue
import window_breakout_extra_filter as screen
import window_breakout_on_filtered_alerts as overlay
import window_episode_alerts as episode
import window_frozen_followup as followup
import window_required_rise_ablation as ablation


DATE, KEYS = followup.DATE, followup.CROP_DATE
START = ablation.START
FIRST_DISJOINT = pd.Timestamp('2026-11-21')
FINAL = 'two_model_65'
THRESHOLD = .65
SUPPORT = {'base_hgb': 'HistGradientBoosting', 'week_catboost': 'CatBoost', 'extra_trees': 'ExtraTrees'}
SCORE_COLS = ('base_tabpfn', 'plus_required_tabpfn', *SUPPORT)
METHODS = ('tab_alarm', screen.BASE, screen.OVERLAY, FINAL)
ROOT = followup.RESULTS
SCREEN_CONFIG = ROOT / 'window_breakout_extra_filter_v01/frozen_extra_filter.json'
VOTE_CONFIG = ROOT / 'window_cabbage_two_model_sensitivity_v01/specified_cutoffs.json'
OLD_VOTE_ACTIONS = VOTE_CONFIG.with_name('test_decisions_before_audit.csv')
OVERLAY_CONFIG = ROOT / 'window_breakout_on_filtered_alerts_v01/frozen_filtered_overlay.json'
OLD_OVERLAY_ACTIONS = OVERLAY_CONFIG.with_name('alerts_by_origin.csv')


def json_read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def signatures(base, checkpoint):
    modules = [Path(module.__file__) for module in (screen, rescue, followup, overlay, ablation,
                                                    episode.screen.w, episode.screen.w.public)]
    data = [base, checkpoint, followup.PEAK, followup.BREAKOUT, followup.OVERHEAT, followup.OLD_ACTIONS,
            followup.MODEL_PROTOCOL, followup.OLD_OUTCOMES, followup.HISTORY, screen.SCORES,
            SCREEN_CONFIG, VOTE_CONFIG, OLD_VOTE_ACTIONS, OVERLAY_CONFIG, OLD_OVERLAY_ACTIONS]
    return {str(path): c.sha(path) for path in (*data, *modules, Path(__file__))}


def archived_scores():
    columns = episode.KEY + ['fold', 'observation_index', *SCORE_COLS]
    columns.remove('plus_required_tabpfn')
    dates = pd.read_csv(followup.OLD_OUTCOMES, usecols=columns, parse_dates=[DATE, 'future_date'], float_precision='round_trip')
    scored = pd.read_csv(screen.SCORES, usecols=KEYS + ['fold', 'plus_required_tabpfn'], parse_dates=[DATE], float_precision='round_trip')
    return dates.merge(scored, on=KEYS + ['fold'], validate='one_to_one').sort_values(KEYS)


def score_item(item, history, bundles, present, old, new_dates, checkpoint):
    import torch
    from tabpfn import TabPFNClassifier

    torch.set_num_threads(2)
    records = new_dates[KEYS + ['observation_index']].copy()
    new = present.set_index(DATE).loc[new_dates[DATE]]
    previous_features = history.set_index(DATE).loc[old[DATE]]
    train = history[history.all_resolved.lt(START)].sort_values(DATE)
    if train.all_resolved.max() >= new.index.min():
        raise ValueError('A training outcome was not available by the frozen model cutoff')
    original = bundles['original']
    for name, columns in [('base_tabpfn', original), ('plus_required_tabpfn', [*original, ablation.REQUIRED])]:
        classifier = make_pipeline(SimpleImputer(strategy='median'), TabPFNClassifier(n_estimators=2, model_path=checkpoint,
                                   device='cpu', n_jobs=2, random_state=c.SEED, fit_mode='fit_preprocessors'))
        classifier.fit(train[columns], train.spike_label.astype(int))
        past_scores = classifier.predict_proba(previous_features[columns])[:, 1]
        np.testing.assert_allclose(past_scores, old[name], atol=2e-5, rtol=0)
        records[name] = [classifier.predict_proba(new.loc[[date], columns])[0, 1] for date in new.index]
    for name, predictor in SUPPORT.items():
        columns = bundles['week_existing'] if name == 'week_catboost' else original
        np.testing.assert_allclose(c.predict(train, previous_features.reset_index(), columns, predictor), old[name], atol=1e-9, rtol=1e-9)
        records[name] = c.predict(train, new.reset_index(), columns, predictor)
    print(f'{item}: reproduced stored scores; sealed {len(records)} new origins', flush=True)
    return records.assign(fold='test')


def score_origins(base, known_prices, new, old, checkpoint, workers):
    past_crops = episode.load_crops(base)
    historic_highs = ablation.price_reference(base)
    current_highs = ablation.price_reference(known_prices)
    raw = pd.read_csv(known_prices, parse_dates=[DATE]).sort_values(KEYS)
    new_records = []
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn')) as pool:
        for item, sample in new.groupby('item'):
            history, bundles = past_crops[item]
            history = history.merge(historic_highs, on=KEYS, validate='one_to_one')
            current, all_columns = episode.screen.w.add_inputs(raw[raw.item.eq(item)], keep_unresolved=True)
            if bundles['original'] != all_columns['original'] or bundles['week_existing'] != all_columns['season_week']:
                raise ValueError('The archived feature layout changed')
            current = current.merge(current_highs, on=KEYS, validate='one_to_one')
            local_archive = old[old.item.eq(item)].sort_values(DATE)
            new_records.append(pool.submit(score_item, item, history, bundles, current, local_archive, sample, checkpoint))
        return pd.concat([job.result() for job in as_completed(new_records)], ignore_index=True).sort_values(KEYS)


def ranked(rows, history):
    fields = ['hurdle_support', *SUPPORT]
    blocks = []
    for item, part in rows.groupby('item'):
        data = part.copy()
        prior = history[history.item.eq(item)]
        for col in fields:
            ordered = np.sort(prior[col].to_numpy())
            lo = np.searchsorted(ordered, data[col], 'left')
            hi = np.searchsorted(ordered, data[col], 'right')
            data['rank_' + col] = (1. + .5 * (lo + hi)) / (len(ordered) + 2.)
        blocks.append(data)
    return pd.concat(blocks, ignore_index=True).sort_values(KEYS)


def verify_old(new):
    columns = [screen.BASE, screen.OVERLAY, screen.NEW, FINAL]
    previous = pd.read_csv(OLD_VOTE_ACTIONS, parse_dates=[DATE]).rename(columns={'percentile_65': FINAL})
    same = previous[KEYS + columns].merge(new, on=KEYS, suffixes=('_old', '_current'), validate='one_to_one')
    if len(same) != 476 or any(not same[f'{col}_old'].eq(same[f'{col}_current']).all() for col in columns):
        raise ValueError('A known reference or 65th-percentile decision changed')
    reference = pd.read_csv(OLD_OVERLAY_ACTIONS, usecols=KEYS + ['fold', overlay.ORIGINAL], parse_dates=[DATE])
    paired = reference[reference.fold.eq('test')].merge(new, on=KEYS, validate='one_to_one')
    if len(paired) != 476 or not paired[overlay.ORIGINAL].eq(paired.tab_alarm).all():
        raise ValueError('The original TabPFN decision was not reproduced')


def frozen_decisions(base, price_path, old, new, policies):
    base_new_cols = KEYS + ['base_tabpfn', 'fold', 'observation_index']
    base_decisions = followup.apply_frozen(base, price_path, old, new[base_new_cols], policies).rename(columns={followup.FINAL: screen.BASE})
    extras = ['plus_required_tabpfn', *SUPPORT]
    combined = pd.concat([frame[KEYS + extras] for frame in (old, new)])
    features = ablation.price_reference(price_path)
    rows = base_decisions.merge(combined, on=KEYS, validate='one_to_one').merge(features, on=KEYS, validate='one_to_one')
    rows['hurdle_support'] = -rows[ablation.REQUIRED]
    historical, _ = screen.historic_inputs(base)
    rows = ranked(rows, historical)
    if rows[['hurdle_support', *extras]].isna().any().any():
        raise ValueError('A new issue date is missing a required feature or model score')
    config = json_read(OVERLAY_CONFIG)
    selector = json_read(SCREEN_CONFIG)
    if selector['rule'][0] != 'hurdle_support' or json_read(VOTE_CONFIG)['thresholds']['percentile_65'] != THRESHOLD:
        raise ValueError('The user-selected alert policy changed')
    outputs = []
    for item, part in rows.groupby('item'):
        part = part.sort_values(DATE).copy()
        part[screen.OVERLAY] = overlay.add_alerts(part, config['budgeted_cutoffs'][item])
        part[screen.NEW] = screen.flags(part, selector['rule'], selector['cutoff'])
        part[FINAL] = rescue.restore(part, THRESHOLD)
        outputs.append(part)
    result = pd.concat(outputs, ignore_index=True).sort_values(KEYS)
    verify_old(result)
    return result


def seal(args):
    rules = followup.archived_policies(args.base, args.checkpoint)
    old = archived_scores()
    args.out.mkdir(parents=True, exist_ok=False)
    raw, overlap, _ = followup.combine_sources(args.base, args.updates, args.completed_through)
    asof = raw[raw[DATE].le(args.seal_through)].copy()
    path = args.out / 'forecast_input_asof.csv'
    asof.to_csv(path, index=False)
    asof['observation_index'] = asof.groupby('item').cumcount()
    recent = asof.merge(old.groupby('item')[DATE].max().rename('old_end'), on='item', validate='many_to_one')
    recent = recent[recent[DATE].gt(recent.old_end)][KEYS + ['observation_index']]
    if not recent[DATE].eq(FIRST_DISJOINT).any():
        raise ValueError('The first eligible independent date is absent from the sealed forecast')
    new = score_origins(args.base, path, recent, old, args.checkpoint, args.workers)
    actions = frozen_decisions(args.base, path, old, new, rules)
    sealed = actions.merge(recent[KEYS], on=KEYS, validate='one_to_one')
    tape = args.out / 'sealed_forecasts.csv'
    sealed.to_csv(tape, index=False)
    c.writejson(args.out / 'seal_manifest.json', dict(days=[5, 9], increase=.20, votes=2, percentile=65,
        cutoff_date_training=START, first_disjoint_origin=FIRST_DISJOINT,
        old_target_price_last_day=old.future_date.max(), completed_price_date_at_seal=args.completed_through,
        last_sealed_forecast_date=args.seal_through, origins=len(sealed), already_known_decisions_verified=476,
        overlapping_official_rows_verified=overlap, sealed_sha256=c.sha(tape), forecast_input_sha256=c.sha(path),
        snapshots={str(p): c.sha(p) for p in args.updates}, frozen_sources=signatures(args.base, args.checkpoint),
        note='Raw forecast data ends on the last sealed issue date. No holdout outcomes are loaded in sealing. '
             'New TabPFN scores are calculated one issue date at a time. Archived scores carry the two pause states to the boundary.'))
    print(f'Sealed {len(sealed)} forecasts through {args.seal_through.date()}; archived decisions reproduced on all 476 origins.', flush=True)


def compare_windows(outcomes):
    new = outcomes[outcomes.new_origin & outcomes.whole_window_after_old_labels & outcomes[DATE].ge(FIRST_DISJOINT)].copy()
    if new.empty:
        return new, pd.DataFrame(), pd.DataFrame()
    # Episode membership is based on the complete timeline, but first-date comparisons use the disjoint slice only.
    starts = outcomes[outcomes.spike_label.eq(1)].groupby(['item', 'run_id'])[DATE].min()
    new['episode_started_before_slice'] = [starts.get((it, run), pd.NaT) < FIRST_DISJOINT for it, run in zip(new.item, new.run_id, strict=True)]
    pairs = []
    p = new[new.spike_label.eq(1)]
    for (item, run), dates in p.groupby(['item', 'run_id']):
        first = {name: dates.loc[dates[name], DATE].min() for name in METHODS}
        earlier = pd.notna(first[screen.OVERLAY]) and pd.notna(first[screen.BASE]) and first[screen.OVERLAY] < first[screen.BASE]
        pairs.append(dict(item=item, run_id=run, first_positive=starts.loc[(item, run)], early_with_82_policy=earlier, **first))
    pairs = pd.DataFrame(pairs, columns=['item', 'run_id', 'first_positive', 'early_with_82_policy', *METHODS])
    for name in ('first_positive', *METHODS):
        pairs[name] = pd.to_datetime(pairs[name])
    baseline_first = pairs[screen.OVERLAY]
    early_ids = pairs.early_with_82_policy.eq(True)
    summary = []
    for name in METHODS:
        current = pairs[name]
        summary.append(dict(method=name, origins=len(new), positive_origins=len(p), episodes=len(pairs),
          new_episodes=int(pairs.first_positive.ge(FIRST_DISJOINT).sum()), detected=int(current.notna().sum()),
          fp=int((new[name] & new.spike_label.eq(0)).sum()), tp=int((new[name] & new.spike_label.eq(1)).sum()),
          reference_episodes_lost=int((baseline_first.notna() & current.isna()).sum()),
          reference_new_episodes=int((baseline_first.isna() & current.notna()).sum()),
          reference_first_dates_kept=int((baseline_first.notna() & current.eq(baseline_first)).sum()),
          reference_early_episodes=int(early_ids.sum()), reference_early_kept=int((early_ids & current.eq(baseline_first)).sum())))
    return new, pairs, pd.DataFrame(summary)


def evaluate(args):
    manifest = json_read(args.sealed / 'seal_manifest.json')
    tape = args.sealed / 'sealed_forecasts.csv'
    if manifest['sealed_sha256'] != c.sha(tape) or manifest['frozen_sources'] != signatures(args.base, args.checkpoint):
        raise ValueError('A sealed forecast, model or policy changed')
    source = args.sealed / 'forecast_input_asof.csv'
    if manifest['forecast_input_sha256'] != c.sha(source):
        raise ValueError('The frozen as-of trading data changed')
    old = archived_scores()
    prices, _, _ = followup.combine_sources(args.base, args.updates, args.completed_through)
    same = prices[prices[DATE].le(manifest['last_sealed_forecast_date'])].reset_index(drop=True)
    priced_at_seal = pd.read_csv(source, parse_dates=[DATE]).reset_index(drop=True)
    pd.testing.assert_frame_equal(same, priced_at_seal, check_dtype=False, rtol=1e-12, atol=1e-9)
    origins = followup.eligible_origins(prices, old, args.completed_through)
    holdout = origins[origins[DATE].ge(FIRST_DISJOINT)]
    if holdout.empty:
        print('No fully resolved disjoint window as of the supplied data date.', flush=True)
        return
    args.out.mkdir(parents=True, exist_ok=False)
    price_path = args.out / 'at_daily_combined.csv'
    prices.to_csv(price_path, index=False)
    sealed = pd.read_csv(tape, parse_dates=[DATE], float_precision='round_trip')
    new = origins.merge(sealed, on=KEYS, validate='one_to_one')
    if len(new) != len(origins):
        raise ValueError('A mature issue date is not in the sealed run. Do not substitute an unsealed prediction.')
    reference = pd.read_csv(OLD_OVERLAY_ACTIONS, usecols=KEYS + ['fold', 'run_id', overlay.ORIGINAL, screen.BASE, screen.OVERLAY], parse_dates=[DATE])
    reference = reference[reference.fold.eq('test')].rename(columns={overlay.ORIGINAL: 'tab_alarm'})
    final_ref = pd.read_csv(OLD_VOTE_ACTIONS, usecols=KEYS + ['percentile_65'], parse_dates=[DATE]).rename(columns={'percentile_65': FINAL})
    cols = KEYS + ['fold', 'observation_index', 'base_tabpfn', *METHODS]
    baseline = old[KEYS + ['observation_index', 'base_tabpfn']].merge(reference, on=KEYS, validate='one_to_one')
    baseline = baseline.merge(final_ref, on=KEYS, validate='one_to_one')
    decisions = pd.concat([baseline[cols], new[cols]], ignore_index=True).sort_values(KEYS)
    outcomes, boundary = followup.outcome_table(price_path, old, origins, decisions)
    disjoint, firsts, summary = compare_windows(outcomes)
    if len(disjoint) != len(holdout) or boundary != pd.Timestamp('2026-11-25'):
        raise ValueError('The independent evaluation slice did not match its predefined boundary')
    disjoint.to_csv(args.out / 'independent_outcomes_and_alerts.csv', index=False)
    firsts.to_csv(args.out / 'independent_first_alerts.csv', index=False)
    summary.to_csv(args.out / 'independent_summary.csv', index=False)
    c.writejson(args.out / 'verification.json', dict(last_old_target=boundary, first_independent_issue=disjoint[DATE].min(),
        last_independent_issue=disjoint[DATE].max(), forecast_sha256=manifest['sealed_sha256'],
        label_data_through=args.completed_through, evaluated_origins=len(disjoint), backfill_reference_origins=len(origins) - len(disjoint)))
    print(summary.to_string(index=False), flush=True)


@threadpool_limits.wrap(limits=2)
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('seal', 'evaluate'))
    parser.add_argument('--base', required=True, type=Path)
    parser.add_argument('--updates', nargs='+', required=True, type=Path)
    parser.add_argument('--completed-through', required=True, type=pd.Timestamp)
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--seal-through', type=pd.Timestamp, default=FIRST_DISJOINT)
    parser.add_argument('--sealed', type=Path)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if args.stage == 'evaluate' and args.sealed is None:
        parser.error('The evaluation requires --sealed')
    (seal if args.stage == 'seal' else evaluate)(args)


if __name__ == '__main__':
    main()
