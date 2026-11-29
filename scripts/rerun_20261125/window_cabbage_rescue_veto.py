"""Screen restored cabbage alerts with a filter selected on earlier folds only."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import core as c
import window_cabbage_breakout as breakout
import window_peak_frozen as peak
from window_horizon_confirmation import HORIZONS, VOTERS
from window_peak_crop_gate import CABBAGE, load_prior, test_outcomes


DATE = peak.DATE
VOLUME = '거래물량_kg'
MODEL_SCORES = ('base_tabpfn', 'week_catboost', 'base_hgb', 'extra_trees')
RAW_SCORES = (*MODEL_SCORES, 'point_max', 'point_mean', 'ret1', 'ret3', 'slope7', 'volume_scarcity', 'volume_abundance')
RULE_SIGNALS = (*RAW_SCORES, 'model_median', 'forecast_consensus', 'forecast_or_momentum', 'forecast_or_scarcity')
MARGINS = (0., .05, .10)
LOW_RANKS = (.10, .20, .30)
MIN_FIRSTS = 3
METHOD = 'extra_veto'
LOCKED = 'breakout_override'


def trade_inputs(raw, historical):
    prices = breakout.cabbage_prices(raw, historical=historical)
    frame = breakout.signals_asof(prices)
    volume = pd.read_csv(raw, usecols=peak.CROP_DATE + [VOLUME], parse_dates=[DATE])
    volume = volume[volume.item.eq(CABBAGE)].set_index(DATE)[VOLUME].sort_index().reindex(prices.index)
    median = volume.rolling('14D', closed='left', min_periods=4).median()
    frame['volume_abundance'] = np.log(volume.where(volume.gt(0))) - np.log(median.where(median.gt(0)))
    frame['volume_scarcity'] = -frame.volume_abundance
    return frame


def archive_scores(phase):
    scores = pd.read_csv(peak.WINDOW / f'{phase}_scores.csv', usecols=peak.CROP_DATE + ['fold', 'max_resolved_training_date', *MODEL_SCORES],
                         parse_dates=[DATE, 'max_resolved_training_date'])
    scores = scores[scores.item.eq(CABBAGE)]
    point = pd.read_csv(HORIZONS / f'horizon_{phase}_predictions.csv',
                        usecols=peak.CROP_DATE + ['fold', 'target', 'score', 'train_target_max'], parse_dates=[DATE, 'train_target_max'])
    point = point[point.item.eq(CABBAGE) & point.target.isin(VOTERS)]
    if not (scores.max_resolved_training_date.lt(scores[DATE]).all() and point.train_target_max.lt(point[DATE]).all()):
        raise ValueError('A model used a price outcome unavailable at issuance')
    point = point.pivot(index=peak.CROP_DATE + ['fold'], columns='target', values='score').reset_index()
    point['point_max'] = point[list(VOTERS)].max(axis=1, skipna=False)
    point['point_mean'] = point[list(VOTERS)].mean(axis=1, skipna=False)
    return scores.merge(point[peak.CROP_DATE + ['fold', 'point_max', 'point_mean']],
                        on=peak.CROP_DATE + ['fold'], validate='one_to_one')


def align(frame, features, archive):
    merged = frame.merge(archive.drop(columns=['max_resolved_training_date']), on=peak.CROP_DATE + ['fold'], validate='one_to_one')
    names = ['near_high', 'ret1', 'ret3', 'slope7', 'volume_abundance', 'volume_scarcity']
    merged = merged.merge(features[names].reset_index(), on=DATE, validate='one_to_one').sort_values(DATE)
    if len(merged) != len(frame) or merged[list(MODEL_SCORES) + ['point_max', 'point_mean']].isna().any().any():
        raise ValueError('The archived alert origins or corroborating scores are incomplete')
    return merged


def to_ranks(part, earlier):
    part = part.copy()
    for signal in RAW_SCORES:
        history = np.sort(earlier[signal].dropna().to_numpy())
        vals = part[signal].to_numpy()
        left = np.searchsorted(history, vals, side='left')
        right = np.searchsorted(history, vals, side='right')
        part['rank_' + signal] = np.where(np.isfinite(vals), (1 + .5 * (left + right)) / (len(history) + 2), np.nan)
    part['rank_model_median'] = part[['rank_' + name for name in MODEL_SCORES]].median(axis=1)
    part['rank_forecast_consensus'] = part[['rank_model_median', 'rank_point_max']].mean(axis=1)
    part['rank_forecast_or_momentum'] = part[['rank_forecast_consensus', 'rank_ret3']].max(axis=1)
    part['rank_forecast_or_scarcity'] = part[['rank_forecast_consensus', 'rank_volume_scarcity']].max(axis=1)
    return part


def early_replay(raw, base_policy, override_policy):
    panel = breakout.training_panel(breakout.cabbage_prices(raw, historical=True))
    folds, blocks = breakout.history_frames(raw, base_policy, panel)
    archive = archive_scores('oof')
    asof = trade_inputs(raw, historical=True)
    enriched = []
    for index, block in enumerate(blocks):
        active = block[block.item.eq(CABBAGE)]
        before = pd.concat(blocks[:index]) if index else block.iloc[:0]
        first = peak.first_hit_rows(before[before.item.eq(CABBAGE) & before.resolved_date.lt(folds[index])])
        cut = breakout.rescuer_threshold(first[first.breakout.eq(True)], override_policy['signal'], override_policy['margin'])
        active = active.assign(breakout_override=breakout.evaluate_qualification(active, override_policy['signal'], cut))
        retained = peak.MODEL_KEY + ['observation_index', 'tab_alarm', 'repeat_alarm', 'peak_only', LOCKED, 'breakout']
        enriched.append(align(active[retained], asof, archive))
    return folds, pd.concat(enriched, ignore_index=True)


def protected_firsts(rows):
    first = peak.first_hit_rows(rows)
    return first[first.near_high.ge(1. / peak.TARGET)]


def cutoff(known, signal, calibration, value):
    if calibration == 'fixed_rank':
        return value
    field = 'rank_' + signal
    first = protected_firsts(known) if calibration == 'shallow_first' else peak.first_hit_rows(known)
    if calibration == 'breakout_first':
        first = first[first.breakout.eq(True)]
    sample = first[field].dropna()
    return float(sample.min() - value) if len(sample) >= MIN_FIRSTS else None


def issue(part, signal, threshold):
    locked = part[LOCKED].to_numpy(dtype=bool)
    if threshold is None:
        return locked
    weed = ~part.peak_only.to_numpy(dtype=bool) & part['rank_' + signal].lt(threshold).to_numpy()
    return locked & ~weed


def hashes(raw, peak_root, breakout_root):
    files = [breakout_root / 'frozen_breakout_policy.json', peak_root / 'frozen_policy.json', HORIZONS / 'horizon_oof_predictions.csv']
    return {**peak.history_digest(raw), **{str(path): c.sha(path) for path in files}}


def freeze(raw, peak_root, breakout_root, out):
    out.mkdir(parents=True, exist_ok=False)
    base = load_prior(peak_root)
    override = json.loads((breakout_root / 'frozen_breakout_policy.json').read_text(encoding='utf-8'))
    if base['history_sha256'] != peak.history_digest(raw):
        raise ValueError('The original training sample changed')
    folds, whole = early_replay(raw, base, override)
    results, prior_ranked = [], []
    rules = [(LOCKED, 'off', 0.), *product(RULE_SIGNALS, ('shallow_first', 'breakout_first'), MARGINS),
             *product(RULE_SIGNALS, ('fixed_rank',), LOW_RANKS)]
    for fold in folds[1:]:
        scores = to_ranks(whole[whole.fold.eq(fold)], whole[whole.future_date.lt(fold)])
        known = pd.concat(prior_ranked) if prior_ranked else scores.iloc[:0]
        known = known[known.future_date.lt(fold)]
        control = protected_firsts(scores)
        first_hits = peak.first_hit_rows(scores)
        real_breakouts = first_hits[first_hits.breakout.eq(True)]
        for name, calibration, value in rules:
            limit = None if name == LOCKED else cutoff(known, name, calibration, value)
            issued = issue(scores, name, limit)
            # Also audit veto levels on comparable first hits, even when the old filter would retain them.
            comparable_at_risk = int(control['rank_' + name].lt(limit).sum()) if limit is not None else 0
            breakout_at_risk = int(real_breakouts['rank_' + name].lt(limit).sum()) if limit is not None else 0
            results.append(dict(signal=name, calibration=calibration, parameter=value, fold=fold, cutoff=limit,
                                proxy_first_count=len(control), proxy_below_cutoff=comparable_at_risk,
                                breakout_first_count=len(real_breakouts), breakout_below_cutoff=breakout_at_risk,
                                **peak.metrics(scores, issued)))
        prior_ranked.append(scores)
    detail = pd.DataFrame(results)
    count_fields = ['n', 'runs', 'detected', 'lost', 'first_lost', 'fp', 'tp', 'proxy_first_count', 'proxy_below_cutoff',
                    'breakout_first_count', 'breakout_below_cutoff']
    summary = detail.groupby(['signal', 'calibration', 'parameter'], as_index=False)[count_fields].sum()
    baseline = summary[summary.signal.eq(LOCKED)].iloc[0]
    if (baseline.fp, baseline.detected, baseline.first_lost) != (43, 16, 0):
        raise ValueError('The historical cabbage override differs from its locked results')
    known = pd.concat(prior_ranked)
    qualified = summary[summary.lost.eq(0) & summary.first_lost.eq(0) & summary.tp.eq(baseline.tp)
                        & summary.proxy_below_cutoff.eq(0) & summary.fp.lt(baseline.fp)]
    if qualified.empty:
        winner = baseline
        limit = None
    else:
        winner = qualified.sort_values(['breakout_below_cutoff', 'fp', 'signal', 'calibration', 'parameter']).iloc[0]
        limit = cutoff(known, winner.signal, winner.calibration, winner.parameter)
    config = dict(signal=winner.signal, calibration=winner.calibration, parameter=float(winner.parameter),
                  cutoff=limit, candidate_count=len(rules) - 1,
                  qualified_count=len(qualified), historical=winner.to_dict(), historical_baseline=baseline.to_dict(),
                  historic_proxy_first_count=len(protected_firsts(known)),
                  strategy='Use earlier quarters only. Keep all previously issued true alerts and the comparable first hits '
                  'for which a 20% increase would reach or exceed the preceding 14-day high. Of rules reducing false alerts, '
                  'favor protection of first alerts before observed new highs, then minimize false alerts. Fall back if none improves.',
                  sources=hashes(raw, peak_root, breakout_root), script_sha256=c.sha(Path(__file__)))
    c.writejson(out / 'frozen_rescue_veto.json', config)
    detail.to_csv(out / 'past_per_fold.csv', index=False)
    summary.to_csv(out / 'past_summary.csv', index=False)
    print(json.dumps(config, ensure_ascii=False, indent=2), flush=True)


def compare_restored(matched, scores, raw, out):
    restored = matched[matched[LOCKED] & ~matched.peak_only]
    if len(restored) != 13 or restored.spike_label.sum() != 10 or not restored.item.eq(CABBAGE).all():
        raise ValueError('The target audit group differs from the previous 10 hits and 3 false alarms')
    fields = ['near_high', *RAW_SCORES, 'rank_forecast_consensus']
    frame = restored.merge(scores[peak.CROP_DATE + fields], on=peak.CROP_DATE, validate='one_to_one')
    prices = breakout.cabbage_prices(raw)
    def realized(date):
        later = prices.loc[date + pd.Timedelta(days=5):date + pd.Timedelta(days=9)]
        return later.max() / prices.at[date] - 1.
    frame['realized_rise5_9'] = frame[DATE].map(realized)
    frame['prev14_high_gap'] = 1 - frame.near_high
    frame['price_return_1'] = np.expm1(frame.ret1)
    frame['price_return_3'] = np.expm1(frame.ret3)
    frame['volume_change'] = np.expm1(frame.volume_abundance)
    frame.to_csv(out / 'restored_cabbage_comparison.csv', index=False)
    columns = ['prev14_high_gap', 'price_return_1', 'price_return_3', 'volume_change', *MODEL_SCORES,
               'point_max', 'point_mean', 'rank_forecast_consensus', 'realized_rise5_9']
    overview = frame.groupby('spike_label')[columns].agg(['median', 'min', 'max'])
    overview.to_csv(out / 'restored_cabbage_comparison_summary.csv')
    print(frame.groupby('spike_label')[columns].median().to_string(), flush=True)


def replay(raw, peak_root, breakout_root, out):
    path = out / 'frozen_rescue_veto.json'
    frozen_hash = c.sha(path)
    policy = json.loads(path.read_text(encoding='utf-8'))
    if policy['sources'] != hashes(raw, peak_root, breakout_root) or policy['script_sha256'] != c.sha(Path(__file__)):
        raise ValueError('The saved rule inputs or script changed')
    source = pd.read_csv(breakout_root / 'test_actions_before_outcomes.csv',
                         usecols=peak.CROP_DATE + ['repeat_alarm', 'peak_only', LOCKED], parse_dates=[DATE])
    base = load_prior(peak_root)
    override = json.loads((breakout_root / 'frozen_breakout_policy.json').read_text(encoding='utf-8'))
    _, historical = early_replay(raw, base, override)
    asof = trade_inputs(raw, historical=False)
    cabbage = source[source.item.eq(CABBAGE)].assign(fold='test')
    scored = to_ranks(align(cabbage, asof, archive_scores('test')), historical[historical.future_date.lt(breakout.TEST_START)])
    chosen = scored[peak.CROP_DATE].assign(extra_veto=issue(scored, policy['signal'], policy['cutoff']))
    actions = source.merge(chosen, on=peak.CROP_DATE, how='left', validate='one_to_one')
    actions[METHOD] = actions[METHOD].where(actions.item.eq(CABBAGE), actions[LOCKED]).astype(bool)
    actions.to_csv(out / 'test_actions_before_outcomes.csv', index=False)
    matched = test_outcomes(actions)
    per_crop = pd.DataFrame([dict(item=item, method=method, **peak.metrics(part, part[method].to_numpy(dtype=bool)))
                            for item, part in matched.groupby('item') for method in (LOCKED, METHOD)])
    totals = per_crop.groupby('method').sum(numeric_only=True)
    if totals.loc[LOCKED, ['n', 'detected', 'fp']].tolist() != [476, 36, 73] or c.sha(path) != frozen_hash:
        raise ValueError('The fixed comparison or policy changed')
    if (matched[METHOD] & ~matched[LOCKED]).any():
        raise ValueError('The extra filter added an alert')
    totals.to_csv(out / 'test_summary.csv')
    per_crop.to_csv(out / 'test_per_crop.csv', index=False)
    matched[matched[LOCKED] & ~matched[METHOD]].to_csv(out / 'test_removed_alerts.csv', index=False)
    compare_restored(matched, scored, raw, out)
    print(totals.to_string(), flush=True)


@threadpool_limits.wrap(limits=2)
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('freeze', 'replay'))
    parser.add_argument('raw', type=Path)
    parser.add_argument('peak_root', type=Path)
    parser.add_argument('breakout_root', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    (freeze if args.stage == 'freeze' else replay)(args.raw, args.peak_root, args.breakout_root, args.out)


if __name__ == '__main__':
    main()
