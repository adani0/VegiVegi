"""Replay TabPFN with the extra input only when a new high is required."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import core as c
import window_episode_alerts as window
import window_required_rise_ablation as ablation


DATE = ablation.DATE
BASE, PLUS = ablation.MODELS['tabpfn']
BREAKOUT = ablation.REGIMES[1]
METHODS = ('direct_route', 'history_protected_route')


def pause_flags(rows, eligible):
    flags = np.atleast_2d(eligible).copy()
    position = rows.observation_index.to_numpy()
    folds = rows.fold.to_numpy()
    previous = np.full(len(flags), -10000)
    for index, obs in enumerate(position):
        if index == 0 or folds[index] != folds[index - 1]:
            previous.fill(-10000)
        flags[:, index] &= obs - previous > 1
        previous[flags[:, index]] = obs
    return flags


def routed_flags(rows, base_cutoff, breakout_cutoffs):
    use_plus = rows.origin_regime.eq(BREAKOUT).to_numpy()
    after_base_cutoff = rows[BASE].ge(base_cutoff).to_numpy()
    after_plus_cutoff = rows[PLUS].to_numpy()[None, :] >= np.atleast_1d(breakout_cutoffs)[:, None]
    return pause_flags(rows, np.where(use_plus[None, :], after_plus_cutoff, after_base_cutoff[None, :]))


def protected_threshold(history, base_cutoff, direct_cutoff):
    cutoff_values = np.unique(np.r_[history.loc[history.origin_regime.eq(BREAKOUT), PLUS], direct_cutoff, np.inf])
    candidates = routed_flags(history, base_cutoff, cutoff_values)
    reference = window.notifications(history, BASE, base_cutoff, 1)[0]
    groups = window.episodes(history)
    false_alerts = candidates[:, groups < 0].sum(axis=1)
    counts = {label: np.zeros(len(candidates), dtype=int) for label in ('lost', 'later', 'earlier', 'new')}
    for run in sorted(set(groups) - {-1}):
        indices = np.flatnonzero(groups == run)
        sub = candidates[:, indices]
        first = np.where(sub.any(axis=1), indices[sub.argmax(axis=1)], len(history))
        original = indices[reference[indices]]
        if original.size:
            kept = first < len(history)
            counts['lost'] += ~kept
            counts['later'] += kept & (first > original[0])
            counts['earlier'] += first < original[0]
        else:
            counts['new'] += first < len(history)
    rank = np.lexsort((-cutoff_values, -counts['new'], -counts['earlier'], false_alerts, counts['later'], counts['lost']))
    pick = rank[0]
    diagnostic = {key: int(value[pick]) for key, value in counts.items()}
    diagnostic.update(calibration_fp=int(false_alerts[pick]), calibration_candidates=len(cutoff_values),
                      calibration_preserve_all=int(((counts['lost'] == 0) & (counts['later'] == 0)).sum()))
    return float(cutoff_values[pick]), diagnostic


def cutoff_from_past(history):
    _, limits, count = ablation.alerts(history, history, (BASE, PLUS))
    protected, diagnostic = protected_threshold(history, limits[BASE], limits[PLUS])
    return dict(rebound_cutoff=float(limits[BASE]), direct_breakout_cutoff=float(limits[PLUS]),
                protected_breakout_cutoff=protected, historical_reference_episodes=count, **diagnostic)


def compare(rows, limits):
    reference = window.notifications(rows, BASE, limits['rebound_cutoff'], 1)[0]
    current = rows.assign(alert_base=reference)
    for method, cutoff in zip(METHODS, (limits['direct_breakout_cutoff'], limits['protected_breakout_cutoff']), strict=True):
        current[method] = routed_flags(rows, limits['rebound_cutoff'], cutoff)[0]
    groups = window.episodes(current)
    pairs = [dict(entry, method=method) for method in METHODS
             for entry in ablation.leading_rows(current.assign(alert_required=current[method]), groups)]
    return current.assign(run_id=groups), pairs


def summary(rows, pairs):
    result = []
    for phase, dates in [('past_forward', rows[rows.fold.ne('test')]), ('test', rows[rows.fold.eq('test')])]:
        episodes = pairs[pairs.fold.eq('test') == (phase == 'test')]
        for method in METHODS:
            relevant = episodes[episodes.method.eq(method)]
            for regime in ('all', *ablation.REGIMES):
                origins = dates if regime == 'all' else dates[dates.origin_regime.eq(regime)]
                runs = relevant if regime == 'all' else relevant[relevant.start_regime.eq(regime)]
                changes = runs.change.value_counts()
                common = int(changes.reindex(['same', 'earlier', 'later'], fill_value=0).sum())
                false = origins.spike_label.eq(0)
                result.append(dict(phase=phase, method=method, regime=regime, n=len(origins), episodes=len(runs),
                                   detected_base=common + changes.get('lost', 0), detected_route=common + changes.get('newly_detected', 0),
                                   earlier=changes.get('earlier', 0), same=changes.get('same', 0), later=changes.get('later', 0),
                                   lost=changes.get('lost', 0), new=changes.get('newly_detected', 0),
                                   fp_base=int((false & origins.alert_base).sum()), fp_route=int((false & origins[method]).sum()),
                                   tp_base=int((~false & origins.alert_base).sum()), tp_route=int((~false & origins[method]).sum())))
    return pd.DataFrame(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    source = [args.input / 'tabpfn_scores.csv', args.input / 'protocol.json']
    proven = json.loads(source[1].read_text(encoding='utf-8'))
    if (proven['horizon_days'], proven['increase'], proven['model_primary']) != ([5, 9], .20, 'TabPFN'):
        raise ValueError('The experiment no longer uses the locked event or model')
    data = pd.read_csv(source[0], parse_dates=[DATE, 'future_date', 'max_resolved_training_date'], float_precision='round_trip')
    is_breakout = data[ablation.REQUIRED].gt(0)
    if not is_breakout.eq(data.origin_regime.eq(BREAKOUT)).all() or not data.max_resolved_training_date.lt(data[DATE]).all():
        raise ValueError('A model score crosses its issue date or a routing state differs')
    past = data[data.fold.ne('test')]
    if not past.future_date.lt(ablation.START).all():
        raise ValueError('Past outcomes cross the test boundary')
    args.out.mkdir(parents=True, exist_ok=False)
    chosen, decisions, pairs, calibration = {}, [], [], []
    for item, item_past in past.groupby('item'):
        history = item_past.sort_values(DATE)
        for fold in sorted(history.fold.unique())[1:]:
            earlier = history[history.future_date.lt(fold)]
            point = cutoff_from_past(earlier)
            observed, episodes = compare(history[history.fold.eq(fold)], point)
            decisions.append(observed)
            pairs.extend(episodes)
            calibration.append(dict(item=item, fold=fold, **point))
        chosen[item] = cutoff_from_past(history)
    data_hashes = {str(path): c.sha(path) for path in source}
    c.writejson(args.out / 'frozen_routing.json', dict(horizon_days=[5, 9], increase=.20, crop_cutoffs=chosen,
        routing='Use unmodified score and its unmodified cutoff only when a rebound to the recent high is sufficient. '
                'Apply the extra-input score otherwise. A one-observation pause is shared across both regimes.',
        direct='Apply the corresponding earlier-only thresholds from the previous input ablation.',
        history_protected='Choose the breakout cutoff from previously resolved OOF scores. Prefer fewer lost original episodes, '
                          'then fewer delayed first alerts, then fewer false alerts, then more earlier and new detections.',
        sources=data_hashes, code=c.sha(Path(__file__))))
    config_digest = c.sha(args.out / 'frozen_routing.json')
    future_rows = data[data.fold.eq('test')].sort_values(['item', DATE])
    for item, item_future in future_rows.groupby('item'):
        observed, episodes = compare(item_future, chosen[item])
        decisions.append(observed)
        pairs.extend(episodes)
    date_rows, episode_rows = pd.concat(decisions, ignore_index=True), pd.DataFrame(pairs)
    original = pd.read_csv(args.input / 'tabpfn_alerts.csv', usecols=['item', DATE, 'fold', 'alert_base'], parse_dates=[DATE])
    aligned = date_rows.merge(original, on=['item', DATE, 'fold'], suffixes=('_rerun', '_original'), validate='one_to_one')
    if len(aligned) != len(date_rows) or not aligned.alert_base_rerun.eq(aligned.alert_base_original).all():
        raise ValueError('The archived TabPFN base alerts did not reproduce')
    if config_digest != c.sha(args.out / 'frozen_routing.json') or data_hashes != {str(path): c.sha(path) for path in source}:
        raise ValueError('Frozen inputs changed during evaluation')
    result = summary(date_rows, episode_rows)
    test = result[result.phase.eq('test') & result.regime.eq('all')]
    if not test[['n', 'episodes', 'detected_base', 'fp_base']].eq([476, 40, 36, 92]).all().all():
        raise ValueError('The comparison test sample changed')
    date_rows.to_csv(args.out / 'alerts_by_origin.csv', index=False)
    episode_rows.to_csv(args.out / 'first_alerts_by_episode.csv', index=False)
    pd.DataFrame(calibration).to_csv(args.out / 'past_thresholds.csv', index=False)
    result.to_csv(args.out / 'summary.csv', index=False)
    print(result.to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
