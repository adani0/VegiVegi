"""Compare breakout alarms with a separate cooldown and preserved original alarms."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import core as c
import window_episode_alerts as window
import window_required_rise_ablation as ablation
from window_required_rise_routing import BASE, BREAKOUT, DATE, PLUS, pause_flags


METHODS = ('separate_fixed', 'separate_calibrated', 'original_plus_breakout')


def candidates(rows, base, cutoffs, additive):
    breakout = rows.origin_regime.eq(BREAKOUT).to_numpy()
    qualifies = rows[PLUS].to_numpy()[None, :] >= np.atleast_1d(cutoffs)[:, None]
    eligible = qualifies & breakout[None, :]
    if additive:
        extra = pause_flags(rows, eligible & ~base[None, :])
        return base[None, :] | extra
    kept_base = base & ~breakout
    return kept_base[None, :] | pause_flags(rows, eligible)


def counts_for_cutoffs(rows, flags, reference):
    group = window.episodes(rows)
    counts = {key: np.zeros(len(flags), dtype=int) for key in ('lost', 'later', 'earlier', 'new')}
    for episode in np.unique(group[group >= 0]):
        positions = np.flatnonzero(group == episode)
        proposed = flags[:, positions]
        start = np.where(proposed.any(axis=1), positions[proposed.argmax(axis=1)], len(rows))
        original = positions[reference[positions]]
        if original.size == 0:
            counts['new'] += start < len(rows)
        else:
            kept = start < len(rows)
            counts['lost'] += ~kept
            counts['later'] += kept & (start > original[0])
            counts['earlier'] += start < original[0]
    counts['fp'] = flags[:, group < 0].sum(axis=1)
    return counts


def choose(history, base_cut, fixed_cut, additive):
    reference = window.notifications(history, BASE, base_cut, 1)[0]
    values = np.unique(np.r_[history.loc[history.origin_regime.eq(BREAKOUT), PLUS], fixed_cut, np.inf])
    counts = counts_for_cutoffs(history, candidates(history, reference, values, additive), reference)
    if additive and not counts['earlier'].any():
        index = len(values) - 1
    else:
        eligible = np.flatnonzero(counts['earlier'] > 0) if additive else np.arange(len(values))
        keys = (-values, -counts['new'], -counts['earlier'], counts['fp'], counts['later'], counts['lost'])
        index = eligible[np.lexsort(tuple(key[eligible] for key in keys))[0]]
    chosen = float(values[index])
    return (chosen if np.isfinite(chosen) else None), {
        **{key: int(value[index]) for key, value in counts.items()},
        'preserves_original_firsts': int(((counts['lost'] == 0) & (counts['later'] == 0)).sum()),
        'compared_cutoffs': len(values),
    }


def calibrate(history, locked):
    base = float(locked['rebound_cutoff'])
    fixed = float(locked['protected_breakout_cutoff'])
    separate, replace_diagnostics = choose(history, base, fixed, additive=False)
    overlay, overlay_diagnostics = choose(history, base, fixed, additive=True)
    return dict(base=base, separate_fixed=fixed, separate_calibrated=separate, original_plus_breakout=overlay,
                replacement_past_calibration=replace_diagnostics, addition_past_calibration=overlay_diagnostics)


def evaluate(rows, cutoffs):
    baseline = window.notifications(rows, BASE, cutoffs['base'], 1)[0]
    current = rows.assign(alert_base=baseline)
    breakout = rows.origin_regime.eq(BREAKOUT).to_numpy()
    for method in METHODS:
        cutoff = cutoffs[method]
        additive = method == 'original_plus_breakout'
        current[method] = candidates(rows, baseline, np.inf if cutoff is None else cutoff, additive)[0]
        chosen = current[method].to_numpy()
        if additive:
            if (baseline & ~chosen).any() or (chosen & ~baseline & ~breakout).any():
                raise ValueError('An additive alert interfered with the original stream or escaped the breakout state')
        elif not np.array_equal(chosen[~breakout], baseline[~breakout]):
            raise ValueError('A replacement alert changed an original rebound alert')
    group = window.episodes(rows)
    paired = [dict(row, method=method) for method in METHODS
              for row in ablation.leading_rows(current.assign(alert_required=current[method]), group)]
    return current.assign(run_id=group), paired


def summarize(dates, pairs):
    result = []
    for phase in ('past_forward', 'test'):
        origins = dates[dates.fold.eq('test') == (phase == 'test')]
        groups = pairs[pairs.fold.eq('test') == (phase == 'test')]
        for method in METHODS:
            for regime in ('all', *ablation.REGIMES):
                x = origins if regime == 'all' else origins[origins.origin_regime.eq(regime)]
                g = groups if regime == 'all' else groups[groups.start_regime.eq(regime)]
                change = g[g.method.eq(method)].change.value_counts()
                common = int(change.reindex(['earlier', 'same', 'later'], fill_value=0).sum())
                negative = x.spike_label.eq(0)
                result.append(dict(phase=phase, method=method, regime=regime, n=len(x),
                    episodes=int(g.method.eq(method).sum()), detected_base=common + change.get('lost', 0),
                    detected_method=common + change.get('newly_detected', 0), earlier=change.get('earlier', 0),
                    same=change.get('same', 0), later=change.get('later', 0), lost=change.get('lost', 0),
                    new=change.get('newly_detected', 0), fp_base=int((negative & x.alert_base).sum()),
                    fp_method=int((negative & x[method]).sum()),
                    tp_base=int((~negative & x.alert_base).sum()), tp_method=int((~negative & x[method]).sum())))
    return pd.DataFrame(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('ablation', type=Path)
    parser.add_argument('routing', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    inputs = [args.ablation / 'tabpfn_scores.csv', args.routing / 'frozen_routing.json', args.routing / 'past_thresholds.csv']
    original_config = json.loads(inputs[1].read_text(encoding='utf-8'))
    if (original_config['horizon_days'], original_config['increase']) != ([5, 9], .20):
        raise ValueError('The preceding policy has a different event definition')
    dates = pd.read_csv(inputs[0], parse_dates=[DATE, 'future_date', 'max_resolved_training_date'], float_precision='round_trip')
    if not dates.max_resolved_training_date.lt(dates[DATE]).all() or \
            not dates[ablation.REQUIRED].gt(0).eq(dates.origin_regime.eq(BREAKOUT)).all():
        raise ValueError('An archived score or regime could not be verified as of issuance')
    earlier = dates[dates.fold.ne('test')].sort_values(['item', DATE])
    if not earlier.future_date.lt(ablation.START).all():
        raise ValueError('Past outcomes cross the test cutoff')
    historic_thresholds = pd.read_csv(inputs[2], float_precision='round_trip').set_index(['item', 'fold'])
    chosen, traces, alert_rows, episode_rows = {}, [], [], []
    for item, history in earlier.groupby('item'):
        for fold in sorted(history.fold.unique())[1:]:
            known = history[history.future_date.lt(fold)]
            cutoff = calibrate(known, historic_thresholds.loc[(item, fold)])
            traces.append(dict(item=item, fold=fold, **cutoff))
            alert, firsts = evaluate(history[history.fold.eq(fold)], cutoff)
            alert_rows.append(alert)
            episode_rows.extend(firsts)
        chosen[item] = calibrate(history, original_config['crop_cutoffs'][item])
    hashes = {str(path): c.sha(path) for path in inputs}
    frozen = args.out / 'frozen_separate_pause.json'
    c.writejson(frozen, dict(horizon_days=[5, 9], increase=.20, crop_cutoffs=chosen, inputs=hashes,
        separation='Compute the original alarms independently, with the original one-observation pause. '
                   'The breakout stream has its own pause and cannot block a previously issued original alarm.',
        replacement='Keep every original alarm on rebound dates, and replace the alerts on breakout dates. '
                    'The fixed rule keeps previous cutoffs. The calibrated rule ranks losses of original episodes, '
                    'then delayed first hits, then false alerts, then earlier and additional episodes.',
        addition='Keep all original alarms. Calibrate extra alerts from the prior periods to minimize false alarms '
                 'among cutoffs that advanced a first hit. Send no extra alerts if none advanced a first hit. '
                 'A null cutoff disables a breakout stream.', code=c.sha(Path(__file__))))
    digest = c.sha(frozen)
    for item, group in dates[dates.fold.eq('test')].sort_values(['item', DATE]).groupby('item'):
        alert, firsts = evaluate(group, chosen[item])
        alert_rows.append(alert)
        episode_rows.extend(firsts)
    by_origin, by_episode = pd.concat(alert_rows, ignore_index=True), pd.DataFrame(episode_rows)
    archived = pd.read_csv(args.routing / 'alerts_by_origin.csv', usecols=['item', DATE, 'fold', 'alert_base'], parse_dates=[DATE])
    audit = by_origin.merge(archived, on=['item', DATE, 'fold'], suffixes=('_current', '_archived'), validate='one_to_one')
    if len(audit) != len(by_origin) or not audit.alert_base_current.eq(audit.alert_base_archived).all():
        raise ValueError('The original alarm stream failed to reproduce on the same dates')
    if c.sha(frozen) != digest or hashes != {str(path): c.sha(path) for path in inputs}:
        raise ValueError('The policy or input changed during evaluation')
    result = summarize(by_origin, by_episode)
    checked = result[result.phase.eq('test') & result.regime.eq('all')]
    if not checked[['n', 'episodes', 'detected_base', 'fp_base']].eq([476, 40, 36, 92]).all().all():
        raise ValueError('The original comparison sample changed')
    by_origin.to_csv(args.out / 'alerts_by_origin.csv', index=False)
    by_episode.to_csv(args.out / 'first_alerts_by_episode.csv', index=False)
    pd.DataFrame(traces).to_csv(args.out / 'past_thresholds.csv', index=False)
    result.to_csv(args.out / 'summary.csv', index=False)
    print(result.to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
