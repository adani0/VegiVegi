"""Add independent high-breakout alerts to the frozen low-false-alarm policy."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import core as c
import window_cabbage_breakout as breakout
from window_breakout_independent_pause import candidates, counts_for_cutoffs
import window_cabbage_overheat_veto as overheat
import window_episode_alerts as window
import window_peak_frozen as peak
import window_required_rise_ablation as ablation


DATE = ablation.DATE
PLUS = ablation.MODELS['tabpfn'][1]
BASE = 'filtered_base'
ORIGINAL = 'original_tabpfn'
BREAKOUT = ablation.REGIMES[1]
METHODS = (BASE, 'transferred_overlay', 'budgeted_overlay')
RESULTS = c.ROOT / 'model_results'
PEAK = RESULTS / 'window_peak_frozen_v01/frozen_policy.json'
RESCUE = RESULTS / 'window_cabbage_breakout_v01/frozen_breakout_policy.json'
OVERHEAT = RESULTS / 'window_cabbage_overheat_veto_v01/frozen_overheat_policy.json'


@dataclass(frozen=True)
class Option:
    cutoff: float
    extra_fp: int
    lost: int
    later: int
    earlier: int
    new: int


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def historical_base(raw):
    filters, rescue, hot = (read_json(path) for path in (PEAK, RESCUE, OVERHEAT))
    if filters['history_sha256'] != peak.history_digest(raw) or hot['rule'][0] != 'price_only':
        raise ValueError('The source data or original price-based rule changed')
    prices = breakout.cabbage_prices(raw, historical=True)
    panel = breakout.training_panel(prices)
    asof = breakout.signals_asof(prices)
    folds, blocks = breakout.history_frames(raw, filters, panel)
    decisions = []
    for index, (fold, data) in enumerate(zip(folds, blocks, strict=True)):
        cabbage = data[data.item.eq(breakout.CABBAGE)].copy()
        before = pd.concat(blocks[:index]) if index else data.iloc[:0]
        known = before[before.item.eq(breakout.CABBAGE) & before.resolved_date.lt(fold)]
        first = peak.first_hit_rows(known)
        cutoff = breakout.rescuer_threshold(first[first.breakout.eq(True)], rescue['signal'], rescue['margin'])
        cabbage['breakout_override'] = breakout.evaluate_qualification(cabbage, rescue['signal'], cutoff)
        cabbage = cabbage.merge(asof[['ret1', 'ret3', 'ret5']].reset_index(), on=DATE, validate='one_to_one')
        cutoff = overheat.limit_for(asof, fold, hot['rule'])
        cabbage[BASE] = overheat.issue(cabbage, hot['rule'], cutoff, {})
        others = data[data.item.ne(breakout.CABBAGE)].assign(breakout_override=lambda x: x.peak_only,
                                                           filtered_base=lambda x: x.peak_only)
        decisions.append(pd.concat([cabbage, others], ignore_index=True))
    warm = pd.concat(decisions[1:], ignore_index=True)
    false = warm.spike_label.eq(0)
    benchmark = [int((false & warm[name]).sum()) for name in ('tab_alarm', 'peak_only', 'breakout_override', BASE)]
    if benchmark != [240, 187, 200, 199]:
        raise ValueError(f'The filtered policy did not reproduce in the four preceding replay folds: {benchmark}')
    columns = window.KEY + ['fold', 'tab_alarm', BASE]
    return folds, pd.concat(decisions, ignore_index=True)[columns].rename(columns={'tab_alarm': ORIGINAL})


def add_alerts(rows, cutoff):
    original = rows[BASE].to_numpy(dtype=bool)
    return candidates(rows, original, np.inf if cutoff is None else cutoff, additive=True)[0]


def per_crop_options(rows, limit):
    cutoffs = np.unique(np.r_[rows.loc[rows.origin_regime.eq(BREAKOUT), PLUS], np.inf])
    unaltered = rows[BASE].to_numpy(dtype=bool)
    original = rows[ORIGINAL].to_numpy(dtype=bool)
    added = candidates(rows, unaltered, cutoffs, additive=True)
    scores = counts_for_cutoffs(rows, added, original)
    base_fp = int((unaltered & rows.spike_label.eq(0).to_numpy()).sum())
    options = {}
    for i, cutoff in enumerate(cutoffs):
        cost = int(scores['fp'][i]) - base_fp
        if cost < 0:
            raise ValueError('An addition reduced the base false alarms')
        if cost > limit:
            continue
        option = Option(float(cutoff), cost, int(scores['lost'][i]), int(scores['later'][i]),
                        int(scores['earlier'][i]), int(scores['new'][i]))
        incumbent = options.get(cost)
        quality = (option.lost, option.later, -option.earlier, -option.new, -option.cutoff)
        if incumbent is None or quality < (incumbent.lost, incumbent.later, -incumbent.earlier, -incumbent.new, -incumbent.cutoff):
            options[cost] = option
    return tuple(options.values())


def objective(plan):
    return (sum(o.lost for o in plan), sum(o.later for o in plan), -sum(o.earlier for o in plan),
            sum(o.extra_fp for o in plan), -sum(o.new for o in plan), tuple(-o.cutoff for o in plan))


def choose_thresholds(history):
    negative = history.spike_label.eq(0)
    old_fp, filtered_fp = (int((negative & history[name]).sum()) for name in (ORIGINAL, BASE))
    budget = max(0, old_fp - filtered_fp - 1)
    frontier = {0: ()}
    crops = []
    for item, rows in history.groupby('item'):
        crops.append(item)
        updated = {}
        for option in per_crop_options(rows, budget):
            for cost, plan in frontier.items():
                total = cost + option.extra_fp
                if total > budget:
                    continue
                proposed = (*plan, option)
                if total not in updated or objective(proposed) < objective(updated[total]):
                    updated[total] = proposed
        frontier = updated
    winner = min(frontier.values(), key=objective)
    selections = {item: (option.cutoff if np.isfinite(option.cutoff) else None) for item, option in zip(crops, winner, strict=True)}
    return selections, dict(original_fp=old_fp, filtered_fp=filtered_fp, extra_fp_budget=budget,
                            extra_fp_selected=sum(o.extra_fp for o in winner), old_episodes_lost=sum(o.lost for o in winner),
                            old_firsts_later=sum(o.later for o in winner), old_firsts_earlier=sum(o.earlier for o in winner),
                            newly_detected=sum(o.new for o in winner))


def evaluate(rows, transferred, budgeted):
    result, pairs = [], []
    for item, part in rows.groupby('item'):
        current = part.copy().sort_values(DATE)
        current['transferred_overlay'] = add_alerts(current, transferred[item])
        current['budgeted_overlay'] = add_alerts(current, budgeted[item])
        runs = window.episodes(current)
        for method in METHODS:
            sent = current[method]
            added = sent & ~current[BASE]
            if (current[BASE] & ~sent).any() or (added & ~current.origin_regime.eq(BREAKOUT)).any():
                raise ValueError('The supplement interfered with an existing alert or was issued outside a breakout day')
            paired = ablation.leading_rows(current.assign(alert_base=current[ORIGINAL], alert_required=sent), runs)
            pairs.extend(dict(row, method=method) for row in paired)
        result.append(current.assign(run_id=runs))
    return pd.concat(result, ignore_index=True), pairs


def summarize(origins, pairs):
    records = []
    for phase in ('past_forward', 'test'):
        dates = origins[origins.fold.eq('test') == (phase == 'test')]
        episodes = pairs[pairs.fold.eq('test') == (phase == 'test')]
        for method in METHODS:
            for regime in ('all', *ablation.REGIMES):
                subset = dates if regime == 'all' else dates[dates.origin_regime.eq(regime)]
                groups = episodes[episodes.method.eq(method)]
                if regime != 'all':
                    groups = groups[groups.start_regime.eq(regime)]
                changes = groups.change.value_counts()
                common = int(changes.reindex(['earlier', 'same', 'later'], fill_value=0).sum())
                negative = subset.spike_label.eq(0)
                records.append(dict(phase=phase, method=method, regime=regime, n=len(subset), episodes=len(groups),
                    original_detected=common + changes.get('lost', 0), detected=common + changes.get('newly_detected', 0),
                    earlier=changes.get('earlier', 0), same=changes.get('same', 0), later=changes.get('later', 0),
                    lost=changes.get('lost', 0), new=changes.get('newly_detected', 0),
                    fp_original=int((negative & subset[ORIGINAL]).sum()), fp=int((negative & subset[method]).sum()),
                    tp=int((~negative & subset[method]).sum())))
    return pd.DataFrame(records)


@threadpool_limits.wrap(limits=2)
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('raw', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    score_path = RESULTS / 'window_required_rise_ablation_v01/tabpfn_scores.csv'
    prior_path = RESULTS / 'window_breakout_independent_pause_v01/frozen_separate_pause.json'
    trace_path = prior_path.with_name('past_thresholds.csv')
    inputs = [args.raw, score_path, prior_path, trace_path, PEAK, RESCUE, OVERHEAT]
    expected = {str(path): c.sha(path) for path in inputs}
    scored = pd.read_csv(score_path, parse_dates=[DATE, 'future_date', 'max_resolved_training_date'], float_precision='round_trip')
    if not scored.max_resolved_training_date.lt(scored[DATE]).all() or not scored[ablation.REQUIRED].gt(0).eq(scored.origin_regime.eq(BREAKOUT)).all():
        raise ValueError('A routing state or score is not valid at issuance')
    folds, past = historical_base(args.raw)
    history = scored.merge(past, on=window.KEY + ['fold'], validate='one_to_one').sort_values(['item', DATE])
    if len(history) != len(past) or not history.future_date.lt(ablation.START).all():
        raise ValueError('Historical alerts or outcomes are missing')
    reused = read_json(prior_path)
    if (reused['horizon_days'], reused['increase']) != ([5, 9], .20):
        raise ValueError('The previous overlay uses a different event definition')
    transfer = {item: row['original_plus_breakout'] for item, row in reused['crop_cutoffs'].items()}
    transfer_trace = pd.read_csv(trace_path, float_precision='round_trip')
    traces, alerts, episodes = [], [], []
    for fold in folds[1:]:
        known = history[history.future_date.lt(fold)]
        cutoff, info = choose_thresholds(known)
        prior = transfer_trace[transfer_trace.fold.eq(fold)].set_index('item').original_plus_breakout
        old_cutoff = {item: (float(value) if pd.notna(value) else None) for item, value in prior.items()}
        points, firsts = evaluate(history[history.fold.eq(fold)], old_cutoff, cutoff)
        traces.append(dict(fold=fold, **info, **{f'breakout_cutoff_{item}': value for item, value in cutoff.items()}))
        alerts.append(points)
        episodes.extend(firsts)
    thresholds, allowance = choose_thresholds(history)
    frozen = args.out / 'frozen_filtered_overlay.json'
    c.writejson(frozen, dict(days=[5, 9], increase=.20, preserved_rule='Frozen 72-false-alert policy',
        transferred_cutoffs=transfer, budgeted_cutoffs=thresholds, calibration=allowance,
        design='For every crop, send only additional breakout alerts on dates with no frozen alert. The breakout alerts '
               'have their own one-observation pause. For budgeted cutoffs, use the historical gap in false alerts '
               'between original and filtered policy, less one. Prioritize original episodes, original first-hit delays, '
               'then earlier first hits and low total false alerts. No test outcomes used in cutoffs.',
        input_sha256=expected, script_sha256=c.sha(Path(__file__))))
    config_hash = c.sha(frozen)

    baseline_path = OVERHEAT.with_name('test_actions_before_outcomes.csv')
    preserved = pd.read_csv(baseline_path, usecols=['item', DATE, overheat.METHOD], parse_dates=[DATE]).rename(columns={overheat.METHOD: BASE})
    tab_source = RESULTS / 'window_required_rise_routing_v01/alerts_by_origin.csv'
    tab_alerts = pd.read_csv(tab_source, usecols=['item', DATE, 'fold', 'alert_base'], parse_dates=[DATE])
    tab_alerts = tab_alerts[tab_alerts.fold.eq('test')].rename(columns={'alert_base': ORIGINAL})
    test = scored[scored.fold.eq('test')].merge(preserved, on=['item', DATE], validate='one_to_one')
    test = test.merge(tab_alerts, on=['item', DATE, 'fold'], validate='one_to_one')
    points, firsts = evaluate(test, transfer, thresholds)
    alerts.append(points)
    episodes.extend(firsts)
    by_date, by_episode = pd.concat(alerts, ignore_index=True), pd.DataFrame(episodes)
    summary = summarize(by_date, by_episode)
    check = summary[summary.phase.eq('test') & summary.regime.eq('all') & summary.method.eq(BASE)].iloc[0]
    if check[['n', 'episodes', 'original_detected', 'detected', 'fp_original', 'fp', 'earlier', 'later', 'lost']].tolist() != [476, 40, 36, 36, 92, 72, 0, 0, 0]:
        raise ValueError('The frozen reference results did not reproduce for the same forecast dates')
    if c.sha(frozen) != config_hash or expected != {str(path): c.sha(path) for path in inputs}:
        raise ValueError('The policy or inputs changed during evaluation')
    summary.to_csv(args.out / 'summary.csv', index=False)
    by_date.to_csv(args.out / 'alerts_by_origin.csv', index=False)
    by_episode.to_csv(args.out / 'first_alerts_by_episode.csv', index=False)
    pd.DataFrame(traces).to_csv(args.out / 'past_thresholds.csv', index=False)
    print(json.dumps(allowance, ensure_ascii=False), flush=True)
    print(summary.to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
