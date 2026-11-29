"""Keep flat-price cabbage alerts; validate suppression only after a rapid rise."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import core as c
import window_cabbage_joint_veto as joint
import window_cabbage_rescue_veto as previous
import window_peak_frozen as peak
from window_peak_crop_gate import CABBAGE, test_outcomes


DATE = peak.DATE
START = peak.TEST_START
LOCKED = joint.LOCKED
METHOD = 'overheat_guard'
LAGS = ('ret1', 'ret3', 'ret5')
QUANTILES = (.65, .80, .90)
RULES = [('off', 'ret3', 0.), *product(('price_only', 'joint_confirmation'), LAGS, QUANTILES)]


def hashes(raw, peak_root, breakout_root, joint_root):
    path = joint_root / 'frozen_joint_policy.json'
    modules = (Path(joint.__file__), Path(previous.__file__))
    return {**previous.hashes(raw, peak_root, breakout_root), **{str(p): c.sha(p) for p in (path, *modules)}}


def limit_for(asof, split, rule):
    if rule[0] == 'off':
        return None
    past = asof.loc[(asof.index < pd.Timestamp(split)) & asof.near_high.ge(1. / peak.TARGET) & asof.ret3.gt(0), rule[1]]
    past = past[past.gt(0)]
    return float(past.quantile(rule[2])) if len(past) >= 12 else None


def suppression(part, rule, cutoff, legacy):
    if cutoff is None:
        return np.zeros(len(part), dtype=bool)
    near = joint.in_scope(part, 'near_recent_high')
    hot = near & part.ret3.gt(0).to_numpy() & part[rule[1]].ge(cutoff).to_numpy()
    if rule[0] == 'joint_confirmation':
        model, scope, _, _ = legacy['rule']
        hot &= joint.in_scope(part, scope) & part['rank_' + model].lt(legacy['cutoff']).to_numpy()
    return hot


def issue(part, rule, cutoff, legacy):
    hot = suppression(part, rule, cutoff, legacy)
    veto = hot & ~part.peak_only.to_numpy(dtype=bool)
    if (veto & part.ret3.le(0).to_numpy()).any():
        raise ValueError('An alert with flat or falling prices was marked for suppression')
    return part[LOCKED].to_numpy(dtype=bool) & ~veto


def old_joint_policy(joint_root):
    legacy = json.loads((joint_root / 'frozen_joint_policy.json').read_text(encoding='utf-8'))
    if legacy['rule'][2] != 'fixed_rank' or legacy['cutoff'] is None:
        raise ValueError('The archived joint veto is expected to have a fixed percentile cutoff')
    return legacy


def freeze(raw, peak_root, breakout_root, joint_root, out):
    out.mkdir(parents=True, exist_ok=False)
    legacy = old_joint_policy(joint_root)
    folds, blocks, _ = joint.historical_frames(raw, peak_root, breakout_root)
    asof = joint.features_asof(raw, historical=True)
    metrics = []
    for index, (fold, block) in enumerate(zip(folds[1:], blocks[1:], strict=True), start=1):
        before = pd.concat(blocks[:index])
        now = joint.rank_scores(block, before[before.future_date.lt(fold)])
        now = now.merge(asof[['ret5']].reset_index(), on=DATE, validate='one_to_one')
        first = peak.first_hit_rows(now)
        breakout_first = first[first.breakout.eq(True)]
        for rule_id, rule in enumerate(RULES):
            cutoff = limit_for(asof, fold, rule)
            sent = issue(now, rule, cutoff, legacy)
            first_hot = suppression(breakout_first, rule, cutoff, legacy)
            metrics.append(dict(rule=rule_id, fold=fold, cutoff=cutoff, historical_breakout_firsts_hot=int(first_hot.sum()),
                                **peak.metrics(now, sent)))
    detail = pd.DataFrame(metrics)
    totals = detail.drop(columns=['fold', 'cutoff']).groupby('rule', as_index=False).sum()
    baseline = totals.iloc[0]
    if baseline[['detected', 'fp', 'tp']].tolist() != [16, 43, 27]:
        raise ValueError('The historical cabbage alert baseline changed')
    feasible = totals[totals.lost.eq(0) & totals.first_lost.eq(0) & totals.tp.eq(baseline.tp) & totals.fp.lt(baseline.fp)]
    chosen = feasible.sort_values(['historical_breakout_firsts_hot', 'fp', 'rule']).iloc[0] if not feasible.empty else baseline
    rule_id = int(chosen.rule)
    rule = RULES[rule_id]
    config = dict(rule=rule, rule_id=rule_id, cutoff=limit_for(asof, START, rule), candidates=len(RULES) - 1,
                  feasible=len(feasible), historical=chosen.to_dict(), historical_reference=baseline.to_dict(),
                  selection='Keep all historical episodes, their first alerts and all true alerts. '
                            'Among candidates saving false alerts, minimize overlap with true breakout first hits, then false alerts.',
                  guard='For all techniques only restored cabbage alerts near the prior high with positive 3-observation return '
                        'can be suppressed. A high short-term return is defined from earlier prices only.',
                  inputs=hashes(raw, peak_root, breakout_root, joint_root), script_sha256=c.sha(Path(__file__)))
    c.writejson(out / 'frozen_overheat_policy.json', config)
    choices = pd.DataFrame(RULES, columns=['method', 'return_feature', 'quantile'])
    pd.concat([totals, choices], axis=1).to_csv(out / 'past_summary.csv', index=False)
    detail.to_csv(out / 'past_per_fold.csv', index=False)
    print(json.dumps(config, ensure_ascii=False, indent=2), flush=True)


def replay(raw, peak_root, breakout_root, joint_root, out):
    path = out / 'frozen_overheat_policy.json'
    digest = c.sha(path)
    config = json.loads(path.read_text(encoding='utf-8'))
    if config['inputs'] != hashes(raw, peak_root, breakout_root, joint_root) or config['script_sha256'] != c.sha(Path(__file__)):
        raise ValueError('Frozen data or rule code changed')
    legacy = old_joint_policy(joint_root)
    _, blocks, panel = joint.historical_frames(raw, peak_root, breakout_root)
    source = pd.read_csv(breakout_root / 'test_actions_before_outcomes.csv', parse_dates=[DATE],
                         usecols=peak.CROP_DATE + ['repeat_alarm', 'peak_only', LOCKED])
    cabbage = source[source.item.eq(CABBAGE)]
    dates = pd.DatetimeIndex(cabbage[DATE], name=DATE)
    signals = joint.model_scores(panel, dates, joint.features_asof(raw, historical=False), START)
    earlier = pd.concat(blocks)
    scores = joint.rank_scores(cabbage.merge(signals.reset_index(), on=DATE, validate='one_to_one'),
                               earlier[earlier.future_date.lt(START)])
    result = scores[peak.CROP_DATE].assign(overheat_guard=issue(scores, config['rule'], config['cutoff'], legacy))
    actions = source.merge(result, on=peak.CROP_DATE, validate='one_to_one', how='left')
    actions[METHOD] = actions[METHOD].where(actions.item.eq(CABBAGE), actions[LOCKED]).astype(bool)
    actions.to_csv(out / 'test_actions_before_outcomes.csv', index=False)

    measured = test_outcomes(actions)
    detail = pd.DataFrame([dict(item=item, method=method, **peak.metrics(part, part[method].to_numpy(dtype=bool)))
                           for item, part in measured.groupby('item') for method in (LOCKED, METHOD)])
    test = detail.groupby('method').sum(numeric_only=True)
    if test.loc[LOCKED, ['n', 'detected', 'fp']].tolist() != [476, 36, 73] or c.sha(path) != digest:
        raise ValueError('The frozen specification or locked benchmark changed')
    if (measured[METHOD] & ~measured[LOCKED]).any():
        raise ValueError('The new filter added an alert')
    test.to_csv(out / 'test_summary.csv')
    detail.to_csv(out / 'test_per_crop.csv', index=False)
    restored = measured[measured[LOCKED] & ~measured.peak_only].merge(
        scores[peak.CROP_DATE + ['near_high', *LAGS, 'rank_neighbors40']], on=peak.CROP_DATE, validate='one_to_one')
    for feature in LAGS:
        restored[feature + '_pct'] = 100 * np.expm1(restored[feature])
    restored.to_csv(out / 'restored_cabbage_alerts.csv', index=False)
    restored[~restored[METHOD]].to_csv(out / 'test_removed_alerts.csv', index=False)
    focus = restored[restored.spike_label.eq(0) | restored[DATE].eq('2026-11-05')]
    print(focus[[DATE, 'spike_label', 'ret1_pct', 'ret3_pct', 'ret5_pct', METHOD]].to_string(index=False), flush=True)
    print(test.to_string(), flush=True)


@threadpool_limits.wrap(limits=2)
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('freeze', 'replay'))
    parser.add_argument('raw', type=Path)
    parser.add_argument('peak_root', type=Path)
    parser.add_argument('breakout_root', type=Path)
    parser.add_argument('joint_root', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    (freeze if args.stage == 'freeze' else replay)(args.raw, args.peak_root, args.breakout_root, args.joint_root, args.out)


if __name__ == '__main__':
    main()
