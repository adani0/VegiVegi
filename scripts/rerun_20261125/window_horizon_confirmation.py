"""Use already-audited day 5, 7, and 9 scores to confirm a TabPFN window alarm."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import core as c
import window_episode_alerts as window
from window_tabpfn_policy_search import suppress_repeats
from window_selective_warnings import paired_totals, selection


RESULTS = c.ROOT / 'model_results'
HORIZONS = RESULTS / 'weekly_variant_screen_v01'
WINDOW = RESULTS / 'window_episode_alerts_v01'
VOTERS = ('day5', 'day7', 'day9')
RULES = ('horizon_max', 'horizon_mean', 'horizon_median', 'risk_and_horizon')
DATE = window.DATE


def join_for_phase(root, is_test):
    phase = 'test' if is_test else 'oof'
    if is_test:
        origin = pd.read_csv(root / 'test_alerts.csv', parse_dates=[DATE, 'future_date'])
        origin = origin[origin.model.eq('TabPFN')][window.KEY + ['tab_alert']].rename(columns={'tab_alert': 'tab_alarm'}).assign(fold='test')
    else:
        origin = pd.read_csv(root / 'oof_gate_scores.csv', parse_dates=[DATE, 'future_date'])
    raw = pd.read_csv(WINDOW / f'{phase}_scores.csv', parse_dates=[DATE, 'future_date'])
    data = origin.merge(raw[window.KEY + ['fold', 'observation_index', 'base_tabpfn']], on=window.KEY + ['fold'], validate='one_to_one')
    if len(data) != len(origin):
        raise ValueError('Window scores are missing matched origins')
    other = pd.read_csv(HORIZONS / f'horizon_{phase}_predictions.csv', parse_dates=[DATE, 'train_target_max'])
    other = other[other.target.isin(VOTERS)]
    if not other.train_target_max.lt(other[DATE]).all():
        raise ValueError('Point forecasts cross their date boundary')
    evidence = other.pivot(index=['item', DATE, 'fold'], columns='target', values='score').reset_index()
    data = data.merge(evidence, on=['item', DATE, 'fold'], validate='one_to_one')
    if len(data) != len(origin) or data[list(VOTERS)].isna().any().any():
        raise ValueError('Incomplete 5-, 7-, or 9-day corroborating forecasts')
    block = data[list(VOTERS)]
    data['horizon_max'], data['horizon_mean'], data['horizon_median'] = block.max(axis=1), block.mean(axis=1), block.median(axis=1)
    data['risk_and_horizon'] = np.sqrt(data.base_tabpfn * data.horizon_max)
    data['repeat_alarm'] = False
    for _, group in data.groupby(['item', 'fold']):
        part = group.sort_values(DATE)
        data.loc[part.index, 'repeat_alarm'] = suppress_repeats(part, part.tab_alarm.to_numpy(), 2, .75)
    return data


def cutoff(known, method, baseline, keep):
    y = window.episodes(known)
    scores = known[method].to_numpy()
    active = known[baseline].to_numpy(dtype=bool)
    targets = window.covered(known.tab_alarm.to_numpy(), y)
    goal = int(np.ceil(len(targets) * keep))
    if not goal or not active.any():
        return np.inf
    limits = np.unique(scores[active])[::-1]
    candidates = active[None, :] & (scores[None, :] >= limits[:, None])
    count = sum(candidates[:, y == group].any(axis=1) for group in targets)
    passed = np.flatnonzero(count >= goal)
    return float(limits[passed[0]]) if len(passed) else float(limits[-1])


def phase(history, test=None):
    records = []
    for item, frame in history.groupby('item'):
        frame = frame.sort_values(DATE)
        folds = ['test'] if test is not None else sorted(frame.fold.unique())[1:]
        for fold in folds:
            known = frame if test is not None else frame[frame.future_date.lt(fold)]
            valid = (test[test.item.eq(item)] if test is not None else frame[frame.fold.eq(fold)]).sort_values(DATE)
            actual = window.episodes(valid)
            ref = valid.tab_alarm.to_numpy()
            old = window.covered(ref, actual)
            choices = [('TabPFN', 'original', ref), ('previous_repeat', 'fixed', valid.repeat_alarm.to_numpy(dtype=bool))]
            for name in RULES:
                for base in ('tab_alarm', 'repeat_alarm'):
                    for percent in (1., .95):
                        cut = cutoff(known, name, base, percent)
                        alert = valid[base].to_numpy(dtype=bool) & valid[name].ge(cut).to_numpy()
                        choices.append((name, f'{base}_{percent:g}', alert))
            for model, policy, alert in choices:
                found = window.covered(alert, actual)
                records.append(dict(model=model, policy=policy, item=item, fold=fold, n=len(valid), detected=len(found),
                    runs=len(set(actual) - {-1}), lost_tab=len(old - found), tp=int((alert & (actual >= 0)).sum()),
                    fp=int((alert & (actual < 0)).sum())))
    return pd.DataFrame(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    root = parser.parse_args().directory
    c.writejson(root / 'horizon_confirmation_protocol.json', dict(script_sha256=c.sha(Path(__file__)),
        evidence='Frozen calendar-day 5, 7, and 9 HGB forecasts with issue dates and past-only target availability audited',
        candidates=RULES, historical_capture=(1., .95), comparison='Same subset of original TabPFN alerts.'))
    past = join_for_phase(root, False)
    earlier = paired_totals(phase(past))
    chosen = selection(earlier)
    c.writejson(root / 'horizon_confirmation_frozen.json', chosen)
    test = join_for_phase(root, True)
    final = paired_totals(phase(past, test))
    if not final.n.eq(476).all():
        raise ValueError('The test sample changed')
    earlier.to_csv(root / 'horizon_confirmation_past.csv', index=False)
    final.to_csv(root / 'horizon_confirmation_test.csv', index=False)
    for task, pick in chosen.items():
        a = earlier[earlier.model.eq(pick['pair'][0]) & earlier.policy.eq(pick['pair'][1])].iloc[0]
        b = final[final.model.eq(pick['pair'][0]) & final.policy.eq(pick['pair'][1])].iloc[0]
        print(task, pick, 'past', a.detected, a.fp, 'trial', b.detected, b.fp, flush=True)


if __name__ == '__main__':
    main()
