"""Test temporary stricter alerts after a streak of resolved false alarms."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

import core as c
from window_alert_evidence import audit, freeze, TEST_START, timing
from window_episode_alerts import DATE, KEY, episodes
from window_horizon_confirmation import HORIZONS, WINDOW, join_for_phase
from window_selective_warnings import paired_totals


SPANS = (21, 42)
STREAKS = (2, 3)
RESCUES = (.65, .80)
BASES = ('tab_alarm', 'repeat_alarm')
REFERENCE = ('repeat', 'fixed')


def resolved_streaks(earlier, current):
    """Replay every original model alert once its full outcome is observable."""
    ledger = pd.concat([earlier, current]).loc[lambda row: row.tab_alarm].sort_values(DATE)
    streak = {span: [] for span in SPANS}
    for date in current[DATE]:
        finished = ledger[ledger.future_date.lt(date)]
        for span in SPANS:
            recent = finished.loc[finished.future_date.ge(date - pd.Timedelta(days=span)), 'spike_label'].to_numpy()
            successful = np.flatnonzero(recent)
            streak[span].append(len(recent) if not successful.size else len(recent) - successful[-1] - 1)
    return {span: np.asarray(count) for span, count in streak.items()}


def replay(past, test=None, selections=()):
    records, notices = [], []
    for item, group in past.groupby('item', sort=True):
        history = group.sort_values(DATE)
        folds = sorted(group.fold.unique())[1:] if test is None else ['test']
        for fold in folds:
            start = fold if test is None else TEST_START
            earlier = history[history.future_date.lt(start)]
            current = (history[history.fold.eq(fold)] if test is None else test[test.item.eq(item)]).sort_values(DATE)
            streaks = resolved_streaks(earlier, current)
            original, repeat = (current[column].to_numpy(dtype=bool) for column in BASES)
            runs = episodes(current)
            rescue_cuts = earlier.loc[earlier.tab_alarm, 'base_tabpfn'].quantile(list(RESCUES))
            masks = [('original', 'fixed', original), (*REFERENCE, repeat)]
            for span, streak, percentile, base in product(SPANS, STREAKS, RESCUES, BASES):
                cutoff = rescue_cuts[percentile]
                stressed = (streaks[span] >= streak) & np.isfinite(cutoff)
                high_confidence = current.base_tabpfn.ge(cutoff).to_numpy()
                alert = current[base].to_numpy(dtype=bool) & (~stressed | high_confidence)
                name = f'{span}days_{streak}false_p{percentile:.2f}'
                masks.append((name, base, alert))
            for name, policy, alert in masks:
                records.append(audit(name, policy, item, fold, current, alert, original, runs))
                if test is not None and (name, policy) in selections:
                    notices.append(current[KEY].assign(model=name, policy=policy, positive_run=runs,
                                                       alert=alert, tab_alert=original))
    return pd.DataFrame(records), pd.concat(notices) if notices else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    out = parser.parse_args().directory
    prev = c.ROOT / 'model_results/window_selective_warnings_v02'
    sources = [prev / 'oof_gate_scores.csv', prev / 'test_alerts.csv',
               *(WINDOW / f'{phase}_scores.csv' for phase in ('oof', 'test')),
               *(HORIZONS / f'horizon_{phase}_predictions.csv' for phase in ('oof', 'test'))]
    hashes = {str(path): c.sha(path) for path in sources}
    c.writejson(out / 'feedback_protocol.json', dict(source_sha256=hashes, script_sha256=c.sha(Path(__file__)),
        lookback_days=SPANS, failures=STREAKS, rescue_percentiles=RESCUES, bases=BASES,
        rule='Use only original alerts with an outcome resolved before issuance; freeze policy on past forward quarters.'))
    past = join_for_phase(prev, False)
    history, _ = replay(past)
    earlier = paired_totals(history)
    choices = freeze(earlier)
    c.writejson(out / 'feedback_frozen.json', choices)
    earlier.to_csv(out / 'feedback_past.csv', index=False)
    history.to_csv(out / 'feedback_past_per_crop_quarter.csv', index=False)

    observed = join_for_phase(prev, True)
    details, flags = replay(past, observed, {REFERENCE, *(tuple(choice) for choice in choices.values())})
    final = paired_totals(details)
    past_index, test_index = (frame.set_index(['model', 'policy']) for frame in (earlier, final))
    if not final.n.eq(476).all() or test_index.loc[REFERENCE, ['detected', 'fp']].tolist() != [36, 78]:
        raise ValueError('The aligned sample or benchmark has changed')
    if hashes != {str(path): c.sha(path) for path in sources}:
        raise ValueError('An archived input changed')
    details.to_csv(out / 'feedback_test_per_crop.csv', index=False)
    final.to_csv(out / 'feedback_test.csv', index=False)
    flags.to_csv(out / 'feedback_test_selected_alerts.csv', index=False)
    timing(flags).to_csv(out / 'feedback_test_episode_timing.csv', index=False)
    for label, key in choices.items():
        a, b = past_index.loc[tuple(key)], test_index.loc[tuple(key)]
        print(label, key, 'past', a.detected, a.fp, 'trial', b.detected, b.fp, flush=True)


if __name__ == '__main__':
    main()
