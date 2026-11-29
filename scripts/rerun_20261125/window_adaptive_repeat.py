"""Suppress only declining repeat alerts and protect the original first alerts."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import core as c
from alert_policy_audit_20261126 import calibrate, threshold as alert_threshold
from window_episode_alerts import DATE, KEY, episodes, covered


DOMINANCE = (0.60, 0.75, 0.90, 1.00)
RESCUE = ('none', 'base_catboost', 'base_tabpfn')
RULES = [(0, 1., 'none'), *[(days, ratio, 'none') for days in (1, 2) for ratio in DOMINANCE],
         *[(days, .90, other) for days in (1, 2) for other in RESCUE[1:]]]


def settings(known):
    return {column: alert_threshold(calibrate(known.assign(score=known[column]), 'F1'))
            for column in ['base_hgb', *RESCUE[1:]]}


def filter_repeats(valid, threshold, days, ratio, corroboration):
    score = valid.base_hgb.to_numpy()
    positions = valid.observation_index.to_numpy()
    originally = score >= threshold['base_hgb']
    permits = (valid[corroboration].to_numpy() >= threshold[corroboration]
               if corroboration != 'none' else np.zeros(len(valid), dtype=bool))
    candidate = np.zeros(len(valid), dtype=bool)
    since, previous = -10000, 0.
    for i in np.flatnonzero(originally):
        if positions[i] - since <= days and score[i] < ratio * previous and not permits[i]:
            continue
        candidate[i] = True
        since, previous = positions[i], score[i]
    return originally, candidate


def evaluate(past, test=None):
    values, policy_details = [], []
    for item, historical in past.groupby('item'):
        historical = historical.sort_values(DATE)
        folds = sorted(historical.fold.unique())[1:] if test is None else ['test']
        for fold in folds:
            known = historical[historical.future_date.lt(fold)] if test is None else historical
            valid = historical[historical.fold.eq(fold)] if test is None else test[test.item.eq(item)].sort_values(DATE)
            run = episodes(valid)
            threshold = settings(known)
            for days, ratio, confirmation in RULES:
                orig, candidate = filter_repeats(valid, threshold, days, ratio, confirmation)
                groups, base_groups = covered(candidate, run), covered(orig, run)
                values.append(dict(days=days, ratio=ratio, confirmation=confirmation, item=item, fold=fold,
                    detections=len(groups), original_detections=len(base_groups), lost=len(base_groups - groups),
                    tp=int((candidate & (run >= 0)).sum()), fp=int((candidate & (run < 0)).sum()),
                    original_fp=int((orig & (run < 0)).sum())))
                if test is not None:
                    policy_details.append(valid[KEY].assign(positive_run=run, days=days, ratio=ratio, confirmation=confirmation,
                                          alert=candidate, reference_alert=orig))
    return pd.DataFrame(values), pd.concat(policy_details) if policy_details else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    out = parser.parse_args().directory
    c.writejson(out / 'adaptive_repeat_protocol.json', dict(variants=RULES, script_sha256=c.sha(Path(__file__)),
        selection='Retain every historical baseline-detected group, then minimize historical false alerts. '
                  'Suppression applies only to declined repeat scores within one or two trading observations.'))
    past = pd.read_csv(out / 'oof_scores.csv', float_precision='round_trip')
    historical, _ = evaluate(past)
    keys = ['days', 'ratio', 'confirmation']
    columns = ['detections', 'original_detections', 'lost', 'tp', 'fp', 'original_fp']
    summary = historical.groupby(keys, as_index=False)[columns].sum()
    feasible = summary[summary.lost.eq(0) & summary.fp.lt(summary.original_fp)]
    best = ([0, 1., 'none'] if feasible.empty else
            feasible.sort_values(['fp', 'days', 'ratio', 'confirmation']).iloc[0][keys].tolist())
    c.writejson(out / 'adaptive_repeat_selection.json', dict(days=int(best[0]), ratio=float(best[1]),
                                                         confirmation=best[2], eligible=len(feasible)))
    summary.to_csv(out / 'adaptive_repeat_past.csv', index=False)
    test = pd.read_csv(out / 'test_scores.csv', float_precision='round_trip')
    metrics, alerts = evaluate(past, test)
    final = metrics.groupby(keys, as_index=False)[columns].sum()
    final.to_csv(out / 'adaptive_repeat_test.csv', index=False)
    metrics.to_csv(out / 'adaptive_repeat_test_per_crop.csv', index=False)
    alarms = alerts[alerts.days.eq(best[0]) & alerts.ratio.eq(best[1]) & alerts.confirmation.eq(best[2])]
    alarms.to_csv(out / 'adaptive_repeat_selected_alerts.csv', index=False)
    print(final.to_string(index=False), flush=True)
    print('Frozen selection:', best, 'qualifying:', len(feasible), flush=True)


if __name__ == '__main__':
    main()
