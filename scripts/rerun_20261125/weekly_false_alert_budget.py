"""Evaluate a false-alert budget on the already generated weekly experiment scores."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import core as c
from alert_policy_audit_20261126 import calibrate, threshold as alert_threshold
from weekly_seasonal_alerts import BUNDLE_NAME, MODEL_NAME, REFERENCE


BUDGET_FRACTION = .75
MIN_DETECTION = .75
KEYS = ['target', 'item', 'bundle', 'model']


def budget_threshold(known, cap):
    y = known.spike_label.to_numpy(int)
    if len(np.unique(y)) < 2:
        return np.inf
    score = known.score.to_numpy()
    order = np.argsort(-score, kind='stable')
    ranks = np.r_[np.flatnonzero(np.diff(score[order])), len(y) - 1]
    hits = np.cumsum(y[order])[ranks]
    false = ranks + 1 - hits
    possible = np.flatnonzero((false <= cap) & (hits > 0))
    if not len(possible):
        return np.inf
    candidates = possible[hits[possible] == hits[possible].max()]
    return float(score[order[ranks[candidates[0]]]])


def counts(rows, threshold):
    y = rows.spike_label.to_numpy(dtype=bool)
    predicted = rows.score.to_numpy() >= threshold
    return {'tp': int((predicted & y).sum()), 'fp': int((predicted & ~y).sum()), 'total_positive': int(y.sum())}


def check_options(past, test=None):
    results, parameters = [], []
    for (target, item), history in past.groupby(['target', 'item']):
        original_bundle, original_model, _ = REFERENCE[target]
        ref = history[history.bundle.eq(original_bundle) & history.model.eq(original_model)]
        boundaries = sorted(history.fold.unique())[1:] if test is None else ['test']
        for fold in boundaries:
            earlier = history[history.future_date.lt(fold)] if test is None else history
            ref_earlier = ref[ref.future_date.lt(fold)] if test is None else ref
            baseline_cut = alert_threshold(calibrate(ref_earlier, 'F1'))
            cap = int(np.floor(BUDGET_FRACTION * counts(ref_earlier, baseline_cut)['fp']))
            actual = history[history.fold.eq(fold)] if test is None else test[test.target.eq(target) & test.item.eq(item)]
            ref_valid = actual[actual.bundle.eq(original_bundle) & actual.model.eq(original_model)]
            results.append(dict(target=target, item=item, bundle=original_bundle, model=original_model, fold=fold,
                                policy='reference_f1', **counts(ref_valid, baseline_cut)))
            for (bundle, model), fit in earlier.groupby(['bundle', 'model']):
                valid = actual[actual.bundle.eq(bundle) & actual.model.eq(model)]
                cut = budget_threshold(fit, cap)
                parameters.append(dict(target=target, item=item, fold=fold, bundle=bundle, model=model, threshold=cut, cap=cap))
                results.append(dict(target=target, item=item, bundle=bundle, model=model, fold=fold,
                                    policy='false_budget', **counts(valid, cut)))
    return pd.DataFrame(results), pd.DataFrame(parameters)


def aggregate(frame):
    return frame.groupby(['target', 'bundle', 'model', 'policy'], as_index=False)[['tp', 'fp', 'total_positive']].sum()


def select(summary):
    selected = {}
    for target, section in summary.groupby('target'):
        baseline = section[section.policy.eq('reference_f1')].iloc[0]
        candidates = section[section.policy.eq('false_budget') & (section.tp >= MIN_DETECTION * baseline.tp)
                             & (section.fp <= BUDGET_FRACTION * baseline.fp)]
        if len(candidates):
            best = candidates.sort_values(['tp', 'fp', 'bundle', 'model'], ascending=[False, True, True, True]).iloc[0]
        else:
            best = baseline
        selected[target] = dict(model=best.model, bundle=best.bundle, policy=best.policy, eligible=len(candidates))
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    directory = parser.parse_args().directory
    past = pd.read_csv(directory / 'oof_predictions.csv', float_precision='round_trip')
    history, _ = check_options(past)
    summary = aggregate(history)
    selected = select(summary)
    c.writejson(directory / 'false_budget_selection.json', selected)
    summary.to_csv(directory / 'false_budget_past.csv', index=False)
    test = pd.read_csv(directory / 'test_predictions.csv', float_precision='round_trip')
    final, params = check_options(past, test)
    final.to_csv(directory / 'false_budget_per_crop.csv', index=False)
    params.to_csv(directory / 'false_budget_thresholds.csv', index=False)
    table = aggregate(final)
    table.to_csv(directory / 'false_budget_test.csv', index=False)
    for target, pick in selected.items():
        subset = table[table.target.eq(target)]
        winner = subset[subset.bundle.eq(pick['bundle']) & subset.model.eq(pick['model']) & subset.policy.eq(pick['policy'])].iloc[0]
        print(target, BUNDLE_NAME[winner.bundle], MODEL_NAME[winner.model], winner.policy, 'eligible on past', pick['eligible'],
              'test hits/false', winner.tp, winner.fp, flush=True)


if __name__ == '__main__':
    main()
