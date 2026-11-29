"""Check crop-specific selection, matched alert differences, and warning lead times."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

import core as c
import window_episode_alerts as experiment
from post_qwen_model_screen import PRICE


DATE, REFERENCE = experiment.DATE, experiment.REFERENCE


def choose_crop_policies(past):
    rows = []
    for item, data in past.groupby('item'):
        base = data[data.model.eq(REFERENCE[0]) & data.policy.eq(REFERENCE[1])].set_index('fold')
        candidates = []
        for (model, policy), section in data.groupby(['model', 'policy']):
            panel = section.set_index('fold').reindex(base.index)
            if (panel.detected_runs.sum() >= base.detected_runs.sum() and panel.fp.sum() < base.fp.sum()
                    and panel.fp.lt(base.fp).sum() >= 3):
                candidates.append(dict(model=model, policy=policy, fp=int(panel.fp.sum()),
                                       detected=int(panel.detected_runs.sum()), lost=int(panel.baseline_runs_lost.sum())))
        if candidates:
            winner = min(candidates, key=lambda r: (r['fp'], -r['detected'], r['lost'], r['model'], r['policy']))
        else:
            winner = dict(model=REFERENCE[0], policy=REFERENCE[1], fp=int(base.fp.sum()),
                          detected=int(base.detected_runs.sum()), lost=0)
        rows.append(dict(item=item, eligible=len(candidates), **winner))
    return pd.DataFrame(rows)


def join_alerts(test, choice):
    keys = ['item', DATE, 'future_date', 'spike_label', 'positive_run']
    selected = test.merge(choice[['item', 'model', 'policy']], on=['item', 'model', 'policy'], validate='many_to_one')
    base = test[test.model.eq(REFERENCE[0]) & test.policy.eq(REFERENCE[1])]
    matched = base[keys + ['alert']].merge(selected[keys + ['alert']], on=keys,
                                          suffixes=('_base', '_candidate'), validate='one_to_one')
    if len(matched) != 476:
        raise ValueError('The selected warning rule does not cover all test origins')
    return matched


def paired_counts(data, aligned_prices, name):
    cases = data[data.positive_run.ge(0)]
    episodes = cases.groupby(['item', 'positive_run']).agg(anchor=(DATE, 'min'), old=('alert_base', 'any'),
                                                           new=('alert_candidate', 'any')).reset_index()
    time = data[data.spike_label.eq(0)].copy()
    time['false_delta'] = time.alert_candidate.astype(int) - time.alert_base.astype(int)
    dates = pd.Index(data[DATE].unique()).sort_values()
    fp = time.groupby(DATE).false_delta.sum().reindex(dates, fill_value=0)
    hits = episodes.assign(delta=episodes.new.astype(int) - episodes.old.astype(int)).groupby('anchor').delta.sum().reindex(dates, fill_value=0)
    values = np.column_stack([hits.to_numpy(), fp.to_numpy()])
    n = len(values)
    rng = np.random.default_rng(20261129)
    starts = rng.integers(n, size=(2000, (n + 13) // 14))
    idx = ((starts[:, :, None] + np.arange(14)) % n).reshape(2000, -1)[:, :n]
    lo, hi = np.quantile(values[idx].sum(axis=1), [.025, .975], axis=0)
    difference = pd.DataFrame(dict(comparison=name, metric=['detected_runs', 'false_alerts'],
                                   delta=values.sum(axis=0), lower=lo, upper=hi))
    lead_details = []
    for flag in ['alert_base', 'alert_candidate']:
        first = cases[cases[flag]].sort_values(DATE).drop_duplicates(['item', 'positive_run'])
        for row in first.to_dict('records'):
            item, origin = row['item'], row[DATE]
            prices = aligned_prices[item]
            window = prices.loc[origin + pd.Timedelta(days=5):origin + pd.Timedelta(days=9)]
            hits = window[window.div(prices.loc[origin]).sub(1.).ge(.20)]
            if hits.empty:
                raise ValueError('A detected positive origin has no verified price crossing')
            lead_details.append(dict(comparison=name, role=flag, item=item, run=row['positive_run'], origin=origin,
                                     first_crossing=hits.index[0], days_to_crossing=(hits.index[0] - origin).days))
    return difference, pd.DataFrame(lead_details)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    args = parser.parse_args()
    out = args.directory
    history = pd.read_csv(out / 'past_per_crop_quarter.csv')
    crop_policy = choose_crop_policies(history)
    crop_policy.to_csv(out / 'crop_frozen_selection.csv', index=False)
    c.writejson(out / 'crop_selection_protocol.json', dict(past_sha256=c.sha(out / 'past_per_crop_quarter.csv'),
        script_sha256=c.sha(Path(__file__)), rule='Per crop, retain the historical total number of detected runs and reduce false alerts in at least 3 of 5 historical forward folds; choose smallest total false alerts.'))
    frozen = json.loads((out / 'frozen_selection.json').read_text(encoding='utf-8'))
    values = pd.read_csv(out / 'test_alerts.csv', parse_dates=[DATE, 'future_date'])
    official = pd.read_csv(args.data, parse_dates=[DATE])
    prices = {item: part.set_index(DATE)[PRICE].sort_index() for item, part in official.groupby('item')}
    differences, leads, crops = [], [], []
    for tag, choice in [('count_preserving', frozen['count_preserving']), ('same_runs_preserving', frozen['same_runs_preserving']),
                        ('retaining_90pct', frozen['retaining_90pct']), ('per_crop', None)]:
        config = (crop_policy if choice is None else
                  pd.DataFrame([dict(item=item, model=choice[0], policy=choice[1]) for item in c.ITEMS]))
        joined = join_alerts(values, config)
        paired, lead = paired_counts(joined, prices, tag)
        differences.append(paired)
        leads.append(lead)
        crop_report = pd.read_csv(out / 'test_per_crop.csv').merge(config[['item', 'model', 'policy']],
                                                                  on=['item', 'model', 'policy'], validate='many_to_one')
        crops.append(crop_report.assign(selection=tag))
    pd.concat(differences).to_csv(out / 'paired_alert_deltas.csv', index=False)
    pd.concat(leads).to_csv(out / 'first_alert_timing.csv', index=False)
    comparison = pd.concat(crops)
    comparison.to_csv(out / 'selected_per_crop.csv', index=False)
    fixed = pd.read_csv(out / 'test_scores.csv')
    ap = pd.DataFrame([dict(item=item, model=model, ap=average_precision_score(block.spike_label, block[model]))
                       for item, block in fixed.groupby('item') for model in experiment.LABELS])
    ap.to_csv(out / 'ap_by_model_crop.csv', index=False)
    print(comparison.groupby('selection')[['detected_runs', 'baseline_runs_kept', 'baseline_runs_lost',
          'new_runs_detected', 'fp']].sum().to_string(), flush=True)
    print(pd.concat(differences).to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
