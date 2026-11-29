"""Match selected warnings to the original TabPFN and verify interval counts."""

import argparse
import json
from pathlib import Path

import pandas as pd

from post_qwen_model_screen import DATE, PRICE
from window_episode_alert_audit import paired_counts
import window_tabpfn_policy_search as trial


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', required=True, type=Path)
    parser.add_argument('--data', required=True, type=Path)
    args = parser.parse_args()
    out = args.directory
    selections = json.loads((out / 'frozen_selection.json').read_text(encoding='utf-8'))
    all_alerts = pd.read_csv(out / 'test_alerts.csv', parse_dates=[DATE, 'future_date'])
    source = pd.read_csv(args.data, parse_dates=[DATE])
    prices = {item: frame.set_index(DATE)[PRICE].sort_index() for item, frame in source.groupby('item')}
    all_results = pd.read_csv(out / 'test_summary.csv')
    exact = all_results[all_results.lost_tab.eq(0) & all_results.fp.lt(92)].sort_values(['fp', 'detected'], ascending=[True, False])
    count = all_results[all_results.detected.ge(36) & all_results.fp.lt(92)].sort_values(['fp', 'detected'], ascending=[True, False])
    chosen = {purpose: s['pair'] for purpose, s in selections.items()}
    chosen['reference_catboost'] = [trial.RCAT, 'fixed']
    for name, rows in [('observed_same_groups', exact), ('observed_same_count', count)]:
        if len(rows):
            chosen[name] = rows.iloc[0][['model', 'policy']].tolist()
    tables, starts, coverage = [], [], []
    for name, pair in chosen.items():
        model, policy = pair
        selected = (all_alerts[all_alerts.model.eq(model) & all_alerts.policy.eq(policy)]
                    .rename(columns={'alert': 'alert_candidate', 'tab_alert': 'alert_base'}))
        if len(selected) != 476 or selected.duplicated(['item', DATE]).any():
            raise ValueError('The audit must compare the same 476 issue dates')
        pair_deltas, lead = paired_counts(selected, prices, name)
        tables.append(pair_deltas)
        starts.append(lead)
        coverage.append(dict(selection=name, model=model, policy=policy,
                             **all_results[all_results.model.eq(model) & all_results.policy.eq(policy)].drop(columns=['model', 'policy']).iloc[0].to_dict()))
    pd.DataFrame(coverage).to_csv(out / 'audited_comparison.csv', index=False)
    pd.concat(tables, ignore_index=True).to_csv(out / 'paired_alert_deltas.csv', index=False)
    pd.concat(starts, ignore_index=True).to_csv(out / 'first_alert_timing.csv', index=False)
    print(pd.DataFrame(coverage)[['selection', 'model', 'policy', 'detected', 'lost_tab', 'fp']].to_string(index=False))
    print(pd.concat(tables).round(2).to_string(index=False))


if __name__ == '__main__':
    main()
