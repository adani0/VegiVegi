"""Audit whether historical model-confirmation selection is stable across folds."""

import argparse
from pathlib import Path

import pandas as pd


def choose(prior):
    if prior.empty:
        return 0
    table = prior.drop(columns=['item', 'fold', 'cutoff']).groupby('rule', as_index=False).sum()
    eligible = table[table.new_fp.lt(table.old_fp) & table.protected_removed.eq(0) & table.new_detected.eq(table.old_detected)]
    if eligible.empty:
        return 0
    ranked = eligible.sort_values(['proxy_supported', 'restored_tp', 'restored_fp', 'rule'],
                                  ascending=[False, False, True, True])
    return int(ranked.iloc[0].rule)


def evaluate_one(runs, fold, selected):
    data = runs[runs.fold.eq(fold)]
    after = data[data.rule.eq(selected)].drop(columns=['item', 'fold', 'cutoff']).sum()
    before = data[data.rule.eq(0)].drop(columns=['item', 'fold', 'cutoff']).sum()
    return dict(fold=fold, rule=selected, protected_firsts=int(after.same_early_candidates),
                proxy_n=int(after.proxy_n), proxy_supported=int(after.proxy_supported),
                fp_unfiltered=int(after.old_fp), fp_screen_only=int(before.new_fp), fp_selected=int(after.new_fp),
                historical_restored_tp=int(after.restored_tp), historical_restored_fp=int(after.restored_fp),
                detected=int(after.new_detected), early_dates_removed=int(after.protected_removed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    runs = pd.read_csv(args.directory / 'past_per_fold.csv')
    if runs.fold.eq('test').any():
        raise ValueError('This stability audit may only inspect earlier folds')
    rules = pd.read_csv(args.directory / 'past_summary.csv', usecols=['rule', 'signal', 'calibration', 'parameter'])
    chronology, sensitivity = [], []
    for fold in sorted(runs.fold.unique()):
        chosen = choose(runs[runs.fold.lt(fold)])
        chronology.append(dict(training_folds=runs.loc[runs.fold.lt(fold), 'fold'].nunique(),
                               **evaluate_one(runs, fold, chosen)))
        sensitivity.append(evaluate_one(runs, fold, choose(runs[runs.fold.ne(fold)])))
    sequential = pd.DataFrame(chronology).merge(rules, on='rule', validate='many_to_one')
    toggled = pd.DataFrame(sensitivity).merge(rules, on='rule', validate='many_to_one')
    sequential.to_csv(args.directory / 'historical_nested_selection.csv', index=False)
    toggled.to_csv(args.directory / 'historical_leave_one_fold_out_sensitivity.csv', index=False)
    print(sequential.to_string(index=False), flush=True)
    print(toggled[['fold', 'signal', 'calibration', 'parameter', 'proxy_supported', 'proxy_n', 'fp_selected']].to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
