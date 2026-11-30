"""Compare episode-oriented learning and return forecasting on fixed alert windows."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

import window_episode_alerts as event


c = event.c
DATE, KEY = event.DATE, event.KEY
PUBLIC = event.screen.w.public
OLD = c.ROOT / 'model_results/window_episode_alerts_v01'
FAMILIES = dict(logistic='LogisticRegression', hgb='HistGradientBoosting')
OBJECTIVES = ('daily', 'equal_episode', 'early_episode', 'first_origin')
BUDGETS = (.15, .25, .35)
PRIMARY_BUDGET = .25
SCORES = ('tabpfn_replay', 'hgb_sqrt_replay', 'return_mean', 'return_q80',
          *(f'{name}_{objective}' for name in FAMILIES for objective in OBJECTIVES))


def weights(train, objective):
    positive = train.spike_label.eq(1).to_numpy()
    result = np.ones(len(train))
    if objective != 'daily':
        runs = event.episodes(train.assign(fold='train'))
        for run in np.unique(runs[positive]):
            positions = np.flatnonzero(runs == run)
            if objective == 'first_origin':
                result[positions[1:]] = 0.
                continue
            mass = np.exp2(-np.arange(len(positions), dtype=float)) if objective == 'early_episode' else np.ones(len(positions))
            result[positions] = mass / mass.sum()
    for mask in (positive, ~positive):
        result[mask] *= (result > 0).sum() / (2 * result[mask].sum())
    return result


def model_scores(train, valid, columns):
    scores = {}
    target = train.spike_label.astype(int)
    for family, name in FAMILIES.items():
        for objective in OBJECTIVES:
            if target.nunique() < 2:
                scores[f'{family}_{objective}'] = np.full(len(valid), float(target.mean()))
                continue
            mass = weights(train, objective)
            usable = mass > 0
            classifier = c.model(name)
            last, learner = classifier.steps[-1]
            learner.set_params(class_weight=None)
            classifier.fit(train.loc[usable, columns], target[usable], **{f'{last}__sample_weight': mass[usable]})
            scores[f'{family}_{objective}'] = classifier.predict_proba(valid[columns])[:, 1]
    increase = np.log1p(train.future_return)
    for score, loss, level in [('return_mean', 'squared_error', None), ('return_q80', 'quantile', .8)]:
        regressor = make_pipeline(SimpleImputer(strategy='median', add_indicator=True),
            HistGradientBoostingRegressor(loss=loss, quantile=level, max_iter=250, max_leaf_nodes=15,
                                          learning_rate=.05, l2_regularization=1., random_state=c.SEED))
        scores[score] = regressor.fit(train[columns], increase).predict(valid[columns])
    return scores


def score_periods(crops, test):
    path = OLD / ('test_scores.csv' if test else 'oof_scores.csv')
    old = pd.read_csv(path, parse_dates=[DATE, 'future_date'], float_precision='round_trip')
    periods = [(PUBLIC.TEST_START, None)] if test else PUBLIC.VALIDATION
    records = []
    for start, end in periods:
        fold = 'test' if test else start
        for item, (panel, groups) in crops.items():
            train = panel[panel.all_resolved.lt(start)].sort_values(DATE)
            valid = panel[panel[DATE].ge(start)].sort_values(DATE)
            if end:
                valid = valid[valid.all_resolved.le(end)]
            assert train.all_resolved.max() < valid[DATE].min()
            sample = old[old.item.eq(item) & old.fold.eq(fold)].sort_values(DATE)
            keys = KEY + ['observation_index']
            pd.testing.assert_frame_equal(sample[keys].reset_index(drop=True), valid[keys].reset_index(drop=True), check_dtype=False)
            scores = model_scores(train, valid, groups['original'])
            records.append(valid[keys].assign(fold=fold, latest_training_label=train.all_resolved.max(),
                tabpfn_replay=sample.base_tabpfn.to_numpy(), hgb_sqrt_replay=sample.episode_weighted_hgb.to_numpy(), **scores))
        print(f'Scored {fold} with {len(SCORES)} score types per crop', flush=True)
    return pd.concat(records, ignore_index=True).sort_values(['item', DATE])


def calibrate(history, score, budget, *, minimum_score=-np.inf):
    runs = event.episodes(history)
    thresholds = np.r_[np.unique(history.loc[history[score].ge(minimum_score), score]), np.inf]
    alerts = event.notifications(history, score, thresholds, pause=1)
    false_count = alerts[:, runs < 0].sum(axis=1)
    cap = int(np.floor(budget * (runs < 0).sum()))
    eligible = np.flatnonzero(false_count <= cap)
    detected = np.zeros(len(thresholds), dtype=int)
    first_two = np.zeros_like(detected)
    for run in np.unique(runs[runs >= 0]):
        positions = np.flatnonzero(runs == run)
        detected += alerts[:, positions].any(axis=1)
        first_two += alerts[:, positions[:2]].any(axis=1)
    best = eligible[np.lexsort((-thresholds[eligible], false_count[eligible], -first_two[eligible], -detected[eligible]))[0]]
    return thresholds[best], cap, int(false_count[best])


def evaluation(past, future=None):
    metrics, timings, rules, predictions = [], [], [], []
    for item, history in past.groupby('item'):
        test = future[future.item.eq(item)] if future is not None else None
        folds = ['test'] if test is not None else sorted(history.fold.unique())[1:]
        for fold in folds:
            known = history if test is not None else history[history.future_date.lt(fold)]
            valid = test if test is not None else history[history.fold.eq(fold)]
            if test is not None:
                assert known.future_date.max() < valid[DATE].min()
            runs = event.episodes(valid)
            labels = runs >= 0
            dates = valid[DATE].to_numpy()
            groups = {int(run): np.flatnonzero(runs == run) for run in np.unique(runs[labels])}
            for method in SCORES:
                ap = float(average_precision_score(labels, valid[method])) if labels.any() else np.nan
                for budget in BUDGETS:
                    cut, cap, fp_oof = calibrate(known, method, budget)
                    fired = event.notifications(valid, method, cut, pause=1)[0]
                    rules.append(dict(item=item, fold=fold, method=method, budget=budget, cutoff=cut,
                                      calibration_cap=cap, calibration_fp=fp_oof, latest_calibration_label=known.future_date.max()))
                    hits, first_two, on_first = 0, 0, 0
                    for run, positions in groups.items():
                        hit = positions[fired[positions]]
                        hits += bool(hit.size)
                        first_two += bool(fired[positions[:2]].any())
                        on_first += bool(fired[positions[0]])
                        timings.append(dict(item=item, fold=fold, method=method, budget=budget, episode=run,
                            start=dates[positions[0]], length=len(positions), first_alert=dates[hit[0]] if hit.size else pd.NaT))
                    metrics.append(dict(item=item, fold=fold, method=method, budget=budget, n=len(valid),
                        negative_n=int((~labels).sum()), episodes=len(groups), detected=hits, first_two=first_two,
                        first_day=on_first, fp=int((fired & ~labels).sum()), tp=int((fired & labels).sum()), ap=ap))
                    predictions.append(valid[KEY].assign(fold=fold, method=method, budget=budget,
                        episode=runs, alert=fired, score=valid[method]))
    return tuple(pd.DataFrame(rows) for rows in (metrics, timings, rules)) + (pd.concat(predictions, ignore_index=True),)


def summarize(metrics, timings):
    columns = ['n', 'negative_n', 'episodes', 'detected', 'first_two', 'first_day', 'fp', 'tp']
    keys = ['method', 'budget']
    main = metrics.groupby(keys)[columns].sum().join(metrics.groupby(keys).ap.mean()).reset_index()
    pair = ['item', 'fold', 'episode', 'budget']
    timing = timings.merge(timings[timings.method.eq('tabpfn_replay')][pair + ['first_alert']].rename(
        columns={'first_alert': 'reference_first'}), on=pair, validate='many_to_one')
    timing['lost_from_tabpfn'] = timing.reference_first.notna() & timing.first_alert.isna()
    timing['new_vs_tabpfn'] = timing.reference_first.isna() & timing.first_alert.notna()
    timing['earlier_vs_tabpfn'] = timing.first_alert.lt(timing.reference_first)
    timing['later_vs_tabpfn'] = timing.first_alert.gt(timing.reference_first)
    paired = timing.groupby(keys)[['lost_from_tabpfn', 'new_vs_tabpfn', 'earlier_vs_tabpfn', 'later_vs_tabpfn']].sum().reset_index()
    return main.merge(paired, on=keys, validate='one_to_one'), timing


@threadpool_limits.wrap(limits=2)
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    crops = event.load_crops(args.data)
    past = score_periods(crops, test=False)
    past_metrics, past_times, past_rules, past_alerts = evaluation(past)
    past_summary, past_paired = summarize(past_metrics, past_times)
    primary = past_summary[past_summary.budget.eq(PRIMARY_BUDGET)]
    order = primary.sort_values(['detected', 'first_two', 'fp', 'method'], ascending=[False, False, True, True])
    c.writejson(args.out / 'protocol_before_test.json', dict(input_sha256=c.sha(args.data), window_days=[5, 9], increase=.20,
        original_groups_only=True, primary_budget=PRIMARY_BUDGET, budgets=BUDGETS, pause_trading_observations=1,
        ordering=['maximum detected episodes', 'maximum first two origins', 'minimum false alarms', 'method name'],
        candidate_from_past_only=order.method.iloc[0], all_past_order=list(order.method),
        final_cutoffs=[dict(item=item, method=score, budget=budget, threshold=str(calibrate(history, score, budget)[0]))
                       for item, history in past.groupby('item') for score in SCORES for budget in BUDGETS]))
    future = score_periods(crops, test=True)
    test_metrics, test_times, test_rules, test_alerts = evaluation(past, future)
    test_summary, test_paired = summarize(test_metrics, test_times)
    for prefix, frames in [('past', (past, past_metrics, past_paired, past_rules, past_alerts, past_summary)),
                           ('test', (future, test_metrics, test_paired, test_rules, test_alerts, test_summary))]:
        for filename, frame in zip(('scores', 'by_crop_fold', 'first_alerts', 'cutoffs', 'alerts', 'summary'), frames, strict=True):
            frame.to_csv(args.out / f'{prefix}_{filename}.csv', index=False)
    print(test_summary[test_summary.budget.eq(PRIMARY_BUDGET)].drop(columns='budget').to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
