"""Compare only-hit alerts with false alerts and replay conservative filters."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

import core as c
import window_episode_alerts as ep
from window_alert_evidence import TEST_START, audit, timing
from window_horizon_confirmation import HORIZONS, WINDOW, join_for_phase
from window_selective_warnings import paired_totals
from weekly_variant_screen import DATE, PRICE


VOLUME = '거래물량_kg'
PREDICTIONS = ('base_tabpfn', 'week_catboost', 'base_hgb', 'extra_trees', 'lightgbm', 'horizon_max')
FEATURES = ('drawdown7', 'drawdown14', 'drawdown28', 'price_fall1', 'volume_vs_median14',
            'risk_jump', 'risk_vs_recent', 'tab_strength', 'horizon_strength', 'model_support',
            'rescue_signal', 'physical_signal')
META = ('model_support', 'horizon_strength', 'tab_strength', 'risk_jump', 'risk_vs_recent',
        'drawdown7', 'drawdown14', 'price_fall1', 'volume_vs_median14')
REFERENCE = ('repeat', 'fixed')
COMPONENTS = ('drawdown7', 'drawdown14', 'drawdown28', 'price_fall1', 'tab_strength',
              'horizon_strength', 'model_support', 'rescue_signal', 'physical_signal', 'trained_guard')
CONSENSUS = {
    'price_and_models_weak': ('physical_signal', 'model_support'),
    'price_and_horizons_weak': ('physical_signal', 'horizon_strength'),
    'price_and_any_model_weak': ('physical_signal', 'rescue_signal'),
    'drawdown_and_models_weak': ('drawdown7', 'model_support'),
    'drawdown_and_guard_weak': ('drawdown7', 'trained_guard'),
}
MARGINS = (0., .05, .10)
LABELS = ('only_hit', 'other_hit', 'false_alert')
EXPLORATORY = ('physical_signal', 'pooled_episode_0.10')


def trading_features(path):
    source = pd.read_csv(path, parse_dates=[DATE])
    records = []
    for _, part in source.groupby('item'):
        values = part.sort_values(DATE).set_index(DATE, drop=False).copy()
        p = values[PRICE]
        values['price_fall1'] = 1 - p / p.shift()
        for days in (7, 14, 28):
            high = p.rolling(f'{days}D', closed='left', min_periods=2).max()
            values[f'drawdown{days}'] = 1 - p / high
        vol = values[VOLUME]
        values['volume_vs_median14'] = vol / vol.rolling('14D', closed='left', min_periods=4).median() - 1
        records.append(values[['item', DATE, 'price_fall1', 'drawdown7', 'drawdown14', 'drawdown28', 'volume_vs_median14']])
    return pd.concat(records, ignore_index=True)


def aligned(previous, prices, test):
    data = join_for_phase(previous, test)
    phase = 'test' if test else 'oof'
    extras = [name for name in PREDICTIONS if name not in data]
    archive = pd.read_csv(WINDOW / f'{phase}_scores.csv', parse_dates=[DATE, 'future_date', 'max_resolved_training_date'])
    if not archive.max_resolved_training_date.lt(archive[DATE]).all():
        raise ValueError('An archived model used future outcomes')
    n = len(data)
    data = data.merge(archive[ep.KEY + ['fold', *extras]], on=ep.KEY + ['fold'], validate='one_to_one')
    data = data.merge(prices, on=['item', DATE], validate='one_to_one').sort_values(['item', DATE]).reset_index(drop=True)
    if n != len(data):
        raise ValueError('Incomplete alignment with the locked sample')
    blocks = data.groupby(['item', 'fold']).base_tabpfn
    data['risk_jump'] = blocks.diff().fillna(0.)
    mean = blocks.transform(lambda s: s.shift().rolling(5, min_periods=1).mean())
    data['risk_vs_recent'] = (data.base_tabpfn - mean).fillna(0.)
    data['run'] = -1
    data['alert_type'] = 'none'
    for _, part in data.groupby(['item', 'fold'], sort=False):
        y = ep.episodes(part)
        original = part.tab_alarm.to_numpy(dtype=bool)
        hit_counts = pd.Series(y[original & (y >= 0)]).value_counts()
        valid = part.repeat_alarm.to_numpy(dtype=bool)
        status = np.select([valid & pd.Series(y).isin(hit_counts[hit_counts.eq(1)].index).to_numpy(),
                            valid & (y >= 0), valid & (y < 0)], LABELS, default='none')
        if np.any(np.isin(y, hit_counts[hit_counts.eq(1)].index) & original & ~valid) and test:
            raise ValueError('A locked earlier singleton disappeared from the replay')
        data.loc[part.index, 'run'] = y
        data.loc[part.index, 'alert_type'] = status
    return data


def ranks(earlier, current):
    result = current.copy()
    for name in (*PREDICTIONS, *FEATURES[:7]):
        values = np.sort(earlier[name].dropna())
        lo = np.searchsorted(values, current[name], side='left')
        hi = np.searchsorted(values, current[name], side='right')
        result['rank_' + name] = np.where(current[name].notna(), (1 + (lo + hi) / 2) / (len(values) + 2), np.nan)
    result['tab_strength'] = result.rank_base_tabpfn
    result['horizon_strength'] = result.rank_horizon_max
    others = [f'rank_{name}' for name in PREDICTIONS[1:-1]]
    result['model_support'] = result[others].median(axis=1)
    result['rescue_signal'] = result[['tab_strength', 'horizon_strength', 'model_support']].max(axis=1)
    result['physical_signal'] = result[['rank_drawdown7', 'rank_drawdown14', 'rank_price_fall1']].mean(axis=1)
    return result


def meta_inputs(data):
    return data[[f'rank_{name}' if name in FEATURES[:7] else name for name in META]].fillna(.5)


def prepare(history):
    blocks = []
    for fold in sorted(history.fold.unique()):
        earlier = history[history.future_date.lt(fold)]
        current = history[history.fold.eq(fold)]
        scores = pd.concat([ranks(earlier[earlier.item.eq(item)], part) for item, part in current.groupby('item')])
        training = pd.concat(blocks) if blocks else history.iloc[:0]
        training = training[training.future_date.lt(fold) & training.alert_type.isin(LABELS)]
        target = training.alert_type.ne('false_alert')
        if target.nunique() == 2:
            model = LogisticRegression(C=.25, max_iter=1000)
            weights = np.where(training.alert_type.eq('only_hit'), 5., np.where(target, 2., 1.))
            model.fit(meta_inputs(training), target, sample_weight=weights)
            scores['trained_guard'] = model.predict_proba(meta_inputs(scores))[:, 1]
        else:
            scores['trained_guard'] = np.nan
        blocks.append(scores)
    return pd.concat(blocks).sort_values(['item', DATE])


def test_features(history, enriched, future):
    blocks = []
    for item, group in future.groupby('item'):
        earlier = history[history.item.eq(item) & history.future_date.lt(TEST_START)]
        blocks.append(ranks(earlier, group))
    result = pd.concat(blocks).sort_values(['item', DATE])
    training = enriched[enriched.alert_type.isin(LABELS) & enriched.future_date.lt(TEST_START)]
    target = training.alert_type.ne('false_alert')
    weights = np.where(training.alert_type.eq('only_hit'), 5., np.where(target, 2., 1.))
    model = LogisticRegression(C=.25, max_iter=1000).fit(meta_inputs(training), target, sample_weight=weights)
    result['trained_guard'] = model.predict_proba(meta_inputs(result))[:, 1]
    return result


def cutoff(known, feature, method):
    candidates = known[known.repeat_alarm].dropna(subset=[feature]).copy()
    candidates = candidates[candidates.run.ge(0)]
    groups = candidates.groupby(['item', 'fold', 'run'])
    requirement = groups[feature].max() if method == 'episode' else groups[feature].first()
    return float(requirement.min()) if len(requirement) >= 4 else -np.inf


def replay(history, test=None, selections=()):
    metrics, notices, cutoffs = [], [], []
    historical_folds = sorted(history.fold.unique())
    folds = historical_folds[1:] if test is None else ['test']
    for fold in folds:
        start = fold if test is None else TEST_START
        known = history[history.future_date.lt(start)]
        current = history[history.fold.eq(fold)] if test is None else test
        for item, part in current.groupby('item'):
            part = part.sort_values(DATE)
            earlier = known[known.item.eq(item)]
            original = part.tab_alarm.to_numpy(dtype=bool)
            repeat = part.repeat_alarm.to_numpy(dtype=bool)
            options = [('original', 'fixed', original), (*REFERENCE, repeat)]
            masks = {}
            for name in COMPONENTS:
                column = f'rank_{name}' if name in FEATURES[:7] else name
                values = part[column].to_numpy()
                for scope, archive in [('item', earlier), ('pooled', known)]:
                    for method in ('episode', 'first'):
                        # The first historical block has no earlier percentile reference.
                        prior = archive[archive.fold.ne(historical_folds[0])]
                        floor = cutoff(prior, column, method)
                        for margin in MARGINS:
                            policy = f'{scope}_{method}_{margin:.2f}'
                            keep = ~np.isfinite(values) | (values >= floor - margin)
                            masks[name, policy] = repeat & keep
                            options.append((name, policy, masks[name, policy]))
                            cutoffs.append(dict(item=item, fold=fold, model=name, policy=policy, threshold=floor-margin))
            for name, (price, supporting) in CONSENSUS.items():
                for feature, policy in list(masks):
                    if feature == price:
                        alert = masks[price, policy] | masks[supporting, policy]
                        options.append((name, policy, alert))
            runs = ep.episodes(part)
            for name, rule, alert in options:
                metrics.append(audit(name, rule, item, fold, part, alert, original, runs))
                if test is not None and (name, rule) in selections:
                    notices.append(part[ep.KEY].assign(model=name, policy=rule, positive_run=runs,
                                                       alert=alert, tab_alert=original))
    return pd.DataFrame(metrics), pd.DataFrame(cutoffs), pd.concat(notices) if notices else None


def freeze(earlier, details):
    ref = earlier[earlier.model.eq('original')].iloc[0]
    chosen = {}
    for label, floor in [('same', ref.detected), ('one_episode_tolerance', ref.detected - 1)]:
        options = earlier[earlier.detected.ge(floor)]
        winner = options.sort_values(['fp', 'lost_tab', 'model', 'policy']).iloc[0]
        chosen[label] = [winner.model, winner.policy]
    # Also compare a limited rollout: in any past quarter suppress at most 10%
    # of the repeat-policy alerts. The cap is about all notices, not test labels.
    quarters = details.groupby(['model', 'policy', 'fold'], as_index=False)[['fp', 'tp']].sum()
    baseline = quarters[quarters.model.eq('repeat')].set_index('fold')[['fp', 'tp']].sum(axis=1)
    removed = baseline.reindex(quarters.fold).to_numpy() - quarters[['fp', 'tp']].sum(axis=1).to_numpy()
    quarters['under_cap'] = removed <= .10 * baseline.reindex(quarters.fold).to_numpy()
    capped = quarters.groupby(['model', 'policy']).under_cap.all().rename('under_cap').reset_index()
    options = earlier.merge(capped, on=['model', 'policy'], validate='one_to_one')
    winner = options[options.lost_tab.eq(0) & options.under_cap].sort_values(['fp', 'model', 'policy']).iloc[0]
    chosen['limited_rollout'] = [winner.model, winner.policy]
    conservative = earlier[earlier.model.isin(CONSENSUS) & earlier.lost_tab.eq(0)]
    if not conservative.empty:
        winner = conservative.sort_values(['fp', 'model', 'policy']).iloc[0]
        chosen['multiple_signals'] = [winner.model, winner.policy]
    return chosen


def differences(data):
    only = data[data.alert_type.isin(['only_hit', 'false_alert'])]
    results = []
    for name in [*FEATURES, 'trained_guard']:
        groups = []
        for item, part in only.groupby('item'):
            part = part.dropna(subset=[name])
            target = part.alert_type.eq('only_hit')
            if target.nunique() == 2:
                groups.append((roc_auc_score(target, part[name]), target.sum() * (~target).sum()))
        singles, false = [only.loc[only.alert_type.eq(label), name].dropna() for label in ('only_hit', 'false_alert')]
        results.append(dict(feature=name, only_n=len(singles), false_n=len(false),
                            only_median=singles.median(), false_median=false.median(),
                            only_p25=singles.quantile(.25), only_p75=singles.quantile(.75),
                            false_p25=false.quantile(.25), false_p75=false.quantile(.75),
                            within_crop_auc=np.average([g[0] for g in groups], weights=[g[1] for g in groups])))
    return pd.DataFrame(results)


@threadpool_limits.wrap(limits=2)
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('out', type=Path)
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    previous = c.ROOT / 'model_results/window_selective_warnings_v02'
    files = [a.data, previous / 'oof_gate_scores.csv', previous / 'test_alerts.csv',
             *(WINDOW / f'{phase}_scores.csv' for phase in ('oof', 'test')),
             *(HORIZONS / f'horizon_{phase}_predictions.csv' for phase in ('oof', 'test'))]
    hashes = {str(path): c.sha(path) for path in files}
    c.writejson(a.out / 'protocol.json', dict(source_sha256=hashes, script_sha256=c.sha(Path(__file__)),
        rule='Filter the original repeat policy only. Choose rules on the past without losing its original TabPFN episodes.',
        sources=COMPONENTS, consensus=CONSENSUS, scope=('item', 'pooled'), coverage=('episode', 'first'), margins=MARGINS,
        limited_rollout_max_share=.10))
    prices = trading_features(a.data)
    history = aligned(previous, prices, False)
    earlier = prepare(history)
    development, past_cutoffs, _ = replay(earlier)
    summary = paired_totals(development)
    choices = freeze(summary, development)
    c.writejson(a.out / 'frozen_selection.json', choices)
    summary.to_csv(a.out / 'past_summary.csv', index=False)
    development.to_csv(a.out / 'past_per_crop_quarter.csv', index=False)
    past_cutoffs.to_csv(a.out / 'past_thresholds.csv', index=False)
    differences(earlier[earlier.fold.ne(earlier.fold.min())]).to_csv(a.out / 'past_alert_differences.csv', index=False)

    future = test_features(history, earlier, aligned(previous, prices, True))
    per_item, cutoffs, flags = replay(earlier, future, {REFERENCE, EXPLORATORY, *(tuple(x) for x in choices.values())})
    test = paired_totals(per_item)
    if not test.n.eq(476).all() or test[test.model.eq('repeat')][['detected', 'runs', 'fp']].iloc[0].tolist() != [36, 40, 78]:
        raise ValueError('Locked reference results changed')
    if future.alert_type.eq('only_hit').sum() != 22 or future.alert_type.eq('false_alert').sum() != 78:
        raise ValueError('The direct comparison is not exactly 22 only-hit alerts and 78 false alerts')
    if hashes != {str(path): c.sha(path) for path in files}:
        raise ValueError('An input changed during replay')
    observed = future[future.alert_type.ne('none')]
    observed[['item', DATE, 'alert_type', 'run', *FEATURES, 'trained_guard']].to_csv(a.out / 'test_alert_rows.csv', index=False)
    observed.groupby(['item', 'alert_type']).size().unstack(fill_value=0).to_csv(a.out / 'test_alert_counts_by_crop.csv')
    differences(future).to_csv(a.out / 'test_alert_differences.csv', index=False)
    test.to_csv(a.out / 'test_summary.csv', index=False)
    per_item.to_csv(a.out / 'test_per_crop.csv', index=False)
    cutoffs.to_csv(a.out / 'test_thresholds.csv', index=False)
    flags.to_csv(a.out / 'test_selected_alerts.csv', index=False)
    timing(flags).to_csv(a.out / 'test_selected_timing.csv', index=False)
    for label, key in choices.items():
        arow, brow = [frame.set_index(['model', 'policy']).loc[tuple(key)] for frame in (summary, test)]
        print(label, key, 'past', arow.detected, arow.fp, 'trial', brow.detected, brow.fp, flush=True)


if __name__ == '__main__':
    main()
