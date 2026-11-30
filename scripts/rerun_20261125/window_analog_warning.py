"""Test warning from non-overlapping historical analogues under low alarm budgets."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import window_episode_alerts as event
from window_episode_objectives import calibrate


c = event.c
DATE, KEY = event.DATE, event.KEY
PRICE = event.screen.PRICE
PUBLIC = event.screen.w.public
RESULTS = c.ROOT / 'model_results'
PRIOR = RESULTS / 'window_episode_objectives_v01'
FROZEN = RESULTS / 'window_cabbage_two_model_sensitivity_v01/first_alerts_by_episode.csv'
MODES = {'price': ('price',), 'volume': ('price', 'volume'), 'season': ('price', 'volume', 'season')}
COUNTS = (5, 10)
BUDGETS = (.10, .15, .20)
PRIMARY = .15
BASELINES = ('tabpfn_replay', 'hgb_early_episode')
VARIANTS = {f'{recipe}_{k}_separate': (recipe, k, True) for recipe in MODES for k in COUNTS}
VARIANTS['volume_10_overlap'] = ('volume', 10, False)
VARIANTS['volume_10_near'] = ('volume', 10, True)
METHODS = (*BASELINES, *VARIANTS)


def trajectories(raw):
    data = raw.sort_values(DATE).set_index(DATE).copy()
    price = np.log(data[PRICE])
    volume = np.log(data['거래물량_kg'])
    normal = volume.rolling(14).median()
    angle = 2 * np.pi * (data.index.dayofyear - 1) / 365.25
    frame = pd.DataFrame({'footprint_start': data.index.to_series().shift(13)}, index=data.index)
    for lag in range(1, 8):
        frame[f'price_{lag}'] = price.shift(lag) - price
    for lag in range(0, 8):
        frame[f'volume_{lag}'] = volume.shift(lag) - normal
    frame['season_sin'], frame['season_cos'] = np.sin(angle), np.cos(angle)
    return frame


def scaled_distances(features, train, valid, recipe):
    blocks = []
    for group in MODES[recipe]:
        columns = [name for name in features if name.startswith(f'{group}_')]
        train_x, valid_x = features.loc[train[DATE], columns].to_numpy(), features.loc[valid[DATE], columns].to_numpy()
        q25, q75 = np.quantile(train_x, [.25, .75], axis=0)
        scaler = np.maximum(q75 - q25, 1e-8)
        if group == 'season':
            scaler[:] = 2
        delta = ((valid_x[:, None, :] - train_x[None, :, :]) / scaler).clip(-6, 6)
        blocks.append(np.mean(delta ** 2, axis=-1))
    return np.sqrt(np.mean(blocks, axis=0))


def find_analogues(distances, begin, end, k, separate):
    found = []
    for index in np.argsort(distances, kind='stable'):
        if separate and any(begin[index] <= end[other] and begin[other] <= end[index] for other in found):
            continue
        found.append(index)
        if len(found) == k:
            break
    return np.asarray(found, dtype=int)


def score_periods(raw, crops, stage):
    baseline = pd.read_csv(PRIOR / f'{stage}_scores.csv', parse_dates=[DATE, 'future_date'], float_precision='round_trip')
    periods = PUBLIC.VALIDATION if stage == 'past' else [(PUBLIC.TEST_START, None)]
    rows, neighbours = [], []
    for item, (panel, _) in crops.items():
        states = trajectories(raw[raw.item.eq(item)])
        for start, end in periods:
            fold = start if end else 'test'
            train = panel[panel.all_resolved.lt(start)].sort_values(DATE)
            train = train[train[DATE].isin(states.dropna().index)]
            reference = baseline[baseline.item.eq(item) & baseline.fold.eq(fold)].sort_values(DATE)
            valid = panel.merge(reference[KEY], on=KEY, validate='one_to_one').sort_values(DATE)
            pd.testing.assert_frame_equal(reference[KEY].reset_index(drop=True), valid[KEY].reset_index(drop=True), check_dtype=False)
            if train.empty or train.all_resolved.max() >= valid[DATE].min():
                raise ValueError('Analogue search must exclude unresolved outcomes')
            begin = states.loc[train[DATE], 'footprint_start'].to_numpy()
            finish = train.all_resolved.to_numpy()
            labels = train.spike_label.to_numpy(dtype=int)
            old_dates = train[DATE].dt.strftime('%Y-%m-%d').to_numpy()
            fields = KEY + ['observation_index', 'fold', *BASELINES]
            sample = reference[fields].copy()
            distances = {name: scaled_distances(states, train, valid, name) for name in MODES}
            for method, (recipe, k, separate) in VARIANTS.items():
                if method == 'volume_10_near':
                    continue
                scores, proximity = [], []
                for origin, d in zip(valid[DATE], distances[recipe], strict=True):
                    found = find_analogues(d, begin, finish, k, separate)
                    radius = float(d[found[-1]]) if len(found) else np.inf
                    support = int(labels[found].sum())
                    score = ((support + .5) / (k + 1) + .001 / (1. + radius)) if len(found) == k else -1.
                    neighbours.append(dict(item=item, fold=fold, method=method, origin=origin, support=support,
                         cases=len(found), radius=radius, dates='|'.join(old_dates[found]), labels='|'.join(map(str, labels[found]))))
                    scores.append(score)
                    proximity.append(radius)
                sample[method] = scores
                if method == 'volume_10_separate':
                    sample['volume_10_radius'] = proximity
            if not np.isfinite(sample[list(BASELINES)]).all().all():
                raise ValueError('The archived reference has missing scores')
            rows.append(sample)
    return pd.concat(rows, ignore_index=True), pd.DataFrame(neighbours)


def add_selection(known, valid):
    eligible = known[known.volume_10_separate.ge(0)].volume_10_radius
    radius = float(eligible.quantile(.75)) if not eligible.empty else 0.
    for rows in (known, valid):
        rows['volume_10_near'] = rows.volume_10_separate.where(rows.volume_10_radius.le(radius), -1.)
    return radius


def eligible_calibration(known, method, budget):
    minimum = 0. if method in VARIANTS else -np.inf
    return calibrate(known, method, budget, minimum_score=minimum)


def evaluation(past, valid=None):
    forecasts, cutoffs, episodes = [], [], []
    for item, history in past.groupby('item'):
        history = history.sort_values(DATE)
        folds = ['test'] if valid is not None else sorted(history.fold.unique())[1:]
        for fold in folds:
            known = (history if valid is not None else history[history.future_date.lt(fold)]).copy()
            target = (valid[valid.item.eq(item)] if valid is not None else history[history.fold.eq(fold)]).sort_values(DATE).copy()
            if known.future_date.max() >= target[DATE].min():
                raise ValueError('The warning cutoff used a result from the evaluation period')
            radius = add_selection(known, target)
            run_id = event.episodes(target)
            targets = target[KEY + ['fold']].assign(run_id=run_id)
            positives = targets[targets.spike_label.eq(1)]
            starts = positives.groupby('run_id')[DATE].min().rename('start')
            for method in METHODS:
                for budget in BUDGETS:
                    cut, cap, used = eligible_calibration(known, method, budget)
                    alert = event.notifications(target, method, cut, pause=1)[0]
                    if method in VARIANTS and (alert & target[method].lt(0).to_numpy()).any():
                        raise ValueError('A warning was emitted without the required historical support')
                    cutoffs.append(dict(item=item, fold=fold, method=method, budget=budget, cutoff=cut, cap=cap,
                                        fp_in_calibration=used, maximum_radius=radius,
                                        latest_calibration_label=known.future_date.max()))
                    forecasts.append(targets.assign(method=method, budget=budget, alert=alert, score=target[method]))
                    hits = targets[alert & (run_id >= 0)].groupby('run_id')[DATE].min().rename('first_alert')
                    episodes.append(starts.to_frame().join(hits).reset_index().assign(item=item, fold=fold, method=method, budget=budget))
    return pd.concat(forecasts, ignore_index=True), pd.concat(episodes, ignore_index=True), pd.DataFrame(cutoffs)


def summarize(forecasts, episodes):
    forecasts = forecasts.assign(fp=forecasts.alert & forecasts.spike_label.eq(0),
        tp=forecasts.alert & forecasts.spike_label.eq(1), unsupported=forecasts.score.lt(0))
    episodes = episodes.assign(detected=episodes.first_alert.notna(), first_day=episodes.first_alert.eq(episodes.start))
    results = forecasts.groupby(['method', 'budget']).agg(n=('alert', 'size'), fp=('fp', 'sum'), tp=('tp', 'sum'),
        unsupported=('unsupported', 'sum')).join(episodes.groupby(['method', 'budget']).agg(
        episodes=('start', 'size'), detected=('detected', 'sum'), first_day=('first_day', 'sum'))).reset_index()
    return results.assign(precision=results.tp / (results.tp + results.fp))


def reference_comparison(episodes):
    frozen = pd.read_csv(FROZEN, parse_dates=['episode_start', 'required_first'])
    fixed = frozen[frozen.method.eq('percentile_65')][['item', 'episode_start', 'required_first']]
    pairs = episodes.merge(fixed, left_on=['item', 'start'], right_on=['item', 'episode_start'], validate='many_to_one')
    if len(pairs) != len(episodes):
        raise ValueError('Event keys do not match the earlier frozen evaluation')
    return pairs.assign(lost=pairs.required_first.notna() & pairs.first_alert.isna(),
           new=pairs.required_first.isna() & pairs.first_alert.notna(), earlier=pairs.first_alert.lt(pairs.required_first),
           later=pairs.first_alert.gt(pairs.required_first))


@threadpool_limits.wrap(limits=2)
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    raw = pd.read_csv(args.data, parse_dates=[DATE])
    crops = event.load_crops(args.data)
    past, past_examples = score_periods(raw, crops, 'past')
    past_alerts, past_episodes, rules = evaluation(past)
    past_summary = summarize(past_alerts, past_episodes)
    primary = past_summary[past_summary.budget.eq(PRIMARY) & past_summary.method.isin(VARIANTS)]
    choice = primary.sort_values(['detected', 'first_day', 'fp', 'method'], ascending=[False, False, True, True]).method.iloc[0]
    frozen = []
    for item, history in past.groupby('item'):
        known = history.sort_values(DATE).copy()
        radius = add_selection(known, known.copy())
        for method in METHODS:
            for budget in BUDGETS:
                cutoff = eligible_calibration(known, method, budget)[0]
                frozen.append(dict(item=item, method=method, budget=budget, cutoff=str(cutoff), maximum_radius=radius))
    c.writejson(args.out / 'protocol_before_test.json', dict(label_days=[5, 9], label_gain=.2, budgets=BUDGETS, primary=PRIMARY,
        methods=VARIANTS, chosen_analogue_from_past=choice, selection='max coverage, max first day, min FP among analogue methods',
        raw_sha256=c.sha(args.data), frozen_rules=frozen))
    test, test_examples = score_periods(raw, crops, 'test')
    test_alerts, test_episodes, test_rules = evaluation(past, test)
    expected = pd.DataFrame(frozen).astype({'cutoff': float})
    columns = ['item', 'method', 'budget', 'cutoff', 'maximum_radius']
    pd.testing.assert_frame_equal(expected[columns], test_rules[columns], check_exact=True)
    pairs = reference_comparison(test_episodes)
    paired_summary = pairs.groupby(['method', 'budget'])[['lost', 'new', 'earlier', 'later']].sum().reset_index()
    summary = summarize(test_alerts, test_episodes).merge(paired_summary, on=['method', 'budget'], validate='one_to_one')
    for filename, frame in dict(past_summary=past_summary, past_cutoffs=rules, test_summary=summary, test_cutoffs=test_rules,
                                test_alerts=test_alerts, test_episode_comparison=pairs, past_examples=past_examples,
                                test_examples=test_examples).items():
        frame.to_csv(args.out / f'{filename}.csv', index=False)
    print(f'Past-selected analogue at budget {PRIMARY:.0%}: {choice}', flush=True)
    print(summary[summary.budget.eq(PRIMARY)].to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
