"""Pair otherwise identical 5–9 day models with and without the prior-high hurdle."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

import core as c
import window_episode_alerts as window
import window_peak_frozen as peak


DATE = window.DATE
START = peak.TEST_START
PRICE = peak.PRICE
REQUIRED = 'required_rise_above_high14'
FEATURES = ['prior_high14', REQUIRED, 'origin_regime']
REGIMES = ('rebound_sufficient', 'breakout_required')
MODELS = {'hgb': ('base_hgb', 'plus_required_hgb'), 'tabpfn': ('base_tabpfn', 'plus_required_tabpfn')}
SOURCE = peak.WINDOW


def price_reference(data):
    raw = pd.read_csv(data, parse_dates=[DATE]).sort_values(['item', DATE])
    result = []
    for _, crop in raw.groupby('item'):
        frame = crop.set_index(DATE).copy()
        frame['prior_high14'] = frame[PRICE].rolling('14D', closed='left', min_periods=1).max()
        target = peak.TARGET * frame[PRICE]
        frame[REQUIRED] = target / frame.prior_high14 - 1.
        frame['origin_regime'] = np.where(target.le(frame.prior_high14), REGIMES[0], REGIMES[1])
        frame.loc[frame.prior_high14.isna(), 'origin_regime'] = None
        result.append(frame.reset_index()[['item', DATE, *FEATURES]])
    return pd.concat(result, ignore_index=True)


def source_scores():
    names = window.KEY + ['fold', 'observation_index', 'max_resolved_training_date', 'base_hgb', 'base_tabpfn']
    frames = [pd.read_csv(SOURCE / f'{phase}_scores.csv', usecols=names, float_precision='round_trip',
                          parse_dates=[DATE, 'future_date', 'max_resolved_training_date']) for phase in ('oof', 'test')]
    if not all(frame.max_resolved_training_date.lt(frame[DATE]).all() for frame in frames):
        raise ValueError('An archived training target crosses its forecast date')
    if not frames[0].future_date.lt(START).all() or len(frames[1]) != 476:
        raise ValueError('The archived time split or sample changed')
    return pd.concat(frames, ignore_index=True)


def work_units(data, observations):
    reference = price_reference(data)
    for item, (panel, bundles) in window.load_crops(data).items():
        frame = panel.merge(reference, on=['item', DATE], validate='one_to_one').sort_values(DATE).reset_index(drop=True)
        archived = observations[observations.item.eq(item)]
        for fold, part in archived.groupby('fold', sort=True):
            split = START if fold == 'test' else fold
            train = frame[frame.all_resolved.lt(split)]
            issue_dates = part.sort_values(DATE)[DATE]
            valid = frame.set_index(DATE, drop=False).loc[issue_dates].reset_index(drop=True)
            matched = part.sort_values(DATE).reset_index(drop=True)
            pd.testing.assert_frame_equal(valid[window.KEY], matched[window.KEY], check_dtype=False)
            if train.all_resolved.max() != matched.max_resolved_training_date.iloc[0] or not train.all_resolved.lt(valid[DATE].min()).all():
                raise ValueError('The model training sample differs from the archived split')
            if valid[REQUIRED].isna().any() or REQUIRED in bundles['original']:
                raise ValueError('The prior-high field is missing or already present in the original model')
            yield (item, fold, train, valid, bundles['original'], matched)


def hgb_unit(unit):
    item, fold, train, valid, cols, old = unit
    original = c.predict(train, valid, cols, 'HistGradientBoosting')
    np.testing.assert_allclose(original, old.base_hgb, atol=1e-10, rtol=1e-10)
    new = c.predict(train, valid, [*cols, REQUIRED], 'HistGradientBoosting')
    return old.assign(plus_required_hgb=new, **{name: valid[name].to_numpy() for name in FEATURES})


def tabpfn_crop(units, checkpoint):
    import torch
    from tabpfn import TabPFNClassifier

    torch.set_num_threads(2)
    def score(train, valid, cols):
        estimator = make_pipeline(SimpleImputer(strategy='median'), TabPFNClassifier(n_estimators=2, device='cpu',
                                  n_jobs=2, random_state=c.SEED, fit_mode='fit_preprocessors', model_path=checkpoint))
        return estimator.fit(train[cols], train.spike_label.astype(int)).predict_proba(valid[cols])[:, 1]

    calculated = []
    for item, fold, train, valid, cols, old in units:
        if fold == 'test':
            base = score(train, valid, cols)
            np.testing.assert_allclose(base, old.base_tabpfn, rtol=0, atol=2e-5)
        new = score(train, valid, [*cols, REQUIRED])
        calculated.append(old.assign(plus_required_tabpfn=new, **{name: valid[name].to_numpy() for name in FEATURES}))
        print(f'TabPFN {item} {fold}: {len(valid)} paired dates', flush=True)
    return pd.concat(calculated, ignore_index=True)


def fit_candidates(observations, data, checkpoint, out, workers):
    units = list(work_units(data, observations))
    hgb = pd.concat([hgb_unit(unit) for unit in units], ignore_index=True)
    hgb.to_csv(out / 'hgb_scores.csv', index=False)
    evaluate(hgb, 'hgb', out)
    print('Completed matched HGB check', flush=True)
    crop_units = [[unit for unit in units if unit[0] == item] for item in c.ITEMS]
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context('spawn')) as pool:
        completed = [pool.submit(tabpfn_crop, crop, checkpoint) for crop in crop_units]
        results = [job.result() for job in as_completed(completed)]
    result = pd.concat(results, ignore_index=True).sort_values(['item', DATE])
    result.to_csv(out / 'tabpfn_scores.csv', index=False)
    evaluate(result, 'tabpfn', out)


def alerts(history, current, columns):
    groups = window.episodes(history)
    threshold = window.threshold(history, *window.REFERENCE, groups, 0)
    reference_groups = len(window.covered(window.notifications(history, window.REFERENCE[0], threshold, 0)[0], groups))
    # Each arm uses the same historical calibration objective and one-observation pause.
    limits = {column: window.threshold(history, column, 'keep_all_pause1', groups, reference_groups) for column in columns}
    signals = {column: window.notifications(current, column, limit, 1)[0] for column, limit in limits.items()}
    return signals, limits, reference_groups


def leading_rows(rows, run_id):
    episode_rows = []
    for run in sorted(set(run_id) - {-1}):
        part = rows.loc[run_id == run]
        old = part[part.alert_base]
        new = part[part.alert_required]
        a = old[DATE].min()
        b = new[DATE].min()
        transition = int(part.origin_regime.nunique()) > 1
        if pd.isna(a) and pd.isna(b):
            change = 'neither'
        elif pd.isna(a):
            change = 'newly_detected'
        elif pd.isna(b):
            change = 'lost'
        else:
            change = 'same' if a == b else ('earlier' if b < a else 'later')
        episode_rows.append(dict(item=part.item.iloc[0], fold=part.fold.iloc[0], run_id=run, positive_origins=len(part),
                                 episode_start=part[DATE].min(), episode_end=part[DATE].max(), start_regime=part.origin_regime.iloc[0],
                                 changes_regime=transition, base_first=a, required_first=b, change=change,
                                 delay_days=(b-a).days if pd.notna(a) and pd.notna(b) else np.nan))
    return episode_rows


def operating_points(data, model):
    thresholds, decisions, episodes = [], [], []
    columns = MODELS[model]
    for item, frame in data.groupby('item'):
        old = frame[frame.fold.ne('test')].sort_values(DATE)
        folds = [*sorted(old.fold.unique())[1:], 'test']
        for fold in folds:
            split = START if fold == 'test' else fold
            fit = old[old.future_date.lt(split)]
            valid = frame[frame.fold.eq(fold)].sort_values(DATE).copy()
            if fit.future_date.max() >= valid[DATE].min():
                raise ValueError('A calibration outcome crosses the evaluation date')
            masks, limits, count = alerts(fit, valid, columns)
            valid['alert_base'], valid['alert_required'] = (masks[name] for name in columns)
            run_id = window.episodes(valid)
            valid['run_id'] = run_id
            for name in columns:
                thresholds.append(dict(item=item, fold=fold, score=name, threshold=limits[name], historical_reference_episodes=count))
            decisions.append(valid)
            episodes.extend(leading_rows(valid, run_id))
    return pd.DataFrame(thresholds), pd.concat(decisions, ignore_index=True), pd.DataFrame(episodes)


def sum_points(rows, pairs, model):
    period = []
    choices = ('all', *REGIMES)
    for phase, panel, episodes in [('past_forward', rows[rows.fold.ne('test')], pairs[pairs.fold.ne('test')]),
                                   ('test', rows[rows.fold.eq('test')], pairs[pairs.fold.eq('test')])]:
        for regime in choices:
            dates = panel if regime == 'all' else panel[panel.origin_regime.eq(regime)]
            runs = episodes if regime == 'all' else episodes[episodes.start_regime.eq(regime)]
            counts = runs.change.value_counts()
            a = counts.get('same', 0) + counts.get('earlier', 0) + counts.get('later', 0)
            result = dict(model=model, phase=phase, regime=regime, n=len(dates), positives=int(dates.spike_label.sum()),
                          episodes=len(runs), mixed_regime_episodes=int(runs.changes_regime.sum()),
                          episode_base=a + counts.get('lost', 0), episode_required=a + counts.get('newly_detected', 0),
                          same=counts.get('same', 0), earlier=counts.get('earlier', 0), later=counts.get('later', 0),
                          newly_detected=counts.get('newly_detected', 0), lost=counts.get('lost', 0),
                          median_first_date_delta=runs.delay_days.median() if a else np.nan)
            for method, score in zip(('base', 'required'), MODELS[model], strict=True):
                mask = dates['alert_' + method]
                result[f'tp_{method}'] = int((mask & dates.spike_label.eq(1)).sum())
                result[f'fp_{method}'] = int((mask & dates.spike_label.eq(0)).sum())
                per_crop = [average_precision_score(group.spike_label, group[score]) for _, group in dates.groupby('item')
                            if group.spike_label.nunique() == 2]
                result[f'ap_macro_{method}'] = float(np.mean(per_crop)) if per_crop else np.nan
                result['crops_with_both_classes'] = len(per_crop)
            period.append(result)
    return pd.DataFrame(period)


def evaluate(scores, model, out):
    thresholds, rows, episodes = operating_points(scores, model)
    summary = sum_points(rows, episodes, model)
    test = summary[summary.phase.eq('test') & summary.regime.eq('all')].iloc[0]
    if (test.n, test.positives, test.episodes) != (476, 137, 40):
        raise ValueError('The original test labels or episode grouping changed')
    if model == 'tabpfn' and (test.episode_base, test.fp_base, test.tp_base) != (36, 92, 61):
        raise ValueError('The original TabPFN reference decisions did not reproduce')
    thresholds.to_csv(out / f'{model}_thresholds.csv', index=False)
    rows.to_csv(out / f'{model}_alerts.csv', index=False)
    episodes.to_csv(out / f'{model}_episode_first_alerts.csv', index=False)
    summary.to_csv(out / f'{model}_summary.csv', index=False)
    print(summary.to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    archived = json.loads((SOURCE / 'protocol.json').read_text(encoding='utf-8'))['inputs_sha256']
    if c.sha(args.data) != next(v for k, v in archived.items() if k.endswith('/at_daily.csv')) or \
            c.sha(args.checkpoint) != next(v for k, v in archived.items() if k.endswith('.ckpt')):
        raise ValueError('The original dataset or checkpoint does not match')
    args.out.mkdir(parents=True, exist_ok=False)
    c.writejson(args.out / 'protocol.json', dict(horizon_days=[5, 9], increase=.20, model_primary='TabPFN',
        robustness_model='HistGradientBoosting', added_feature='1.2 * close / max(close in previous 14 calendar days, excluding issue date) - 1',
        alarm_policy='Each arm calibrates from previously resolved OOF labels to the same HGB reference episode count; one-observation pause.',
        episodes='Runs of positive issue dates within each crop and fold. Regime assigned at first positive issue date, before inspecting approvals.',
        false_alarms='Regime on the individual issue date. Report AP macro over crops with both classes in the applicable stratum.',
        scope='Same earlier folds and reused 2026-07-01 to 2026-11-16 sample. The holdout remains paused.',
        inputs={str(p):c.sha(p) for p in (args.data, args.checkpoint, SOURCE/'oof_scores.csv', SOURCE/'test_scores.csv')},
        script_sha256=c.sha(Path(__file__))))
    with threadpool_limits(limits=2):
        fit_candidates(source_scores(), args.data, args.checkpoint, args.out, args.workers)


if __name__ == '__main__':
    main()
