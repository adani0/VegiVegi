"""Freeze a peak-based alert filter on earlier folds, then replay exactly that filter."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

import core as c
import window_episode_alerts as window
from window_alert_evidence import TEST_START
from window_horizon_confirmation import WINDOW
from window_tabpfn_policy_search import suppress_repeats
from weekly_variant_screen import DATE, PRICE


PREVIOUS = c.ROOT / 'model_results/window_selective_warnings_v02'
PAST = PREVIOUS / 'oof_gate_scores.csv'
MODEL_KEY = window.KEY + ['fold']
CROP_DATE = ['item', DATE]
TARGET = 1.20
RANK_SIGNALS = {
    'peak5': '직전 5일 최고가 대비 하락폭',
    'peak10': '직전 10일 최고가 대비 하락폭',
    'peak21': '직전 21일 최고가 대비 하락폭',
    'two_high14': '직전 14일 두 번째로 높은 거래가격 대비 하락폭',
    'upper_band14': '직전 14일 가격의 85분위 대비 하락폭',
    'upper_band28': '직전 28일 가격의 85분위 대비 하락폭',
    'recent_weighted14': '가까운 날짜의 고점을 더 크게 반영한 하락폭',
    'vol_scaled10': '최근 10일 고점 대비 하락폭을 최근 가격 변동성으로 나눈 값',
    'multi_peak': '직전 5·10·21일 고점 대비 하락폭을 합친 점수',
    'band_and_day': '직전 14·28일 가격 상단과 전 거래일 대비 하락폭을 합친 점수',
}
PADDING = (.025, .05, .10)
PEAK_EXCESS = (.05, .10, .15)
NO_FILTER = dict(signal='repeat', scope='none', padding=0., max_excess=None)


def price_features(path, historical):
    raw = pd.read_csv(path, usecols=CROP_DATE + [PRICE], parse_dates=[DATE])
    if historical:
        raw = raw[raw[DATE].lt(TEST_START)]
    if raw.duplicated(CROP_DATE).any() or not raw[PRICE].gt(0).all():
        raise ValueError('Invalid trading prices')
    features = []
    for _, crop in raw.groupby('item'):
        crop = crop.sort_values(DATE).set_index(DATE, drop=False).copy()
        price = np.log(crop[PRICE])
        roll14 = price.rolling('14D', closed='left', min_periods=3)
        roll28 = price.rolling('28D', closed='left', min_periods=5)
        for days in (5, 10, 21):
            crop[f'peak{days}'] = price.rolling(f'{days}D', closed='left', min_periods=2).max() - price
        crop['two_high14'] = roll14.apply(lambda values: np.partition(values, -2)[-2], raw=True) - price
        crop['upper_band14'] = roll14.quantile(.85) - price
        crop['upper_band28'] = roll28.quantile(.85) - price
        day = (price.index - price.index[0]).days
        weighted = price + .0025 * day
        crop['recent_weighted14'] = weighted.rolling('14D', closed='left', min_periods=3).max() - weighted
        vol = price.diff().rolling('14D', closed='left', min_periods=3).std()
        crop['vol_scaled10'] = crop.peak10 / np.sqrt(vol ** 2 + .02 ** 2)
        crop['one_day'] = price.shift() - price
        crop['next_target_vs_peak10'] = TARGET * np.exp(-crop.peak10) - 1
        features.append(crop.drop(columns=PRICE))
    return pd.concat(features, ignore_index=True)


def history_rows(prices):
    state = pd.read_csv(PAST, usecols=MODEL_KEY + ['tab_alarm'], parse_dates=[DATE, 'future_date'])
    scores = pd.read_csv(WINDOW / 'oof_scores.csv', usecols=MODEL_KEY + ['observation_index', 'base_tabpfn', 'max_resolved_training_date'],
                         parse_dates=[DATE, 'future_date', 'max_resolved_training_date'])
    if not scores.max_resolved_training_date.lt(scores[DATE]).all() or not state.future_date.lt(TEST_START).all():
        raise ValueError('A historical sample is outside its allowed date range')
    matched = state.merge(scores, on=MODEL_KEY, validate='one_to_one').merge(prices, on=CROP_DATE, validate='one_to_one')
    if len(matched) != len(state):
        raise ValueError('The historical comparison dates changed')
    blocks = []
    for _, part in matched.groupby(['item', 'fold']):
        part = part.sort_values(DATE).copy()
        part['repeat_alarm'] = suppress_repeats(part, part.tab_alarm.to_numpy(dtype=bool), 2, .75)
        blocks.append(part)
    return pd.concat(blocks, ignore_index=True).sort_values(['item', DATE])


def score_ranks(rows, reference):
    blocks = []
    columns = [name for name in RANK_SIGNALS if name in rows] + ['one_day']
    for item, part in rows.groupby('item'):
        part = part.copy()
        known = reference[reference.item.eq(item)]
        for name in columns:
            sample = np.sort(known[name].dropna().to_numpy())
            values = part[name].to_numpy()
            lo = np.searchsorted(sample, values, side='left')
            hi = np.searchsorted(sample, values, side='right')
            part['rank_' + name] = np.where(np.isfinite(values), (1 + .5 * (lo + hi)) / (len(sample) + 2), np.nan)
        part['rank_multi_peak'] = part[['rank_peak5', 'rank_peak10', 'rank_peak21']].mean(axis=1, skipna=False)
        part['rank_band_and_day'] = part[['rank_upper_band14', 'rank_upper_band28', 'rank_one_day']].mean(axis=1, skipna=False)
        blocks.append(part)
    return pd.concat(blocks).sort_values(['item', DATE])


def specifications():
    gates = [dict(signal=sig, scope=scope, padding=padding, max_excess=None)
             for sig, scope, padding in product(RANK_SIGNALS, ('pooled', 'item'), PADDING)]
    gates += [dict(signal=sig, scope='pooled', padding=.05, max_excess=gap)
              for sig, gap in product(('multi_peak', 'upper_band14', 'recent_weighted14'), PEAK_EXCESS)]
    gates += [dict(signal='absolute_only', scope='none', padding=0., max_excess=gap) for gap in PEAK_EXCESS]
    return [NO_FILTER, *gates]


def first_hit_rows(rows):
    if rows.empty:
        return rows
    picked = []
    for _, part in rows.groupby(['item', 'fold']):
        run = window.episodes(part)
        positive_emissions = part.loc[part.repeat_alarm & (run >= 0)].assign(run=run[part.repeat_alarm & (run >= 0)])
        picked.append(positive_emissions.drop_duplicates('run'))
    return pd.concat(picked)


def calibrate(prior, rule, items):
    if rule['scope'] == 'none':
        return {item: None for item in items}
    field = 'rank_' + rule['signal']
    result = {}
    for item in items:
        values = prior[field] if rule['scope'] == 'pooled' else prior.loc[prior.item.eq(item), field]
        result[item] = float(values.min() - rule['padding']) if values.notna().sum() >= 4 else None
    return result


def decide(part, rule, limit):
    keep = part.repeat_alarm.to_numpy(dtype=bool)
    if limit is not None:
        score = part['rank_' + rule['signal']]
        suppressed = score.lt(limit).to_numpy()
    else:
        suppressed = np.full(len(part), rule['signal'] == 'absolute_only')
    if rule['max_excess'] is not None:
        suppressed &= part.next_target_vs_peak10.gt(rule['max_excess']).to_numpy()
    return keep & ~suppressed


def metrics(part, issued):
    run = window.episodes(part)
    original, repeat = part.tab_alarm.to_numpy(dtype=bool), part.repeat_alarm.to_numpy(dtype=bool)
    if (issued & ~repeat).any():
        raise ValueError('A peak filter added an alert')
    caught = window.covered(issued, run)
    base = window.covered(original, run)
    first = np.flatnonzero(repeat & (run >= 0))
    first = first[np.unique(run[first], return_index=True)[1]]
    singleton = [key for key in base if (original & (run == key)).sum() == 1]
    return dict(n=len(part), runs=len(set(run) - {-1}), detected=len(caught), lost=len(base - caught),
                first_lost=int((~issued[first]).sum()), singleton_retained=len(set(singleton) & caught),
                fp=int((issued & (run < 0)).sum()), tp=int((issued & (run >= 0)).sum()))


def history_digest(raw):
    return {str(path): c.sha(path) for path in (raw, PAST, WINDOW / 'oof_scores.csv')}


def freeze(raw, out):
    out.mkdir(parents=True, exist_ok=False)
    history = history_rows(price_features(raw, historical=True))
    folds = sorted(history.fold.unique())
    history_scores = []
    performance = []
    rules = specifications()
    for fold in folds[1:]:
        now = history[history.fold.eq(fold)]
        before = history[history.future_date.lt(fold)]
        current = score_ranks(now, before)
        known = pd.concat(history_scores) if history_scores else current.iloc[:0]
        first = first_hit_rows(known[known.future_date.lt(fold)])
        for idx, rule in enumerate(rules):
            thresholds = calibrate(first, rule, c.ITEMS)
            for item, crop in current.groupby('item'):
                performance.append(dict(rule=idx, item=item, fold=fold,
                                        **metrics(crop, decide(crop, rule, thresholds[item]))))
        history_scores.append(current)

    detail = pd.DataFrame(performance)
    columns = ['n', 'runs', 'detected', 'lost', 'first_lost', 'singleton_retained', 'fp', 'tp']
    totals = detail.groupby('rule', as_index=False)[columns].sum()
    baseline = totals.loc[totals.rule.eq(0)].iloc[0]
    if (baseline.detected, baseline.fp, baseline.lost) != (62, 208, 0):
        raise ValueError('The past four-fold baseline did not reproduce')
    summary = pd.concat([totals, pd.DataFrame(rules)], axis=1)
    eligible = totals[totals.lost.eq(0) & totals.first_lost.eq(0)]
    picked = int(eligible.sort_values(['fp', 'rule']).iloc[0].rule)
    selected = rules[picked]
    calibrated = calibrate(first_hit_rows(pd.concat(history_scores)), selected, c.ITEMS)
    payload = dict(schema=1, validation_folds=folds[1:], n_candidates=len(rules) - 1,
                   qualification='Keep original episodes and first successful repeat alerts in all past folds, then minimize false alerts.',
                   n_eligible=int(eligible.rule.ne(0).sum()), rule_id=picked, rule=selected, thresholds=calibrated,
                   historical=totals.loc[totals.rule.eq(picked)].iloc[0].to_dict(),
                   baseline_history=baseline.to_dict(), history_sha256=history_digest(raw),
                   script_sha256=c.sha(Path(__file__)))
    c.writejson(out / 'frozen_policy.json', payload)
    summary.to_csv(out / 'historical_summary.csv', index=False)
    detail.to_csv(out / 'historical_per_crop_fold.csv', index=False)
    print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)


def replay(raw, out):
    policy_file = out / 'frozen_policy.json'
    policy = json.loads(policy_file.read_text(encoding='utf-8'))
    frozen_hash = c.sha(policy_file)
    if policy['history_sha256'] != history_digest(raw) or policy['script_sha256'] != c.sha(Path(__file__)):
        raise ValueError('The frozen policy requires exactly the original code and inputs')
    blind_cols = CROP_DATE + ['model', 'alert']
    test_file = PREVIOUS / 'test_alerts.csv'
    flags = pd.read_csv(test_file, usecols=blind_cols, parse_dates=[DATE])
    flags = flags[flags.model.eq('previous_repeat')].drop(columns='model').rename(columns={'alert': 'repeat_alarm'})
    prices = price_features(raw, historical=False)
    historical = history_rows(prices[prices[DATE].lt(TEST_START)])
    test = flags.merge(prices, on=CROP_DATE, validate='one_to_one')
    if len(test) != 476:
        raise ValueError('Unexpected comparison sample')
    scored = score_ranks(test, historical[historical.future_date.lt(TEST_START)])
    blind = []
    for item, part in scored.groupby('item'):
        issued = decide(part, policy['rule'], policy['thresholds'][item])
        blind.append(part[CROP_DATE + ['repeat_alarm']].assign(issued=issued))
    actions = pd.concat(blind).sort_values(CROP_DATE)
    actions.to_csv(out / 'frozen_test_actions.csv', index=False)

    outcome_cols = window.KEY + ['model', 'tab_alert']
    outcomes = pd.read_csv(test_file, usecols=outcome_cols, parse_dates=[DATE, 'future_date'])
    outcomes = outcomes[outcomes.model.eq('TabPFN')].drop(columns='model').rename(columns={'tab_alert': 'tab_alarm'})
    positions = pd.read_csv(WINDOW / 'test_scores.csv', usecols=CROP_DATE + ['observation_index'], parse_dates=[DATE])
    matched = actions.merge(outcomes, on=CROP_DATE, validate='one_to_one').merge(positions, on=CROP_DATE, validate='one_to_one')
    matched = matched.assign(fold='test').sort_values(CROP_DATE)
    if len(matched) != len(actions) or c.sha(policy_file) != frozen_hash:
        raise ValueError('The frozen policy or test sample changed')
    results = []
    for item, part in matched.groupby('item'):
        for col in ('repeat_alarm', 'issued'):
            results.append(dict(item=item, method=col, **metrics(part, part[col].to_numpy(dtype=bool))))
    per_item = pd.DataFrame(results)
    totals = per_item.groupby('method').sum(numeric_only=True)
    if totals.loc['repeat_alarm', ['n', 'runs', 'detected', 'fp', 'singleton_retained']].tolist() != [476, 40, 36, 78, 22]:
        raise ValueError('The original test baseline did not reproduce')
    per_item.to_csv(out / 'frozen_test_per_crop.csv', index=False)
    totals.to_csv(out / 'frozen_test_summary.csv')
    matched.loc[matched.repeat_alarm & ~matched.issued].to_csv(out / 'frozen_test_suppressed.csv', index=False)
    print(totals.to_string(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('freeze', 'replay'))
    parser.add_argument('raw', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    if args.stage == 'freeze':
        freeze(args.raw, args.out)
    else:
        replay(args.raw, args.out)


if __name__ == '__main__':
    main()
