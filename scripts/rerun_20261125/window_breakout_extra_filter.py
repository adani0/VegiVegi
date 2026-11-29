"""Compare and filter supplemental alerts while protecting their historical early hits."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import core as c
import window_episode_alerts as ep
import window_required_rise_ablation as ablation
from window_breakout_on_filtered_alerts import BASE, BREAKOUT, ORIGINAL, RESULTS
from window_horizon_confirmation import HORIZONS, VOTERS
import window_peak_frozen as peak


DATE = ablation.DATE
START = ablation.START
PRICE = peak.PRICE
CROP_DATE = ['item', DATE]
PRIOR = RESULTS / 'window_breakout_on_filtered_alerts_v01'
ARCHIVE = RESULTS / 'window_episode_alerts_v01'
SCORES = RESULTS / 'window_required_rise_ablation_v01/tabpfn_scores.csv'
OVERLAY = 'budgeted_overlay'
NEW = 'screened_overlay'
VOLUME = '거래물량_kg'
ARCHIVED = ('week_catboost', 'base_hgb', 'extra_trees')
POINTS = ('point_max', 'point_mean')
MARKET = ('hurdle_support', 'ret1', 'ret3', 'ret5', 'volume_up', 'volume_down')
RAW_SCORES = ('plus_required_tabpfn', 'base_tabpfn', *ARCHIVED, *POINTS, *MARKET)
RANKED_FEATURES = (*RAW_SCORES, 'risk_increase', 'model_confirmation', 'any_confirmation', 'price_volume', 'forecast_and_price')
FIXED = (.10, .20, .30, .40)
GUARDED = (0., .05)
REFERENCE_RULE = ('off', 'off', 0.)
RULES = [REFERENCE_RULE, *product(RANKED_FEATURES, ('fixed_rank',), FIXED),
         *product(RANKED_FEATURES, ('early_floor',), GUARDED)]


def trade_inputs(path, historical):
    panel = pd.read_csv(path, usecols=CROP_DATE + [PRICE, VOLUME], parse_dates=[DATE])
    if historical:
        panel = panel[panel[DATE].lt(START)]
    blocks = []
    for item, part in panel.groupby('item'):
        part = part.sort_values(DATE).set_index(DATE)
        log_price = np.log(part[PRICE])
        volume = part[VOLUME]
        ref_volume = volume.rolling('14D', closed='left', min_periods=4).median()
        part['volume_up'] = np.log(volume.where(volume.gt(0))) - np.log(ref_volume.where(ref_volume.gt(0)))
        part['volume_down'] = -part.volume_up
        for lag in (1, 3, 5):
            part[f'ret{lag}'] = log_price.diff(lag)
        blocks.append(part.reset_index().assign(item=item))
    return pd.concat(blocks, ignore_index=True)


def archived_support(phase):
    columns = CROP_DATE + ['fold', 'max_resolved_training_date', *ARCHIVED]
    raw = pd.read_csv(ARCHIVE / f'{phase}_scores.csv', usecols=columns,
                      parse_dates=[DATE, 'max_resolved_training_date'], float_precision='round_trip')
    other = pd.read_csv(HORIZONS / f'horizon_{phase}_predictions.csv', usecols=CROP_DATE + ['fold', 'target', 'train_target_max', 'score'],
                        parse_dates=[DATE, 'train_target_max'], float_precision='round_trip')
    other = other[other.target.isin(VOTERS)]
    if not raw.max_resolved_training_date.lt(raw[DATE]).all() or not other.train_target_max.lt(other[DATE]).all():
        raise ValueError('A model trained with an outcome unavailable at issuance')
    cross = other.pivot(index=CROP_DATE + ['fold'], columns='target', values='score')
    subset = cross[list(VOTERS)]
    points = cross.assign(point_max=subset.max(axis=1, skipna=False), point_mean=subset.mean(axis=1, skipna=False))
    return raw.drop(columns='max_resolved_training_date').merge(points[list(POINTS)].reset_index(),
                on=CROP_DATE + ['fold'], validate='one_to_one')


def enrich(data, raw, phase):
    archived = archived_support(phase)
    market = trade_inputs(raw, historical=phase == 'oof')
    comparable = data.drop(columns=['base_hgb'], errors='ignore')
    rows = comparable.merge(archived, on=CROP_DATE + ['fold'], validate='one_to_one')
    rows = rows.merge(market, on=CROP_DATE, validate='one_to_one').sort_values(['item', DATE])
    rows['hurdle_support'] = -rows[ablation.REQUIRED]
    if len(rows) != len(data) or rows[list(RAW_SCORES)].isna().any().any():
        raise ValueError('Some expected forecast origins or indicators are unavailable')
    return rows


def cross_rank(rows, history):
    results = []
    for item, part in rows.groupby('item'):
        part = part.copy()
        reference = history[history.item.eq(item)]
        if reference.empty:
            raise ValueError('No complete previous score sample exists for a crop')
        for signal in RAW_SCORES:
            sample = np.sort(reference[signal].to_numpy())
            val = part[signal].to_numpy()
            lo = np.searchsorted(sample, val, side='left')
            hi = np.searchsorted(sample, val, side='right')
            part['rank_' + signal] = (1 + .5 * (lo + hi)) / (len(sample) + 2)
        part['rank_risk_increase'] = (1 + part.rank_plus_required_tabpfn - part.rank_base_tabpfn) / 2
        opinions = ['rank_base_tabpfn', 'rank_week_catboost', 'rank_base_hgb', 'rank_point_max']
        part['rank_model_confirmation'] = part[opinions].median(axis=1)
        part['rank_any_confirmation'] = part[opinions].max(axis=1)
        part['rank_price_volume'] = part[['rank_ret3', 'rank_volume_up', 'rank_hurdle_support']].mean(axis=1)
        part['rank_forecast_and_price'] = part[['rank_model_confirmation', 'rank_price_volume']].mean(axis=1)
        results.append(part)
    return pd.concat(results).sort_values(['item', DATE])


def designate_early_or_new(rows):
    marked = rows.copy()
    marked['protected'] = False
    for _, part in rows.groupby(['item', 'fold']):
        groups = ep.episodes(part)
        for run in np.unique(groups[groups >= 0]):
            days = part.loc[groups == run]
            augmented = days[days[OVERLAY]].head(1)
            if augmented.empty:
                continue
            original = days[days[BASE]][DATE].min()
            if pd.isna(original) or augmented[DATE].iloc[0] < original:
                marked.loc[augmented.index, 'protected'] = True
    return marked


def threshold(known, rule):
    signal, strategy, option = rule
    if strategy == 'off':
        return None
    if strategy == 'fixed_rank':
        return option
    sample = known.loc[known.protected, 'rank_' + signal]
    return max(0., float(sample.min() - option)) if len(sample) >= 2 else None


def flags(part, rule, limit):
    original = part[OVERLAY].to_numpy(dtype=bool)
    if limit is None:
        return original
    removable = original & ~part[BASE].to_numpy(dtype=bool)
    blocked = removable & part['rank_' + rule[0]].lt(limit).to_numpy()
    return original & ~blocked


def results(part, sent):
    runs = ep.episodes(part)
    old = part[OVERLAY].to_numpy(dtype=bool)
    lower = part[BASE].to_numpy(dtype=bool)
    if (sent & ~old).any() or (lower & ~sent).any():
        raise ValueError('Screening altered the base stream or added an alert')
    false = runs < 0
    return dict(n=len(part), episodes=len(set(runs) - {-1}),
        old_detected=len(ep.covered(old, runs)), new_detected=len(ep.covered(sent, runs)),
        same_early_candidates=int(part.protected.sum()), protected_removed=int((part.protected.to_numpy(dtype=bool) & ~sent).sum()),
        old_fp=int((old & false).sum()), new_fp=int((sent & false).sum()),
        old_tp=int((old & ~false).sum()), new_tp=int((sent & ~false).sum()))


def load_prior(phase):
    archived = pd.read_csv(PRIOR / 'alerts_by_origin.csv', parse_dates=[DATE, 'future_date'], float_precision='round_trip')
    return archived[archived.fold.eq('test') == (phase == 'test')].sort_values(['item', DATE]).reset_index(drop=True)


def historic_inputs(raw):
    reference = pd.read_csv(SCORES, parse_dates=[DATE, 'future_date', 'max_resolved_training_date'], float_precision='round_trip')
    reference = reference[reference.fold.ne('test')]
    if not reference.future_date.lt(START).all() or not reference.max_resolved_training_date.lt(reference[DATE]).all():
        raise ValueError('Past labels include evaluation outcomes')
    return enrich(reference, raw, 'oof'), enrich(load_prior('oof'), raw, 'oof')


def source_hashes(raw):
    paths = (raw, PRIOR / 'alerts_by_origin.csv', PRIOR / 'frozen_filtered_overlay.json', SCORES,
             ARCHIVE / 'oof_scores.csv', HORIZONS / 'horizon_oof_predictions.csv')
    return {str(path): c.sha(path) for path in paths}


def freeze(raw, out):
    out.mkdir(parents=True, exist_ok=False)
    norm, history = historic_inputs(raw)
    records, past_scored = [], []
    for fold in sorted(history.fold.unique()):
        block = history[history.fold.eq(fold)].copy().reset_index(drop=True)
        today = designate_early_or_new(cross_rank(block, norm[norm.future_date.lt(fold)]))
        previous = pd.concat(past_scored) if past_scored else today.iloc[:0]
        previous = previous[previous.future_date.lt(fold)]
        for i, rule in enumerate(RULES):
            limit = threshold(previous, rule)
            sent = flags(today, rule, limit)
            for _, g in today.assign(sent=sent).groupby('item'):
                row = results(g, g.sent.to_numpy(dtype=bool))
                records.append(dict(rule=i, fold=fold, item=g.item.iloc[0], cutoff=limit, **row))
        past_scored.append(today)
    detail = pd.DataFrame(records)
    totals = detail.drop(columns=['fold', 'item', 'cutoff']).groupby('rule', as_index=False).sum()
    baseline = totals.iloc[0]
    if baseline[['n', 'episodes', 'old_detected', 'old_fp', 'old_tp', 'same_early_candidates']].tolist() != [1116, 79, 64, 218, 113, 5]:
        raise ValueError('The four-fold supplemental benchmark did not reproduce')
    eligible = totals[totals.protected_removed.eq(0) & totals.new_detected.eq(totals.old_detected) & totals.new_fp.lt(baseline.old_fp)]
    chosen = eligible.sort_values(['new_fp', 'new_tp', 'rule'], ascending=[True, False, True]).iloc[0] if not eligible.empty else baseline
    rule = RULES[int(chosen.rule)]
    cutoff = threshold(pd.concat(past_scored), rule)
    c.writejson(out / 'frozen_extra_filter.json', dict(days=[5, 9], increase=.20, rule_id=int(chosen.rule), rule=rule, cutoff=cutoff,
        candidate_count=len(RULES) - 1, qualifying=len(eligible), history=chosen.to_dict(), baseline_history=baseline.to_dict(),
        selection='Use only earlier folds. Keep every protected earlier or newly gained first-alert date and all detected episodes. '
                  'Of qualifying candidates, minimize false alerts then maximize true dates. Keep the old independent-pause schedule; '
                  'suppress only already issued additional breakout alerts, with no rescheduling.',
        sources=source_hashes(raw), code=c.sha(Path(__file__))))
    totals.join(pd.DataFrame(RULES, columns=['signal', 'calibration', 'parameter'])).to_csv(out / 'past_summary.csv', index=False)
    detail.to_csv(out / 'past_per_fold.csv', index=False)
    print(f'Fixed rule {rule} with cutoff {cutoff}; {len(eligible)} historical qualifiers.', flush=True)


def compare(rows, raw, out):
    extra = rows[rows[OVERLAY] & ~rows[BASE]].copy()
    false = extra[extra.spike_label.eq(0)].assign(group='additional_false')
    early = extra[extra.protected].assign(group='earlier_first_true')
    if (len(false), len(early)) != (10, 6):
        raise ValueError('The cohorts are not the 10 additional false alerts and six earlier true alerts')
    focal = pd.concat([false, early])
    focal['ret3_pct'] = 100 * np.expm1(focal.ret3)
    focal['volume_pct'] = 100 * np.expm1(focal.volume_up)
    focal['hurdle_pct'] = 100 * focal[ablation.REQUIRED]
    daily = pd.read_csv(raw, usecols=CROP_DATE + [PRICE], parse_dates=[DATE])
    outcome = []
    for item, part in focal.groupby('item'):
        prices = daily[daily.item.eq(item)].set_index(DATE)[PRICE].sort_index()
        outcome.extend(pd.Series({index: 100 * (prices.loc[row[DATE] + pd.Timedelta(days=5):row[DATE] + pd.Timedelta(days=9)].max()
                      / prices.at[row[DATE]] - 1.) for index, row in part.iterrows()}).items())
    focal['realized_max_pct'] = pd.Series(dict(outcome))
    focal.sort_values(['group', 'item', DATE]).to_csv(out / 'early_hits_vs_extra_false.csv', index=False)
    columns = ['hurdle_pct', 'ret3_pct', 'volume_pct', 'base_tabpfn', 'plus_required_tabpfn', 'week_catboost',
               'point_max', 'rank_model_confirmation', 'rank_price_volume', 'realized_max_pct']
    focal.groupby('group')[columns].agg(['median', 'min', 'max']).to_csv(out / 'comparison_distribution.csv')
    cabbage = focal[focal.item.eq('배추')]
    cabbage.groupby('group')[columns].median().to_csv(out / 'cabbage_comparison_medians.csv')
    print(focal.groupby('group')[columns].median().to_string(), flush=True)


def replay(raw, out):
    path = out / 'frozen_extra_filter.json'
    original_hash = c.sha(path)
    policy = json.loads(path.read_text(encoding='utf-8'))
    if policy['sources'] != source_hashes(raw) or policy['code'] != c.sha(Path(__file__)):
        raise ValueError('The frozen policy inputs or the implementation changed')
    norm, _ = historic_inputs(raw)
    current = enrich(load_prior('test'), raw, 'test')
    current = cross_rank(current, norm)
    current[NEW] = flags(current, policy['rule'], policy['cutoff'])
    current[CROP_DATE + [BASE, OVERLAY, NEW]].to_csv(out / 'test_decisions_before_audit.csv', index=False)
    current = designate_early_or_new(current)
    metrics, paired = [], []
    for item, part in current.groupby('item'):
        metrics.append(dict(item=item, **results(part, part[NEW].to_numpy(dtype=bool))))
        run = ep.episodes(part)
        for reference in (BASE, OVERLAY):
            firsts = ablation.leading_rows(part.assign(alert_base=part[reference], alert_required=part[NEW]), run)
            paired.extend(dict(entry, reference=reference) for entry in firsts)
    details = pd.DataFrame(metrics)
    totals = details.drop(columns='item').sum()
    if totals[['n', 'episodes', 'old_detected', 'old_fp', 'same_early_candidates']].tolist() != [476, 40, 36, 82, 6] or c.sha(path) != original_hash:
        raise ValueError('The locked 82-false-alert cohort or policy changed')
    details.to_csv(out / 'test_per_crop.csv', index=False)
    totals.rename('result').to_csv(out / 'test_summary.csv')
    pairs = pd.DataFrame(paired)
    pairs.to_csv(out / 'test_first_alert_dates.csv', index=False)
    current[current[OVERLAY] & ~current[NEW]].to_csv(out / 'test_removed_extra_alerts.csv', index=False)
    compare(current, raw, out)
    print(totals.to_string(), flush=True)
    print(pairs.groupby(['reference', 'change']).size().to_string(), flush=True)


@threadpool_limits.wrap(limits=2)
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('freeze', 'replay'))
    parser.add_argument('raw', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    (freeze if args.stage == 'freeze' else replay)(args.raw, args.out)


if __name__ == '__main__':
    main()
