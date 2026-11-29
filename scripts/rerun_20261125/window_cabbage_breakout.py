"""Validate a cabbage-only breakout override of the frozen drawdown rule."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import core as c
import window_peak_frozen as peak
from window_peak_crop_gate import CABBAGE, load_prior, test_outcomes


DATE = peak.DATE
TEST_START = peak.TEST_START
FEATURES = ('near_high', 'ret1', 'ret3', 'ret5', 'slope7', 'vol14', 'from_median7', 'season_sin', 'season_cos')
SIGNALS = ('near_high', 'near_high_momentum', 'logit_breakout', 'tree_breakout', 'combined_breakout')
MARGINS = (0., .025, .05)
RULES = list(product(SIGNALS, MARGINS))
METHODS = ('repeat_alarm', 'peak_only', 'breakout_override')
FOLD_KEY = ['item', 'fold']


def cabbage_prices(raw, historical=False):
    frame = pd.read_csv(raw, usecols=peak.CROP_DATE + [peak.PRICE], parse_dates=[DATE])
    frame = frame[frame.item.eq(CABBAGE)]
    if historical:
        frame = frame[frame[DATE].lt(TEST_START)]
    return frame.set_index(DATE).sort_index()[peak.PRICE]


def signals_asof(series):
    logp = np.log(series)
    previous_high = series.rolling('14D', closed='left', min_periods=4).max()
    features = pd.DataFrame({'near_high': series / previous_high})
    for lag in (1, 3, 5):
        features[f'ret{lag}'] = logp.diff(lag)
    features['slope7'] = logp.rolling(7).apply(lambda p: np.dot(p, np.arange(-3., 4.)) / 28., raw=True)
    features['vol14'] = logp.diff().rolling('14D', min_periods=4).std()
    features['from_median7'] = logp - logp.rolling('7D', closed='left', min_periods=3).median()
    time = 2 * np.pi * series.index.dayofyear / 365.25
    features['season_sin'], features['season_cos'] = np.sin(time), np.cos(time)
    features['near_high_momentum'] = features.near_high + features.ret3.clip(-.12, .12)
    return features


def training_panel(series):
    features = signals_asof(series)
    dates, values = series.index.to_numpy(dtype='datetime64[D]'), series.to_numpy()
    high = series.rolling('14D', closed='left', min_periods=4).max().to_numpy()
    low_bound = np.searchsorted(dates, dates + np.timedelta64(5, 'D'))
    upper_day = dates + np.timedelta64(9, 'D')
    high_bound = np.searchsorted(dates, upper_day, side='right')
    end_trade = np.searchsorted(dates, upper_day, side='left')
    valid = (low_bound < high_bound) & (end_trade < len(dates)) & np.isfinite(high)
    actual_max = np.array([values[lo:hi].max() if lo < hi else np.nan
                           for lo, hi in zip(low_bound, high_bound, strict=True)])
    features['breakout'] = valid & (actual_max > high) & (actual_max >= peak.TARGET * values)
    features['resolved_date'] = pd.to_datetime(dates[np.minimum(end_trade, len(dates) - 1)]).where(valid, pd.NaT)
    return features[valid]


def score_for_fold(panel, asof, start):
    prior = panel[panel.resolved_date.lt(start)]
    x, y = prior[list(FEATURES)], prior.breakout
    if y.nunique() != 2:
        raise ValueError('The training sample lacks either breakout class')
    if not prior.resolved_date.lt(asof.index.min()).all():
        raise ValueError('The breakout training dates cross the forecast cutoff')
    logit = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), LogisticRegression(C=.5, max_iter=1000))
    tree = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=5, min_samples_leaf=25,
                                            l2_regularization=4., random_state=c.SEED)
    scored = asof[['near_high', 'near_high_momentum']].copy()
    scored['logit_breakout'] = logit.fit(x, y).predict_proba(asof[list(FEATURES)])[:, 1]
    scored['tree_breakout'] = tree.fit(x, y).predict_proba(asof[list(FEATURES)])[:, 1]
    scored['combined_breakout'] = scored[['logit_breakout', 'tree_breakout']].mean(axis=1)
    return scored


def get_peak_actions(scored, rule, thresholds):
    peak_actions = []
    for item, part in scored.groupby('item'):
        is_issued = peak.decide(part, rule, thresholds[item])
        peak_actions.append(part.assign(peak_only=is_issued))
    return pd.concat(peak_actions).sort_values(peak.CROP_DATE)


def history_frames(raw, locked, panel):
    price = peak.price_features(raw, historical=True)
    history = peak.history_rows(price)
    folds = sorted(history.fold.unique())
    scored_folds = []
    for index, fold in enumerate(folds):
        current = history[history.fold.eq(fold)]
        before = history[history.future_date.lt(fold)]
        ranks = peak.score_ranks(current, before)
        # Recreate each earlier-quarter peak threshold without looking forward.
        previous = pd.concat(scored_folds[1:]) if index >= 2 else ranks.iloc[:0]
        first = peak.first_hit_rows(previous[previous.future_date.lt(fold)])
        thresholds = peak.calibrate(first, locked['rule'], c.ITEMS)
        peak_actions = get_peak_actions(ranks, locked['rule'], thresholds)
        dates = pd.DatetimeIndex(current.loc[current.item.eq(CABBAGE), DATE], name=DATE)
        scored = score_for_fold(panel, panel.loc[dates, list(FEATURES) + ['near_high_momentum']], fold)
        scored = scored.join(panel[['breakout', 'resolved_date']]).reset_index().assign(item=CABBAGE)
        peak_actions = peak_actions.merge(scored, on=peak.CROP_DATE, how='left', validate='one_to_one').sort_values(peak.CROP_DATE)
        cabbage = peak_actions.item.eq(CABBAGE)
        if not peak_actions.loc[cabbage, 'breakout'].notna().all() or (peak_actions.loc[cabbage, 'breakout'].astype(bool)
                                                                     & peak_actions.loc[cabbage, 'spike_label'].eq(0)).any():
            raise ValueError('The historical breakout definition disagrees with the locked event window')
        scored_folds.append(peak_actions)
    return folds, scored_folds


def rescuer_threshold(breakouts, name, margin):
    valid = breakouts[name].dropna()
    if valid.empty:
        return None
    return float(valid.min() - margin)


def evaluate_qualification(part, signal, cutoff):
    if cutoff is None:
        return part.peak_only.to_numpy(dtype=bool)
    rescue = part.item.eq(CABBAGE) & part.repeat_alarm & part[signal].ge(cutoff)
    return (part.peak_only | rescue).to_numpy(dtype=bool)


def historical_checksum(raw, prior):
    paths = (prior / 'frozen_policy.json', prior / 'historical_per_crop_fold.csv')
    return {**peak.history_digest(raw), **{str(path): c.sha(path) for path in paths}}


def freeze(raw, prior, out):
    out.mkdir(parents=True, exist_ok=False)
    locked = load_prior(prior)
    if locked['history_sha256'] != peak.history_digest(raw):
        raise ValueError('The original frozen peak inputs changed')
    panel = training_panel(cabbage_prices(raw, historical=True))
    folds, blocks = history_frames(raw, locked, panel)
    results = []
    for index, current in enumerate(blocks[1:], start=1):
        fold = folds[index]
        earlier = pd.concat(blocks[:index])
        first_prior = peak.first_hit_rows(earlier[earlier.item.eq(CABBAGE) & earlier.resolved_date.lt(fold)])
        confirmed = first_prior[first_prior.breakout.eq(True)]
        current_cabbage = current[current.item.eq(CABBAGE)]
        first_now = peak.first_hit_rows(current_cabbage)
        target = first_now[first_now.breakout.eq(True)]
        # Check direct coverage by the override even when the drawdown gate already keeps the alert.
        for signal, margin in [('peak_only', 0.), ('repeat_alarm', 0.), *RULES]:
            known_rule = signal in ('peak_only', 'repeat_alarm')
            cut = None if known_rule else rescuer_threshold(confirmed, signal, margin)
            potential = int(target[signal].ge(cut).sum()) if cut is not None else 0
            for item, part in current.groupby('item'):
                issued = part[signal].to_numpy(dtype=bool) if known_rule else evaluate_qualification(part, signal, cut)
                results.append(dict(signal=signal, margin=margin, fold=fold, item=item,
                                    cutoff=cut, rescue_examples=len(confirmed) if not known_rule else 0,
                                    breakout_first_count=len(target) if item == CABBAGE else 0,
                                    breakout_first_supported=potential if item == CABBAGE else 0,
                                    **peak.metrics(part, issued)))
    detail = pd.DataFrame(results)
    cols = ['n', 'runs', 'detected', 'lost', 'first_lost', 'fp', 'tp', 'breakout_first_count', 'breakout_first_supported']
    totals = detail.groupby(['signal', 'margin'], as_index=False)[cols].sum()
    baseline = totals[totals.signal.eq('peak_only')].iloc[0]
    if (baseline.detected, baseline.lost, baseline.first_lost, baseline.fp) != (62, 0, 0, 187):
        raise ValueError('The original past peak result did not reproduce')
    eligible = totals[totals.lost.eq(0) & totals.first_lost.eq(0) & ~totals.signal.isin(('peak_only', 'repeat_alarm'))]
    choice = eligible.sort_values(['breakout_first_supported', 'fp', 'signal', 'margin'], ascending=[False, True, True, True]).iloc[0]
    first_all = peak.first_hit_rows(pd.concat(blocks).loc[lambda x: x.item.eq(CABBAGE) & x.resolved_date.lt(TEST_START)])
    cutoff = rescuer_threshold(first_all[first_all.breakout.eq(True)], choice.signal, choice.margin)
    if cutoff is None:
        raise ValueError('No prior true cabbage breakout to calibrate the selected signal')
    policy = dict(signal=choice.signal, margin=float(choice.margin), cutoff=cutoff, base_rule=locked['rule'],
                  base_thresholds=locked['thresholds'], selection='Keep every earlier episode and first alert. Prefer the signal that '
                  'supports the most earlier genuine first breakout alerts out of fold, then minimize false alarms.',
                  historical=choice.to_dict(), train_label='Within day 5–9, actual max strictly above earlier 14-day high '
                  'and at least 20% above issue price. Auxiliary only.', sources=historical_checksum(raw, prior),
                  script_sha256=c.sha(Path(__file__)))
    c.writejson(out / 'frozen_breakout_policy.json', policy)
    detail.to_csv(out / 'past_per_crop_fold.csv', index=False)
    totals.to_csv(out / 'past_summary.csv', index=False)
    print(json.dumps(policy, ensure_ascii=False, indent=2), flush=True)


def replay(raw, prior, out):
    policy_path = out / 'frozen_breakout_policy.json'
    digest = c.sha(policy_path)
    policy = json.loads(policy_path.read_text(encoding='utf-8'))
    if policy['sources'] != historical_checksum(raw, prior) or policy['script_sha256'] != c.sha(Path(__file__)):
        raise ValueError('Frozen inputs or policy code changed')
    source = pd.read_csv(prior / 'frozen_test_actions.csv', usecols=peak.CROP_DATE + ['repeat_alarm', 'issued'],
                         parse_dates=[DATE]).rename(columns={'issued': 'peak_only'})
    dates = pd.DatetimeIndex(source.loc[source.item.eq(CABBAGE), DATE], name=DATE)
    panel = training_panel(cabbage_prices(raw, historical=True))
    features = signals_asof(cabbage_prices(raw)).loc[dates]
    scored = score_for_fold(panel, features, TEST_START).reset_index().assign(item=CABBAGE)
    actions = source.merge(scored, on=peak.CROP_DATE, how='left', validate='one_to_one').sort_values(peak.CROP_DATE)
    actions['breakout_override'] = evaluate_qualification(actions, policy['signal'], policy['cutoff'])
    actions.to_csv(out / 'test_actions_before_outcomes.csv', index=False)

    matched = test_outcomes(actions)
    per_item = pd.DataFrame([dict(item=item, method=method, **peak.metrics(part, part[method].to_numpy(dtype=bool)))
                            for item, part in matched.groupby('item') for method in METHODS])
    totals = per_item.groupby('method').sum(numeric_only=True)
    if totals.loc['repeat_alarm', ['n', 'detected', 'fp']].tolist() != [476, 36, 78] or \
            totals.loc['peak_only', ['detected', 'fp']].tolist() != [30, 70] or c.sha(policy_path) != digest:
        raise ValueError('The baseline test sample, reference outcomes, or policy changed')
    restored = matched[matched.breakout_override & ~matched.peak_only]
    if not restored.item.eq(CABBAGE).all():
        raise ValueError('An alert was restored outside cabbage')
    per_item.to_csv(out / 'test_per_crop.csv', index=False)
    totals.to_csv(out / 'test_summary.csv')
    restored.to_csv(out / 'test_restored_cabbage_alerts.csv', index=False)
    print(totals.to_string(), flush=True)
    print('Restored alerts by observed label:', restored.spike_label.value_counts().to_dict(), flush=True)


@threadpool_limits.wrap(limits=2)
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('freeze', 'replay'))
    parser.add_argument('raw', type=Path)
    parser.add_argument('prior', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    (freeze if args.stage == 'freeze' else replay)(args.raw, args.prior, args.out)


if __name__ == '__main__':
    main()
