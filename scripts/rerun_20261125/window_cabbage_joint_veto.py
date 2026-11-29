"""Check a joint price/volume filter on the previously restored cabbage alerts."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, RobustScaler, StandardScaler
from threadpoolctl import threadpool_limits

import core as c
import window_cabbage_breakout as breakout
import window_cabbage_rescue_veto as previous
import window_peak_frozen as peak
from window_peak_crop_gate import CABBAGE, load_prior, test_outcomes


DATE = peak.DATE
START = peak.TEST_START
LOCKED = previous.LOCKED
METHOD = 'joint_veto'
SHORT = ('high_gap', 'volume_abundance', 'ret3')
PATH = (*SHORT, 'ret1', 'ret5', 'slope7', 'vol14')
MODELS = ('quadratic_logit', 'path_tree', 'neighbors20', 'neighbors40', 'path_q85', 'mean_probability')
SCOPES = ('every_restored_alert', 'near_recent_high')
LOW_RANKS = (.10, .20, .30, .40)
PADDING = (0., .05)
BENCHMARK = (LOCKED, 'off', 'off', 0.)


def features_asof(raw, historical):
    data = previous.trade_inputs(raw, historical=historical)
    data['high_gap'] = -np.log(data.near_high)
    return data


def price_targets(series):
    dates = series.index.to_numpy(dtype='datetime64[D]')
    prices = series.to_numpy()
    lo = np.searchsorted(dates, dates + np.timedelta64(5, 'D'))
    last_day = dates + np.timedelta64(9, 'D')
    hi = np.searchsorted(dates, last_day, side='right')
    resolved = np.searchsorted(dates, last_day, side='left')
    valid = (lo < hi) & (resolved < len(dates))
    highs = np.array([prices[left:right].max() for left, right in zip(lo[valid], hi[valid], strict=True)])
    return pd.DataFrame({'resolved': pd.to_datetime(dates[resolved[valid]]),
                         'max_log_return': np.log(highs / prices[valid]),
                         'label': highs >= peak.TARGET * prices[valid]}, index=series.index[valid])


def model_scores(panel, dates, current, split):
    earlier = panel[panel.resolved.lt(split)]
    if not earlier.resolved.lt(dates.min()).all() or earlier.label.nunique() < 2:
        raise ValueError('The joint model has missing classes or a leaky cutoff')
    z = current.loc[dates]
    y = earlier.label
    # Near a prior high, the 20% event also requires a new high. Emphasize these cases gradually.
    weight = 1. + 2. * np.exp(-earlier.high_gap.clip(lower=0).fillna(np.log(peak.TARGET)) / np.log(peak.TARGET))
    short, path = list(SHORT), list(PATH)
    scores = z[['near_high', 'high_gap', 'ret1', 'ret3', 'ret5', 'slope7', 'vol14', 'volume_abundance']].copy()
    logit = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), PolynomialFeatures(2, include_bias=False),
                          LogisticRegression(C=.2, max_iter=1000))
    scores['quadratic_logit'] = logit.fit(earlier[short], y, logisticregression__sample_weight=weight).predict_proba(z[short])[:, 1]
    options = dict(max_iter=100, max_leaf_nodes=5, min_samples_leaf=30, l2_regularization=4., random_state=c.SEED)
    tree = HistGradientBoostingClassifier(**options).fit(earlier[path], y, sample_weight=weight)
    scores['path_tree'] = tree.predict_proba(z[path])[:, 1]
    upper = HistGradientBoostingRegressor(loss='quantile', quantile=.85, **options)
    scores['path_q85'] = upper.fit(earlier[path], earlier.max_log_return, sample_weight=weight).predict(z[path])
    for count in (20, 40):
        neighbors = make_pipeline(SimpleImputer(strategy='median'), RobustScaler(), KNeighborsClassifier(n_neighbors=count, weights='distance'))
        scores[f'neighbors{count}'] = neighbors.fit(earlier[short], y).predict_proba(z[short])[:, 1]
    scores['mean_probability'] = scores[['quadratic_logit', 'path_tree', 'neighbors40']].mean(axis=1)
    if not np.isfinite(scores[list(MODELS)]).all().all():
        raise ValueError('The joint model output is incomplete')
    return scores


def historical_frames(raw, peak_root, breakout_root):
    base = load_prior(peak_root)
    override = json.loads((breakout_root / 'frozen_breakout_policy.json').read_text(encoding='utf-8'))
    if base['history_sha256'] != peak.history_digest(raw):
        raise ValueError('The original historical sources changed')
    folds, history = previous.early_replay(raw, base, override)
    asof = features_asof(raw, historical=True)
    panel = asof.join(price_targets(breakout.cabbage_prices(raw, historical=True)), how='inner')
    blocks = []
    for fold in folds:
        current = history[history.fold.eq(fold)]
        dates = pd.DatetimeIndex(current[DATE], name=DATE)
        if not panel.loc[dates, 'label'].to_numpy().astype(int).tolist() == current.spike_label.tolist():
            raise ValueError('The price target does not reproduce the archived 5–9-day label')
        scores = model_scores(panel, dates, asof, fold)[list(MODELS)].reset_index()
        blocks.append(current.merge(scores, on=DATE, validate='one_to_one').sort_values(DATE))
    return folds, blocks, panel


def rank_scores(current, previous_scores):
    result = current.copy()
    for model in MODELS:
        known = np.sort(previous_scores[model].to_numpy())
        values = current[model].to_numpy()
        lo = np.searchsorted(known, values, 'left')
        hi = np.searchsorted(known, values, 'right')
        result['rank_' + model] = (1 + .5 * (lo + hi)) / (len(known) + 2)
    return result


def in_scope(rows, scope):
    if scope == 'near_recent_high':
        return rows.near_high.ge(1. / peak.TARGET).to_numpy()
    return np.ones(len(rows), dtype=bool)


def limit_for(known, rule):
    model, scope, calibration, value = rule
    if calibration == 'off':
        return None
    if calibration == 'fixed_rank':
        return value
    firsts = peak.first_hit_rows(known)
    breakouts = firsts[firsts.breakout.eq(True) & in_scope(firsts, scope)]
    vals = breakouts['rank_' + model].dropna()
    return max(0., float(vals.min() - value)) if len(vals) >= 3 else None


def issue(part, rule, limit):
    base = part[LOCKED].to_numpy(dtype=bool)
    if limit is None:
        return base
    score = part['rank_' + rule[0]].to_numpy()
    remove = ~part.peak_only.to_numpy(dtype=bool) & in_scope(part, rule[1]) & (score < limit)
    return base & ~remove


def freeze(raw, peak_root, breakout_root, out):
    out.mkdir(parents=True, exist_ok=False)
    folds, blocks, _ = historical_frames(raw, peak_root, breakout_root)
    rules = [BENCHMARK, *product(MODELS, SCOPES, ('fixed_rank',), LOW_RANKS),
             *product(MODELS, SCOPES, ('breakout_floor',), PADDING)]
    records, past_ranked = [], []
    for number, (fold, block) in enumerate(zip(folds[1:], blocks[1:], strict=True), start=1):
        earlier = pd.concat(blocks[:number])
        now = rank_scores(block, earlier[earlier.future_date.lt(fold)])
        known = pd.concat(past_ranked) if past_ranked else now.iloc[:0]
        known = known[known.future_date.lt(fold)]
        proxy = previous.protected_firsts(now)
        firsts = peak.first_hit_rows(now)
        breakouts = firsts[firsts.breakout.eq(True)]
        for rule_id, rule in enumerate(rules):
            cutoff = limit_for(known, rule)
            sent = issue(now, rule, cutoff)
            below = lambda group: int((in_scope(group, rule[1]) & group['rank_' + rule[0]].lt(cutoff).to_numpy()).sum()) if cutoff is not None else 0
            records.append(dict(rule=rule_id, fold=fold, threshold=cutoff, near_first_below=below(proxy),
                                breakout_first_below=below(breakouts), **peak.metrics(now, sent)))
        past_ranked.append(now)
    detail = pd.DataFrame(records)
    totals = detail.drop(columns=['fold', 'threshold']).groupby('rule', as_index=False).sum()
    base = totals.iloc[0]
    if base[['detected', 'fp', 'tp', 'first_lost']].tolist() != [16, 43, 27, 0]:
        raise ValueError('The past restored-alert benchmark did not reproduce')
    eligible = totals[totals.fp.lt(base.fp) & totals.tp.eq(base.tp) & totals.lost.eq(0)
                      & totals.first_lost.eq(0) & totals.near_first_below.eq(0)]
    winner = eligible.sort_values(['breakout_first_below', 'fp', 'rule']).iloc[0] if not eligible.empty else base
    rule_id = int(winner.rule)
    rule = rules[rule_id]
    threshold = limit_for(pd.concat(past_ranked), rule)
    config = dict(candidate_count=len(rules) - 1, qualifying=len(eligible), rule_id=rule_id, rule=rule,
                  cutoff=threshold, past=winner.to_dict(), baseline_past=base.to_dict(),
                  selection='Preserve all historically issued true alerts and comparable near-high first hits. '
                            'Among rules saving false alerts, protect the most historical breakout first hits, then minimize false alerts.',
                  sources=previous.hashes(raw, peak_root, breakout_root), script_sha256=c.sha(Path(__file__)))
    c.writejson(out / 'frozen_joint_policy.json', config)
    pd.concat([totals, pd.DataFrame(rules, columns=['model', 'scope', 'calibration', 'parameter'])], axis=1).to_csv(out / 'past_summary.csv', index=False)
    detail.to_csv(out / 'past_per_fold.csv', index=False)
    print(json.dumps(config, ensure_ascii=False, indent=2), flush=True)


def compare(matched, scored, raw, out):
    rows = matched[matched[LOCKED] & ~matched.peak_only]
    if len(rows) != 13 or rows.spike_label.sum() != 10 or not rows.item.eq(CABBAGE).all():
        raise ValueError('The original restored-alert cohort changed')
    comparisons = rows.merge(scored.drop(columns=['repeat_alarm', 'peak_only', LOCKED]), on=peak.CROP_DATE, validate='one_to_one')
    prices = breakout.cabbage_prices(raw)
    comparisons['high_gap_pct'] = -np.expm1(-comparisons.high_gap)
    comparisons['volume_change'] = np.expm1(comparisons.volume_abundance)
    for days in (1, 3, 5):
        comparisons[f'price_return{days}'] = np.expm1(comparisons[f'ret{days}'])
    comparisons['actual_max_rise'] = comparisons[DATE].map(lambda d: prices.loc[d + pd.Timedelta(days=5):d + pd.Timedelta(days=9)].max() / prices.at[d] - 1.)
    comparisons.to_csv(out / 'all_restored_cabbage.csv', index=False)
    focal = comparisons[comparisons.spike_label.eq(0) | comparisons[DATE].eq('2026-11-05')].sort_values(DATE)
    focal.to_csv(out / 'nov05_vs_false_alerts.csv', index=False)
    print(focal[[DATE, 'spike_label', 'high_gap_pct', 'volume_change', 'price_return1', 'price_return3', 'price_return5',
                 'actual_max_rise', METHOD]].to_string(index=False), flush=True)


def replay(raw, peak_root, breakout_root, out):
    path = out / 'frozen_joint_policy.json'
    digest = c.sha(path)
    config = json.loads(path.read_text(encoding='utf-8'))
    if config['sources'] != previous.hashes(raw, peak_root, breakout_root) or config['script_sha256'] != c.sha(Path(__file__)):
        raise ValueError('Frozen historical inputs or script changed')
    _, earlier, panel = historical_frames(raw, peak_root, breakout_root)
    source = pd.read_csv(breakout_root / 'test_actions_before_outcomes.csv', parse_dates=[DATE],
                         usecols=peak.CROP_DATE + ['repeat_alarm', 'peak_only', LOCKED])
    cabbage = source[source.item.eq(CABBAGE)]
    dates = pd.DatetimeIndex(cabbage[DATE], name=DATE)
    evidence = model_scores(panel, dates, features_asof(raw, historical=False), START).reset_index()
    known = pd.concat(earlier)
    scored = rank_scores(cabbage.merge(evidence, on=DATE, validate='one_to_one'), known[known.future_date.lt(START)])
    cabbage_decisions = scored[peak.CROP_DATE].assign(joint_veto=issue(scored, config['rule'], config['cutoff']))
    actions = source.merge(cabbage_decisions, on=peak.CROP_DATE, how='left', validate='one_to_one')
    actions[METHOD] = actions[METHOD].where(actions.item.eq(CABBAGE), actions[LOCKED]).astype(bool)
    actions.to_csv(out / 'test_actions_before_outcomes.csv', index=False)
    matched = test_outcomes(actions)
    detail = pd.DataFrame([dict(item=item, method=method, **peak.metrics(part, part[method].to_numpy(dtype=bool)))
                           for item, part in matched.groupby('item') for method in (LOCKED, METHOD)])
    totals = detail.groupby('method').sum(numeric_only=True)
    if totals.loc[LOCKED, ['n', 'detected', 'fp']].tolist() != [476, 36, 73] or c.sha(path) != digest:
        raise ValueError('The saved policy or locked benchmark changed')
    if (matched[METHOD] & ~matched[LOCKED]).any():
        raise ValueError('A filter added an alert')
    totals.to_csv(out / 'test_summary.csv')
    detail.to_csv(out / 'test_per_crop.csv', index=False)
    matched[matched[LOCKED] & ~matched[METHOD]].to_csv(out / 'test_removed_alerts.csv', index=False)
    compare(matched, scored, raw, out)
    print(totals.to_string(), flush=True)


@threadpool_limits.wrap(limits=2)
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('freeze', 'replay'))
    parser.add_argument('raw', type=Path)
    parser.add_argument('peak_root', type=Path)
    parser.add_argument('breakout_root', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    (freeze if args.stage == 'freeze' else replay)(args.raw, args.peak_root, args.breakout_root, args.out)


if __name__ == '__main__':
    main()
