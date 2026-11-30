"""Test market information after removing what existing warning scores already explain."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import window_alert_signal_correlations as signals


DATE, KEYS, veto, c = signals.DATE, signals.KEYS, signals.veto, signals.c
PRIOR_SCORES = ('direct_lr', 'base_tabpfn', 'joint_price_volume_lr')
NEW = (*signals.LEADING, 'newly_up', 'price_up_volume_down_3', 'iqr_return_3', 'active_market_concentration')
GRID = list(product(('base', 'with_residuals'), (.0, .025, .05), ('pooled', 'by_crop'), ('all', 'additional')))


def model(x, y):
    return LogisticRegression(C=.10, max_iter=1000).fit(x, y)


def predict(previous, test, origin):
    known = previous[previous.anchor_73 & previous.future_date.lt(origin)].copy()
    candidates = test[test.anchor_73]
    if known.future_date.max() >= candidates[DATE].min() or known.spike_label.nunique() != 2:
        raise ValueError('The incremental model needs earlier resolved warnings of both classes')
    bx = np.column_stack([known[list(PRIOR_SCORES)], known[veto.BASE].astype(float),
                          *(known.item.eq(item) for item in c.ITEMS)])
    bz = np.column_stack([candidates[list(PRIOR_SCORES)], candidates[veto.BASE].astype(float),
                          *(candidates.item.eq(item) for item in c.ITEMS)])
    scaler = make_pipeline(SimpleImputer(strategy='median', add_indicator=True), StandardScaler())
    x, z = scaler.fit_transform(bx), scaler.transform(bz)
    market = make_pipeline(SimpleImputer(strategy='median'), StandardScaler())
    mx, mz = market.fit_transform(known[list(NEW)]), market.transform(candidates[list(NEW)])
    projection = Ridge(alpha=8.).fit(x, mx)
    innovations_x, innovations_z = mx - projection.predict(x), mz - projection.predict(z)
    y = known.spike_label.astype(int)
    plain = model(x, y).predict_proba(z)[:, 1]
    adjusted = model(np.c_[x, innovations_x], y).predict_proba(np.c_[z, innovations_z])[:, 1]
    result = test.copy()
    result.loc[candidates.index, 'base'] = plain
    result.loc[candidates.index, 'with_residuals'] = adjusted
    result.loc[candidates.index, 'new_evidence'] = adjusted - plain
    return result


def rule_from_past(history, spec):
    score, gap, mode, scope = spec
    flags = history.anchor_73 & (True if scope == 'all' else ~history[veto.BASE])
    if score == 'with_residuals':
        flags &= history.new_evidence.lt(-gap)
    elif gap:
        return None
    cohort = history[flags & history[score].notna()]
    splits = [('all', cohort)] if mode == 'pooled' else list(cohort.groupby('item'))
    thresholds = {}
    for item, sample in splits:
        hits = sample.loc[sample.spike_label.eq(1), score]
        if len(hits) >= 5:
            thresholds[item] = float(hits.min())
    return dict(score=score, gap=gap, scope=scope, mode=mode, thresholds=thresholds)


def decisions(frame, rule):
    if rule is None:
        return frame.anchor_73.copy()
    thresholds = rule['thresholds']
    if rule['mode'] == 'pooled':
        cap = thresholds.get('all', np.nan)
    else:
        cap = frame.item.map(thresholds)
    eligible = True if rule['scope'] == 'all' else ~frame[veto.BASE]
    weak = frame[rule['score']].lt(cap)
    if rule['score'] == 'with_residuals':
        weak &= frame.new_evidence.lt(-rule['gap'])
    return frame.anchor_73 & ~(eligible & weak)


@threadpool_limits.wrap(limits=2)
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    past = veto.read(args.source / 'past_features.csv')
    past['future_date'] = pd.to_datetime(past.future_date)
    folds = sorted(past.fold.unique())
    calibration = pd.concat([predict(past, past[past.fold.eq(fold)], pd.Timestamp(fold))
                             for fold in folds[1:]], ignore_index=True)
    if not past.future_date.lt(veto.START).all():
        raise ValueError('A later outcome was present in the calibration data')
    scans, fixed = [], {}
    for family in ('base', 'with_residuals'):
        choices = [dict(family=family, rule=None, **signals.audit(calibration, calibration.anchor_73)[0])]
        for spec in GRID:
            if spec[0] != family:
                continue
            rule = rule_from_past(calibration, spec)
            if rule is None:
                continue
            metrics, _ = signals.audit(calibration, decisions(calibration, rule))
            if metrics['removed_tp'] > 0:
                raise ValueError('A calibration rule suppressed a known true warning')
            choices.append(dict(family=family, rule=rule, **metrics))
        fixed[family] = max(choices, key=lambda row: row['removed_fp'])
        scans.extend(choices)
    pd.DataFrame(scans).to_csv(args.out / 'past_candidates.csv', index=False)
    c.writejson(args.out / 'protocol_before_test.json', dict(days=[5, 9], rise=.20, fixed=fixed, folds=folds[1:],
        past_sha256=c.sha(args.source / 'past_features.csv'), source_sha256=c.sha(Path(__file__))))
    final = predict(past, veto.read(args.source / 'test_decisions.csv'), veto.START)
    base, _ = signals.audit(final, final.anchor_73)
    if [base[k] for k in ('n', 'detected', 'early', 'fp', 'tp')] != [476, 36, 6, 73, 72]:
        raise ValueError('The frozen 73-alert comparator failed to reproduce')
    results, dates = [], []
    for family, case in fixed.items():
        sent = decisions(final, case['rule'])
        metrics, times = signals.audit(final, sent)
        results.append(dict(family=family, past_fp_removed=case['removed_fp'], **metrics))
        dates.append(times.assign(method=family))
        final[f'alert_{family}'] = sent
    table = pd.DataFrame(results)
    table.to_csv(args.out / 'test_summary.csv', index=False)
    pd.concat(dates).to_csv(args.out / 'test_first_alerts.csv', index=False)
    final.to_csv(args.out / 'test_decisions.csv', index=False)
    print(table.to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
