"""Require past forward protection of true warnings before using seasonal peak forecasts."""

import argparse
from itertools import product
from pathlib import Path

import pandas as pd
from threadpoolctl import threadpool_limits

import window_seasonal_price_decomposition as season


c, DATE, KEYS, signals, veto = season.c, season.DATE, season.KEYS, season.prior, season.veto
FIELDS = (('seasonal_peak_ridge',), ('seasonal_peak_hgb',), ('seasonal_peak_ridge', 'seasonal_peak_hgb'),
          ('seasonal_peak_hgb', 'direct_lr'), ('seasonal_peak_ridge', 'direct_lr'))
SPECS = list(product(FIELDS, (.10, .20, .30, .40, .50), ('all', 'additional')))


def learn(past, parameter):
    if parameter is None:
        return None
    fields, percentile, scope = parameter
    active = past[past.anchor_73 & (True if scope == 'all' else ~past[veto.BASE])]
    bounds = {}
    for item, dates in active.groupby('item'):
        available = dates[list(fields)].dropna()
        if len(available) >= 10:
            bounds[item] = {field: float(available[field].quantile(percentile)) for field in fields}
    return dict(fields=list(fields), directions={field: 1. for field in fields}, scope=scope, bounds=bounds)


def removals(rows, rule):
    removed = rows[rows.anchor_73 & ~signals.apply(rows, rule)]
    return int(removed.spike_label.eq(0).sum()), int(removed.spike_label.eq(1).sum())


@threadpool_limits.wrap(limits=2)
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('data', 'source', 'seasonal', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    raw = veto.read(a.data)
    known = season.known_windows(raw[raw[DATE].lt(veto.START)])
    history = veto.read(a.source / 'past_features.csv')
    history['future_date'] = pd.to_datetime(history.future_date)
    if not history.future_date.lt(veto.START).all():
        raise ValueError('A later outcome was included in the calibration rows')
    scored = pd.concat([season.estimate(known, known, rows, pd.Timestamp(fold))
                        for fold, rows in history.groupby('fold')], ignore_index=True)
    table = []
    folds = sorted(scored.fold.unique())
    for i, opt in enumerate([None, *SPECS]):
        replay = [removals(scored[scored.fold.eq(fold)], learn(scored[scored.future_date.lt(fold)], opt)) for fold in folds[1:]]
        full_rule = learn(scored, opt)
        fp, tp = removals(scored, full_rule)
        table.append(dict(i=i, option=opt, rule=full_rule, fit_fp=fp, fit_tp=tp, replay_fp=sum(x[0] for x in replay),
                          replay_tp=sum(x[1] for x in replay), replay_folds=sum(x[0] > 0 for x in replay)))
    # An eligible rule must demonstrate no prior true-warning losses, including out-of-quarter replays.
    safe = [r for r in table if not r['fit_tp'] and not r['replay_tp'] and (r['i'] == 0 or r['replay_folds'] > 0)]
    best = max(safe, key=lambda r: (r['replay_fp'], r['replay_folds'], r['fit_fp']))
    pd.DataFrame(table).to_csv(a.out / 'past_candidates.csv', index=False)
    c.writejson(a.out / 'protocol_before_test.json', dict(days=[5, 9], gain=.20, chosen=best,
        holdout_quarters=folds[1:], outcomes_max=scored.future_date.max(), past_hash=c.sha(a.source / 'past_features.csv')))
    test = pd.read_csv(a.seasonal / 'test_decisions.csv', parse_dates=[DATE], float_precision='round_trip')
    baseline, _ = signals.audit(test, test.anchor_73)
    if [baseline[k] for k in ('n', 'detected', 'early', 'fp', 'tp')] != [476, 36, 6, 73, 72]:
        raise ValueError('Reference date list did not reproduce')
    sent = signals.apply(test, best['rule'])
    confirmed, firsts = signals.audit(test, sent)
    result = pd.DataFrame([dict(method='reference_73', **baseline), dict(method='forward_protected_seasonal_risk', **confirmed)])
    result.to_csv(a.out / 'test_summary.csv', index=False)
    firsts.to_csv(a.out / 'test_first_alerts.csv', index=False)
    test.assign(alarm=sent).to_csv(a.out / 'test_decisions.csv', index=False)
    print(result.to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
