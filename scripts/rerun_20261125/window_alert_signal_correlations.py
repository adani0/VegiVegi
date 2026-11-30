"""Audit warning correlations and test historically calibrated leading-market signals."""

import argparse
from itertools import combinations, product
import json
from pathlib import Path

import numpy as np
import pandas as pd

import window_preserve_true_alerts as previous
import window_market_price_volume_alerts as joint


c, veto = previous.c, previous.veto
DATE, KEYS, RULE = veto.DATE, veto.KEYS, veto.RULE
RESULTS = veto.screen.RESULTS
ARCHIVE = RESULTS / 'window_first_crossing_alerts_v01'
LEADING = ('leaders_return1', 'leaders_return3', 'leaders_breadth', 'leaders_vs_others', 'leaders_breadth_gap',
           'leader_strength')
BASE = ('price1', 'price3', 'price7', 'price14', 'price_jump', 'reversion_gap', 'volatility', 'price_season_residual',
        'volume1', 'volume7', 'fraction_up_1', 'fraction_up_3', 'median_return_3', 'iqr_return_3', 'within_market_price_3',
        'mix_3', 'newly_up', 'persistent_up', 'active_market_concentration', 'price_up_volume_down_3', 'price_up_volume_up_3')
SCORES = ('base_tabpfn', 'plus_required_tabpfn', 'base_hgb', 'direct_lr', 'hazard_hgb', 'diffusion_lr',
          'basket_hgb', 'joint_price_volume_lr')
RATES = (.05, .10, .15, .20, .25, .30, .35)
SOURCES = {
    'window_market_diffusion_alerts_v01': ('past_scores.csv', 'test_decisions.csv', ['diffusion_lr']),
    'window_fixed_basket_alerts_v01': ('past_forecasts.csv', 'test_decisions.csv', ['basket_hgb']),
    'window_market_price_volume_alerts_v01': ('past_scores.csv', 'test_decisions.csv', ['joint_price_volume_lr']),
}


def leading_signals(raw, trade):
    parts = []
    for item, market in trade.groupby('item'):
        dates = raw.loc[raw.item.eq(item), DATE].sort_values().unique()
        price = market.pivot(index=DATE, columns=joint.MARKET, values=joint.PRICE).reindex(dates)
        price = np.log(price.where(price.gt(0)))
        returns = price.diff().clip(-.7, .7)
        lead = {}
        for col in returns:
            others = returns.drop(columns=col)
            typical = others.median(axis=1).where(others.count(axis=1).ge(10))
            lead[col] = returns[col].shift(1).rolling(120, min_periods=40).corr(typical).shift(1)
        corr = pd.DataFrame(lead, index=price.index)
        leaders = corr.gt(0) & corr.rank(axis=1, pct=True).ge(.75)
        rest = corr.notna() & ~leaders
        valid = (leaders & returns.notna()).sum(axis=1).ge(3) & (rest & returns.notna()).sum(axis=1).ge(8)
        leading_r = returns.where(leaders).median(axis=1)
        present_r = returns.where(rest).median(axis=1)
        fraction = lambda mask: (returns.gt(0) & mask).sum(axis=1) / (returns.notna() & mask).sum(axis=1)
        metrics = dict(leaders_return1=leading_r, leaders_return3=price.diff(3).where(leaders).median(axis=1),
                       leaders_breadth=fraction(leaders), leaders_vs_others=leading_r-present_r,
                       leaders_breadth_gap=fraction(leaders)-fraction(rest), leader_strength=corr.where(leaders).median(axis=1))
        features = {name: value.where(valid).to_numpy() for name, value in metrics.items()}
        parts.append(pd.DataFrame({DATE: dates, 'item': item, **features}))
    return pd.concat(parts, ignore_index=True)


def add_scores(rows, split):
    for folder, (past_file, test_file, columns) in SOURCES.items():
        file = RESULTS / folder / (past_file if split == 'past' else test_file)
        needed = [column for column in columns if column not in rows]
        if not needed:
            continue
        patch = veto.read(file)[KEYS + needed]
        before = len(rows)
        rows = rows.merge(patch, on=KEYS, validate='one_to_one')
        if len(rows) != before:
            raise ValueError('A stored model score has a different forecast timeline')
    return rows


def with_features(rows, raw, markets):
    market = joint.diffusion.features(raw, markets).merge(joint.joint_states(raw, markets), on=KEYS, validate='one_to_one')
    fields = [name for name in BASE if name in market and name not in rows]
    table = rows.merge(market[KEYS + fields], on=KEYS, validate='one_to_one')
    return table.merge(leading_signals(raw, markets), on=KEYS, validate='one_to_one')


def ranked(rows, cols, *, controls):
    use = rows[list(controls) + list(cols)].dropna(subset=cols).copy()
    for col in cols:
        use[col] = use.groupby(list(controls))[col].transform(lambda s: s.rank(pct=True))
        use[col] -= use.groupby(list(controls))[col].transform('mean')
    return use


def correlation(rows, x, y, *, time=True):
    controls = ['item', 'analysis_period'] if time else ['item']
    active = ranked(rows, (x, y), controls=controls)
    return float(active[x].corr(active[y])) if len(active) >= 15 and active[x].std() > 0 and active[y].std() > 0 else np.nan, len(active)


def summary(rows, features):
    record = []
    for feature in features:
        rho, n = correlation(rows, feature, 'spike_label')
        by_fold = [correlation(group, feature, 'spike_label', time=False)[0] for _, group in rows.groupby('analysis_period')]
        record.append(dict(signal=feature, rho=rho, n=n, quarters_positive=int(np.sum(np.array(by_fold) > 0)),
                           quarters_negative=int(np.sum(np.array(by_fold) < 0)), quarters=by_fold))
    return pd.DataFrame(record)


def score_correlation(rows):
    return pd.DataFrame([dict(first=a, second=b, rho=rho, n=n) for a, b in combinations(SCORES, 2)
                         for rho, n in [correlation(rows, a, b)]])


def rules(past, correlations):
    evidence = correlations.assign(abs_rho=correlations.rho.abs())
    good = evidence[(evidence.abs_rho.ge(.10)) & (
        (evidence.rho.gt(0) & evidence.quarters_positive.ge(2)) | (evidence.rho.lt(0) & evidence.quarters_negative.ge(2)))]
    signals = good.sort_values(['abs_rho', 'signal'], ascending=[False, True])
    proposed = dict(leading_markets=list(signals[signals.signal.isin(LEADING)].signal.head(4)),
                    stable_single=list(signals.signal.head(6)), stable_pair=list(signals.signal.head(5)))
    original = past[past.anchor_73]
    directions = dict(zip(good.signal, np.sign(good.rho), strict=True))
    result, chosen = [], {}
    for family, names in proposed.items():
        combinations_of_features = list(combinations(names, 2)) if family == 'stable_pair' else [(n,) for n in names]
        family_rules = [dict(family=family, rule=None, removed_fp=0, removed_tp=0, supporting_folds=0)]
        for features, percentile, scope in product(combinations_of_features, RATES, ('all', 'additional')):
            bounds = {}
            for item, subset in original.groupby('item'):
                if len(subset) < 12:
                    continue
                d = {f: float((subset[f]*directions[f]).quantile(percentile)) for f in features if subset[f].count() >= 12}
                if len(d) == len(features):
                    bounds[item] = d
            spec = dict(fields=list(features), directions={f: float(directions[f]) for f in features}, percentile=percentile,
                        scope=scope, bounds=bounds)
            sent = apply(past, spec)
            removed = past[past.anchor_73 & ~sent]
            family_rules.append(dict(family=family, rule=spec, removed_fp=int(removed.spike_label.eq(0).sum()),
                                     removed_tp=int(removed.spike_label.eq(1).sum()),
                                     supporting_folds=removed.loc[removed.spike_label.eq(0), 'analysis_period'].nunique()))
        result.extend(family_rules)
        eligible = [r for r in family_rules if not r['removed_tp'] and (r['supporting_folds'] >= 2 or r['rule'] is None)]
        chosen[family] = max(eligible, key=lambda row: (row['removed_fp'], row['supporting_folds']))
    return chosen, pd.DataFrame(result)


def apply(rows, rule):
    if rule is None:
        return rows.anchor_73.copy()
    low = np.ones(len(rows), dtype=bool)
    for feature in rule['fields']:
        limit = rows.item.map({it: cuts[feature] for it, cuts in rule['bounds'].items()})
        low &= (rows[feature] * rule['directions'][feature]).lt(limit).to_numpy()
    allowed = True if rule['scope'] == 'all' else ~rows[veto.BASE]
    return rows.anchor_73 & ~(allowed & low)


def audit(rows, active):
    return previous.counts(rows.assign(anchor_74=rows.anchor_73), active)


def interval(rows, feature, reps=499):
    # A sensitivity interval based on resampling 14-calendar-day blocks of paired alerts.
    ranked_rows = ranked(rows, (feature, 'spike_label'), controls=['item', 'analysis_period'])
    if ranked_rows.empty:
        return np.nan, np.nan
    labels = rows.loc[ranked_rows.index, DATE]
    code = ((labels - pd.Timestamp('2024-01-01')).dt.days // 14).to_numpy()
    arrays = [ranked_rows.loc[code == k, [feature, 'spike_label']].to_numpy() for k in np.unique(code)]
    if len(arrays) < 4:
        return np.nan, np.nan
    gen = np.random.default_rng(456)
    estimates = []
    for _ in range(reps):
        draw = np.concatenate([arrays[i] for i in gen.integers(len(arrays), size=len(arrays))])
        if (draw.std(axis=0) > 0).all():
            estimates.append(np.corrcoef(draw.T)[1, 0])
    return np.quantile(estimates, [.025, .975]) if estimates else (np.nan, np.nan)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('data', 'markets', 'market-update', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    raw = veto.read(a.data)
    market = veto.read(a.markets).rename(columns={'품목명': 'item'})
    scores = pd.read_csv(ARCHIVE / 'past_scores.csv', parse_dates=[DATE], float_precision='round_trip')
    hist = veto.read(RESULTS / 'window_preserve_true_alerts_v01/past_scores.csv')
    hist['future_date'] = pd.to_datetime(hist.future_date)
    past = hist.merge(scores[KEYS + ['direct_lr', 'hazard_hgb']], on=KEYS, validate='one_to_one')
    cfg = json.loads((ARCHIVE / 'protocol_before_test.json').read_text(encoding='utf-8'))['selected']['interval_direct']['spec']
    past = past.assign(anchor_73=previous.issue(past, cfg), analysis_period=past.fold)
    recovered = audit(past, past.anchor_73)[0]
    if [recovered[k] for k in ('n', 'fp', 'tp', 'detected', 'early')] != [832, 132, 68, 41, 3] or not past.future_date.lt(veto.START).all():
        raise ValueError('Past coverage differs from the 73-alarm protocol')
    past = add_scores(with_features(past, raw[raw[DATE].lt(veto.START)], market[market[DATE].lt(veto.START)]), 'past')
    fit_alerts = past[past.anchor_73].reset_index(drop=True)
    signals = (*LEADING, *BASE, *SCORES)
    old_rho = summary(fit_alerts, signals)
    old_rho.to_csv(a.out / 'past_signal_correlations.csv', index=False)
    score_correlation(fit_alerts).to_csv(a.out / 'past_score_correlations.csv', index=False)
    past.to_csv(a.out / 'past_features.csv', index=False)
    selected, grid = rules(past, old_rho)
    grid.to_csv(a.out / 'past_rules.csv', index=False)
    c.writejson(a.out / 'protocol_before_test.json', dict(days=[5, 9], gain=.20, selected=selected,
        last_calibration_outcome=past.future_date.max(), data=c.sha(a.data), past_market=c.sha(a.markets), code=c.sha(Path(__file__))))

    recent = veto.read(a.market_update).rename(columns={'품목명': 'item'})
    combined = pd.concat([market[market[DATE].lt(recent[DATE].min())], recent], ignore_index=True)
    archived = veto.read(ARCHIVE / 'test_decisions.csv')
    archived = archived.assign(anchor_73=archived.alert_interval_direct, analysis_period=archived[DATE].dt.to_period('Q').astype(str))
    test = add_scores(with_features(archived, raw[raw[DATE].le(archived[DATE].max())], combined), 'test')
    confirmed = test[test.anchor_73].reset_index(drop=True)
    results, paired = [], []
    baseline = audit(test, test.anchor_73)[0]
    if [baseline[k] for k in ('n', 'detected', 'early', 'fp', 'tp')] != [476, 36, 6, 73, 72]:
        raise ValueError('The earlier 73/72 reference does not reproduce')
    for method, info in dict(reference=dict(rule=None, removed_fp=0), **selected).items():
        sent = apply(test, info['rule'])
        stats, dates = audit(test, sent)
        results.append(dict(method=method, past_removed_fp=info['removed_fp'], **stats))
        paired.append(dates.assign(method=method))
        test[f'alert_{method}'] = sent
    pd.DataFrame(results).to_csv(a.out / 'test_summary.csv', index=False)
    pd.concat(paired).to_csv(a.out / 'test_first_alerts.csv', index=False)
    test.to_csv(a.out / 'test_decisions.csv', index=False)
    test_rho = summary(confirmed, signals)
    all_rhos = old_rho[['signal', 'rho', 'n', 'quarters_positive', 'quarters_negative']].merge(
        test_rho[['signal', 'rho', 'n']], on='signal', suffixes=('_past', '_test'), validate='one_to_one')
    bounds = pd.DataFrame([dict(signal=s, past_low=low, past_high=high, test_low=tl, test_high=th)
                          for s in signals for low, high in [interval(fit_alerts, s)] for tl, th in [interval(confirmed, s)]])
    all_rhos.merge(bounds, on='signal', validate='one_to_one').to_csv(a.out / 'correlations_past_and_test.csv', index=False)
    score_correlation(confirmed).to_csv(a.out / 'test_score_correlations.csv', index=False)
    print(pd.DataFrame(results).to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
