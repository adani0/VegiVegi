"""Check same-market price follow-through without changing the frozen 99-alert rule."""

from itertools import product

import numpy as np
import pandas as pd

import tabpfn_calendar_alert_audit as base
import tabpfn_calendar_alert_retention as previous
from evaluate_calendar_cascade import DATE, INPUTS, TARGET
from window_market_breadth import MARKET, PRICE, VOLUME, market_features


OUT = previous.OUT.parent / 'calendar7_tabpfn_v3_market_followthrough_v01'
MARKETS = INPUTS.parent / 'at_four_crop_origin_weather_v01/market_daily.csv.gz'
REFERENCE = 'check_rescued/added/0.05/low_price_and_market_mix:mean/2/low_price_and_market_mix:mean'
RESCUE = 'rescue/tab_and_mix:mean/0.75'
SCOPES = ('restored', 'added', 'all')
TRAIN_SCOPES = ('past_added_hits', 'past_all_hits', 'past_rescue_like_hits')
MARGINS = (0., .05)


def market_inputs():
    national = pd.read_csv(INPUTS/f'{base.CROP}_release.csv.gz', usecols=[DATE, 'item'], parse_dates=[DATE])
    raw = pd.read_csv(MARKETS, dtype={'market_code': str, 'day': str})
    raw = raw.loc[raw.item.eq(base.CROP)].copy()
    raw[DATE] = pd.to_datetime(raw.day, format='%Y%m%d')
    raw[PRICE] = raw.won / raw.kg.where(raw.kg.gt(0))
    raw = raw.rename(columns={'market_code': MARKET, 'kg': VOLUME})
    assert not raw.duplicated([DATE, MARKET]).any()
    lag_days = tuple(range(7, 15))
    panel = market_features(raw, national, lags=(5,), calendar_lags=lag_days)
    dates = pd.DatetimeIndex(national[DATE]).sort_values()
    eligible = dates.get_indexer(dates-pd.Timedelta(days=7), method='pad')
    references = dates.take(eligible).where(eligible >= 0)
    lag = (dates-references).days
    panel['week_reference_date'] = references.where(lag <= 14)
    panel['week_reference_days'] = lag.where(lag <= 14)
    fields = ['within_market_price', 'median_return', 'fraction_up', 'fraction_up_five_pct', 'mix',
              'common_markets', 'share_of_current_volume_matched', 'share_of_prior_volume_matched']
    for col in fields:
        panel['week_'+col] = np.nan
        for day in lag_days:
            use = panel.week_reference_days.eq(day)
            panel.loc[use, 'week_'+col] = panel.loc[use, f'{col}_{day}d']
    panel['week_market_minus_mix'] = panel.week_within_market_price - panel.week_mix.abs()
    panel['week_market_minus_short_market'] = panel.week_within_market_price - panel.within_market_price_5
    panel['week_median_less_short_trend'] = panel.week_median_return - panel.median_return_5
    columns = [name for name in panel.columns if name.startswith('week_') or name.endswith('_5')]
    return panel[[DATE, 'item', *columns]]


def signal_plans():
    single = ['week_within_market_price', 'week_median_return', 'week_fraction_up', 'week_fraction_up_five_pct',
              'week_market_minus_mix', 'week_market_minus_short_market', 'week_median_less_short_trend',
              'within_market_price_5', 'median_return_5', 'fraction_up_5', 'fraction_up_five_pct_5',
              'within_market_price_7d', 'breadth_3', 'median_return_3', 'within_3', 'ret7', 'ret1',
              f'{base.TABPFN}_score', 'FNO_score', 'LightGBM_score']
    rules = [base.Rule(field, 'weekly' if field.startswith('week_') else 'other', ((field, 1),)) for field in single]
    groups = {
        'week_price_and_breadth': ('week_within_market_price', 'week_fraction_up_five_pct'),
        'week_price_and_median': ('week_within_market_price', 'week_median_return'),
        'week_median_and_breadth': ('week_median_return', 'week_fraction_up_five_pct'),
        'week_same_market_consensus': ('week_within_market_price', 'week_median_return', 'week_fraction_up_five_pct'),
        'week_and_recent_breadth': ('week_fraction_up_five_pct', 'breadth_3'),
        'week_and_recent_median': ('week_median_return', 'median_return_3'),
        'week_and_recent_price': ('week_within_market_price', 'within_3'),
        'week_and_5trades_price': ('week_within_market_price', 'within_market_price_5'),
        'week_price_and_tab': ('week_within_market_price', f'{base.TABPFN}_score'),
        'week_median_and_tab': ('week_median_return', f'{base.TABPFN}_score'),
        'week_price_and_current_rise': ('week_within_market_price', 'ret1'),
        'week_breadth_and_current_rise': ('week_fraction_up_five_pct', 'ret1'),
    }
    for label, group in groups.items():
        for op in ('mean', 'min', 'max'):
            rules.append(base.Rule(f'{label}/{op}', 'weekly', tuple((field, 1) for field in group), op))
    return rules


def original_alerts(past, query, archived, prior_archive, prior_rules, audit_rules, year):
    """Reproduce baseline and bridge decisions using their archived annual cutoffs."""
    flags, cuts = base.calibrated_alerts(past, query, models=base.MODELS, pairs=base.PAIRS)
    cuts = {row['model']: row for row in cuts}
    for alias, score in [('tab', base.TABPFN), ('lgb', 'LightGBM')]:
        name = 'FNO -> '+score
        row = cuts[name]
        past[alias] = past.FNO_score.ge(row['first_cut']) & past[f'{score}_score'].ge(row['second_cut'])
        query[alias] = flags[name]
        np.testing.assert_array_equal(query[alias], archived.loc[query.index, f'alert_{alias}'])

    year_log = prior_rules.loc[prior_rules.year.eq(year)].set_index('method')
    old_rule = audit_rules.loc[audit_rules.year.eq(year) & audit_rules.method.eq(previous.OLD_104)].iloc[0]
    old_rules = {rule.name: rule for rule in base.candidates()}
    saved_signals, _, by_name = previous.plans()
    rescue = saved_signals[by_name['tab_and_mix:mean']]
    confirmation = saved_signals[by_name['low_price_and_market_mix:mean']]
    source = past.loc[past.tab]
    for part in (past, query):
        part['tab_added'] = part.tab & ~part.lgb
        if old_rule.rule == 'keep all':
            part['prior_104'] = part.tab
        else:
            x = base.score_matrix(source, part, [old_rules[old_rule.rule]])[:, 0]
            part['prior_104'] = part.tab & ~(part.tab_added & (x < old_rule.cutoff))
        bridge, extra = base.score_matrix(source, part, [rescue, confirmation]).T
        bridge_cut = year_log.loc[RESCUE, 'confirmation_cut']
        extra_cut = year_log.loc[REFERENCE, 'confirmation_cut']
        part['bridge_strength'] = bridge
        part['rescued'] = part.prior_104 | (part.tab & np.isfinite(bridge) & (bridge >= bridge_cut))
        part['base99'] = part.rescued & ~(part.tab_added & (extra < extra_cut))
        part['restored'] = part.base99 & ~part.prior_104
        part['added'] = part.base99 & ~part.lgb
        part['all'] = part.base99
    for col, ref in [('prior_104', 'alert_prior_104'), ('rescued', f'alert_{RESCUE}'), ('base99', f'alert_{REFERENCE}')]:
        np.testing.assert_array_equal(query[col], prior_archive.loc[query.index, ref])


def calibration_hits(known, training_scope):
    if training_scope == 'past_all_hits':
        return known.tab & known.spike_label.eq(1)
    tab_added = known.tab_added & known.spike_label.eq(1)
    if training_scope == 'past_rescue_like_hits':
        scored = known.loc[known.tab_added & np.isfinite(known.bridge_strength), 'bridge_strength']
        if len(scored) < 5:
            return tab_added
        return tab_added & known.bridge_strength.ge(scored.quantile(.50))
    return tab_added


def cutoffs(past, evidence, target_scope, margin):
    use = calibration_hits(past, target_scope).to_numpy()
    if use.sum() < 3:
        return np.full(evidence.shape[1], -np.inf), int(use.sum())
    limits = evidence[use].min(axis=0)
    cuts = np.where(np.isfinite(limits), limits-margin, -np.inf)
    assert not (evidence[use] < cuts).any()
    return cuts, int(use.sum())


def fit_checks(past, query, rules, year):
    known = past.loc[past.tab]
    past_evidence = base.score_matrix(known, past, rules)
    next_evidence = base.score_matrix(known, query, rules)
    scope_masks = {scope: query[scope].to_numpy() for scope in SCOPES}
    decisions = {'base99': query.base99.to_numpy(), 'tab': query.tab.to_numpy(), 'lgb': query.lgb.to_numpy()}
    records = []

    # Selection within the preceding year uses held-out quarters. The same data
    # can also fit the final cutoff for each predeclared single-signal comparison.
    by_quarter = []
    for quarter in sorted(past[DATE].dt.quarter.unique()):
        train = past.loc[~past[DATE].dt.quarter.eq(quarter)]
        validation = past.loc[past[DATE].dt.quarter.eq(quarter)]
        ref = train.loc[train.tab]
        by_quarter.append((train, base.score_matrix(ref, train, rules), validation, base.score_matrix(ref, validation, rules)))

    for training, margin in product(TRAIN_SCOPES, MARGINS):
        cuts, support = cutoffs(past, past_evidence, training, margin)
        fit_removed = past_evidence < cuts
        fp = (fit_removed & (past.tab_added & past.spike_label.eq(0)).to_numpy()[:, None]).sum(axis=0)
        cv_fp, cv_tp = np.zeros(len(rules), dtype=int), np.zeros(len(rules), dtype=int)
        for train, a, val, b in by_quarter:
            fold_limits, _ = cutoffs(train, a, training, margin)
            removed = (b < fold_limits) & val.tab_added.to_numpy()[:, None]
            cv_fp += removed[val.spike_label.eq(0).to_numpy()].sum(axis=0)
            cv_tp += removed[val.spike_label.eq(1).to_numpy()].sum(axis=0)

        candidates = [i for i, rule in enumerate(rules) if rule.family == 'weekly' and fp[i] and cv_fp[i] and cv_tp[i] == 0]
        preferred = min(candidates, key=lambda i: (-cv_fp[i], -fp[i], len(rules[i].inputs), i)) if candidates else None
        for scope in SCOPES:
            policy = f'previous_quarter_recheck/{scope}/{training}/{margin:g}'
            selected = decisions['base99'].copy()
            if preferred is not None:
                selected &= ~(scope_masks[scope] & (next_evidence[:, preferred] < cuts[preferred]))
            decisions[policy] = selected
            records.append(dict(year=year, method=policy, rule=rules[preferred].name if preferred is not None else 'keep all',
                                last_past_target=past.resolved_at.max(), past_support=support,
                                cutoff=cuts[preferred] if preferred is not None else np.nan,
                                past_cv_removed_true=cv_tp[preferred] if preferred is not None else 0,
                                past_cv_removed_false=cv_fp[preferred] if preferred is not None else 0))
            for i, rule in enumerate(rules):
                method = f'fixed/{scope}/{training}/{margin:g}/{rule.name}'
                decisions[method] = decisions['base99'] & ~(scope_masks[scope] & (next_evidence[:, i] < cuts[i]))
                records.append(dict(year=year, method=method, rule=rule.name, last_past_target=past.resolved_at.max(),
                                    past_support=support, cutoff=cuts[i], past_cv_removed_true=cv_tp[i],
                                    past_cv_removed_false=cv_fp[i]))
    return pd.DataFrame(decisions, index=query.index), records


def compare_cases(test):
    cases = test.loc[test.restored].copy()
    assert len(cases) == 4 and cases.spike_label.sum() == 2
    cases['actual_7d_pct'] = 100 * (cases[TARGET]/cases.origin_price - 1)
    cases['near_past_3trade_median_pct'] = 100 * cases.median_return_3
    for field in ('week_within_market_price', 'week_median_return', 'week_fraction_up', 'week_fraction_up_five_pct',
                  'within_market_price_5', 'median_return_5', 'fraction_up_five_pct_5', 'mix_3'):
        cases[f'{field}_pct'] = 100 * cases[field]
    cols = [DATE, 'target_date', 'spike_label', 'actual_7d_pct', 'week_reference_date', 'week_reference_days',
            'week_common_markets', 'near_past_3trade_median_pct', 'week_within_market_price_pct', 'week_median_return_pct',
            'week_fraction_up_pct', 'week_fraction_up_five_pct_pct', 'within_market_price_5_pct', 'median_return_5_pct',
            'fraction_up_five_pct_5_pct', 'mix_3_pct', f'{base.TABPFN}_score', 'FNO_score', 'LightGBM_score']
    cases[cols].to_csv(OUT/'restored_alert_comparison.csv', index=False)
    print(cases[cols].round(3).to_string(index=False), flush=True)


def main():
    panel = previous.augment(base.load_panel()).merge(market_inputs(), on=[DATE, 'item'], validate='one_to_one')
    old = pd.read_csv(previous.OUT/'evaluation_decisions.csv.gz', parse_dates=[DATE]).set_index(DATE)
    audit = pd.read_csv(base.OUT/'evaluation_decisions.csv.gz', parse_dates=[DATE]).set_index(DATE)
    prior_rules = pd.read_csv(previous.OUT/'past_year_rules.csv', float_precision='round_trip')
    audit_rules = pd.read_csv(base.OUT/'past_year_rules.csv', float_precision='round_trip')
    rules = signal_plans()

    OUT.mkdir(exist_ok=False)
    base.write_json(OUT/'protocol.json', dict(
        reference=REFERENCE, target='Observed price exactly 7 calendar days later at least 20% higher.',
        input_reference='Prefer exactly -7 calendar days. If no trade exists, use the latest trading day at or before -7, at most -14. No outcome dates are filled.',
        market='Separate changes in prices at the same markets from changes in those markets’ shares of national volume.',
        comparison='Only remove alerts from the fixed 99-false-alert policy. Primary scope is four alerts restored by the prior policy; broader scope is a separate sensitivity check.',
        calibration='Each evaluation year uses only resolved rows of the immediately preceding year. Calibrate to preserve the specified group of prior positive alerts and compare quarter rechecks inside that year.',
        primary='previous_quarter_recheck/restored/past_added_hits/0.05',
        scopes=SCOPES, training_scopes=TRAIN_SCOPES, margins=MARGINS,
        signals=[rule.__dict__ for rule in rules],
    ))

    observed, decisions, rules_log = [], [], []
    for year in range(2022, 2027):
        start = pd.Timestamp(year, 1, 1)
        past = panel.loc[panel[DATE].dt.year.eq(year-1) & panel.resolved_at.lt(start)].copy()
        query = panel.loc[panel[DATE].dt.year.eq(year)].copy()
        assert past.resolved_at.max() < query[DATE].min()
        audit_year = audit.reindex(query[DATE]).set_axis(query.index)
        old_year = old.reindex(query[DATE]).set_axis(query.index)
        original_alerts(past, query, audit_year, old_year, prior_rules, audit_rules, year)
        alerts, details = fit_checks(past, query, rules, year)
        observed.append(query)
        decisions.append(alerts)
        rules_log.extend(details)
        print(f'{year}: {len(past)} prior dates, {len(query)} evaluated dates', flush=True)

    test, alerts = pd.concat(observed), pd.concat(decisions)
    assert len(test) == len(old) == 1495
    np.testing.assert_array_equal(test[DATE], old.index)
    for field in ['spike_label','run_id']:
        np.testing.assert_array_equal(test[field], old[field])
    assert (alerts.drop(columns=['tab', 'lgb']).to_numpy() <= alerts.base99.to_numpy()[:, None]).all()
    results = base.metrics(test, alerts)
    total = results.loc[results.year.eq('all')].copy()
    anchor = total.loc[total.method.eq('base99')].iloc[0]
    assert (anchor.episodes, anchor.tp, anchor.fp) == (54, 85, 99)
    total['passes_target'] = total.kept.eq(54) & total.later_first.eq(0) & total.tp.eq(85) & total.fp.lt(99)
    total.sort_values(['passes_target','lost','fp','tp'], ascending=[False, True, True, False]).to_csv(OUT/'overall_metrics.csv', index=False)
    results.to_csv(OUT/'metrics.csv', index=False)
    pd.DataFrame(rules_log).to_csv(OUT/'past_year_rules.csv', index=False)
    pd.concat([test[[DATE,'target_date','spike_label','run_id','restored']], alerts.add_prefix('alert_')], axis=1).to_csv(
        OUT/'evaluation_decisions.csv.gz', index=False)
    compare_cases(test)
    print(total.loc[total.method.isin(['base99', 'previous_quarter_recheck/restored/past_added_hits/0.05'])].to_string(index=False), flush=True)
    subset = total.loc[total.method.str.contains('/restored/') & total.tp.eq(85)].sort_values('fp')
    print(subset.head(14).to_string(index=False), flush=True)
    print('Any-scope qualifying variants:', int(total.passes_target.sum()), flush=True)


if __name__ == '__main__':
    main()
