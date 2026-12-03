"""Analyze remaining false alerts and test past-only market composition gates."""

from itertools import product

import numpy as np
import pandas as pd

import tabpfn_calendar_combined_market_checks as combined
import tabpfn_calendar_market_followthrough as study


BASE = study.base
PREVIOUS = study.previous
DATE, TARGET = study.DATE, study.TARGET
OUT = combined.OUT.parent / 'calendar7_tabpfn_v3_market_composition_check_v01'
SCOPE = ('market_all', 'market_added', 'market_agreed')
MARGINS = (0., .05, .10)


def market_panel(weekly):
    raw = pd.read_csv(study.MARKETS, dtype={'day': str, 'market_code': str})
    raw = raw.loc[raw.item.eq(BASE.CROP)].copy()
    raw[DATE] = pd.to_datetime(raw.day, format='%Y%m%d')
    raw['price'] = raw.won / raw.kg.where(raw.kg.gt(0))
    px = raw.pivot(index=DATE, columns='market_code', values='price').reindex(weekly[DATE])
    qty = raw.pivot(index=DATE, columns='market_code', values='kg').reindex(weekly[DATE])
    qty = qty.where(qty.gt(0) & px.gt(0))
    weight = qty.div(qty.sum(axis=1), axis=0)
    panel = pd.DataFrame({
        'hhi': weight.pow(2).sum(axis=1, min_count=1),
        'largest_market_share': weight.max(axis=1),
        'top3_market_share': pd.Series(np.sort(weight.fillna(0).to_numpy(), axis=1)[:, -3:].sum(axis=1), index=px.index),
    })

    by_window = {'short': (px.shift(3), qty.shift(3)),
                 'week': (px.reindex(weekly.week_reference_date).set_axis(px.index),
                          qty.reindex(weekly.week_reference_date).set_axis(px.index))}
    changes = {}
    for label, (p0, q0) in by_window.items():
        comparable = px.gt(0) & p0.gt(0) & qty.gt(0) & q0.gt(0)
        p, b = px.where(comparable), p0.where(comparable)
        q, qb = qty.where(comparable), q0.where(comparable)
        w = q.div(q.sum(axis=1), axis=0)
        wb = qb.div(qb.sum(axis=1), axis=0)
        weights = (w + wb) / 2
        reference = (wb*b).sum(axis=1, min_count=1)
        within = (weights*(p-b)).div(reference, axis=0)
        mix = ((w-wb)*(p+b)/2).div(reference, axis=0)
        market_return = p / b - 1
        up5 = market_return.ge(.05).where(comparable)
        up = market_return.gt(0).where(comparable)
        volume_down = q.lt(qb).where(comparable)
        effects = within.sum(axis=1, min_count=1)
        shares = mix.sum(axis=1, min_count=1)
        size = effects.abs() + shares.abs()
        observed = comparable.sum(axis=1).where(lambda count: count > 0)
        np.testing.assert_allclose(effects + shares, (w*p).sum(axis=1, min_count=1)/reference-1, atol=1e-11)
        changes[label] = market_return
        panel[f'{label}_market_coverage'] = q.sum(axis=1, min_count=1)/qty.sum(axis=1, min_count=1)
        panel[f'{label}_mix_share'] = shares.abs()/size.where(size.gt(0))
        panel[f'{label}_mix_signed'] = shares
        panel[f'{label}_share_turnover'] = (w-wb).abs().sum(axis=1, min_count=1)/2
        panel[f'{label}_weighted_up'] = (weights*up).sum(axis=1, min_count=1)
        panel[f'{label}_weighted_up5'] = (weights*up5).sum(axis=1, min_count=1)
        panel[f'{label}_breadth_gap'] = panel[f'{label}_weighted_up5'] - up5.sum(axis=1, min_count=1)/observed
        panel[f'{label}_up_thin_share'] = ((up == True) & (volume_down == True)).sum(axis=1)/observed
        panel[f'{label}_price_iqr'] = market_return.quantile(.75, axis=1) - market_return.quantile(.25, axis=1)
        magnitude = within.abs()
        panel[f'{label}_top_market_contribution'] = magnitude.max(axis=1)/magnitude.sum(axis=1, min_count=1).where(lambda x: x > 0)
    common = changes['week'].notna() & changes['short'].notna()
    repeated_up = (changes['week'].gt(0) & changes['short'].gt(0))
    panel['persistent_market_breadth'] = (repeated_up & common).sum(axis=1)/common.sum(axis=1).where(lambda x: x > 0)
    panel['persistent_five_pct_breadth'] = (changes['week'].ge(.05) & changes['short'].ge(.05) & common).sum(axis=1)/common.sum(axis=1).where(lambda x: x > 0)
    return panel.reset_index()


def signals():
    market = ('week_within_market_price', 'week_median_return', 'week_fraction_up_five_pct', 'breadth_3',
              'median_return_3', 'within_3', 'week_weighted_up', 'week_weighted_up5', 'short_weighted_up5',
              'persistent_market_breadth', 'persistent_five_pct_breadth', 'week_up_thin_share', 'short_up_thin_share')
    composition = ('week_mix_share', 'short_mix_share', 'week_share_turnover', 'short_share_turnover',
                   'week_top_market_contribution', 'short_top_market_contribution', 'week_breadth_gap',
                   'short_breadth_gap', 'week_mix_signed', 'short_mix_signed', 'week_price_iqr', 'short_price_iqr',
                   'hhi', 'largest_market_share', 'top3_market_share')
    price = ('ret1', 'ret3', 'ret7', 'required_from_high', 'price_above_median', 'log_weekday_volume')
    rules = [BASE.Rule(f'{f}:{s:+}', family, ((f, s),)) for family, fields in (
        ('market', market), ('composition', composition), ('price', price)) for f in fields for s in (1, -1)]
    pairs = {
        'market_week_price_and_breadth': (('week_within_market_price', 1), ('week_fraction_up_five_pct', 1)),
        'market_depth_and_persistence': (('week_weighted_up5', 1), ('persistent_market_breadth', 1)),
        'market_persistence_and_volume': (('persistent_five_pct_breadth', 1), ('week_up_thin_share', 1)),
        'market_price_and_turnover': (('week_within_market_price', 1), ('week_share_turnover', -1)),
        'market_breadth_and_turnover': (('week_fraction_up_five_pct', 1), ('week_share_turnover', -1)),
        'market_breadth_and_mix': (('week_weighted_up5', 1), ('week_mix_share', -1)),
        'market_price_and_mix': (('week_within_market_price', 1), ('week_mix_share', -1)),
        'market_breadth_and_concentration': (('persistent_market_breadth', 1), ('week_top_market_contribution', -1)),
        'market_price_and_concentration': (('week_within_market_price', 1), ('top3_market_share', -1)),
        'market_median_and_concentration': (('week_median_return', 1), ('week_top_market_contribution', -1)),
        'market_persistence_and_price_headroom': (('persistent_market_breadth', 1), ('required_from_high', -1)),
        'market_week_price_and_day_flow': (('week_within_market_price', 1), ('short_mix_signed', -1)),
        'market_price_and_tab': (('week_within_market_price', 1), (f'{BASE.TABPFN}_score', 1)),
    }
    for label, fields in pairs.items():
        for op in ('mean', 'min', 'max'):
            rules.append(BASE.Rule(f'{label}/{op}', 'combined', fields, op))
    return rules


def replay_anchor(past, test, older, prior_archive, prior_rules, audit_rules, saved, year):
    def aligned(frame):
        return frame.reindex(test[DATE]).set_axis(test.index)

    study.original_alerts(past, test, aligned(older), aligned(prior_archive), prior_rules, audit_rules, year)
    checks = {rule.name: rule for rule in study.signal_plans()}
    for label, (_, scope, training, name) in combined.CHECKS.items():
        rule = checks[name]
        historical = BASE.score_matrix(past.loc[past.tab], past, [rule])
        forecast = BASE.score_matrix(past.loc[past.tab], test, [rule])
        limit, support = study.cutoffs(past, historical, training, combined.MARGIN)
        row = saved.loc[year, label]
        np.testing.assert_allclose(limit[0], row.cutoff, rtol=0, atol=1e-15)
        assert row.prior_hits == support
        past[label] = past.base99 & ~(past[scope] & (historical[:, 0] < limit[0]))
        test[label] = test.base99 & ~(test[scope] & (forecast[:, 0] < limit[0]))
    for frame in (past, test):
        frame['base94'] = frame.restored_median & frame.all_breadth
        frame['market_all'] = frame.base94
        frame['market_added'] = frame.base94 & ~frame.lgb
        frame['market_agreed'] = frame.base94 & frame.lgb


def fit_limits(past, scores, scope, margin):
    use = (past[scope] & past.spike_label.eq(1)).to_numpy()
    if use.sum() < 3:
        return np.full(scores.shape[1], -np.inf), int(use.sum())
    limits = scores[use].min(axis=0)
    return np.where(np.isfinite(limits), limits-margin, -np.inf), int(use.sum())


def fit_rules(past, test, rules, year):
    record = []
    parts = []
    known = past.loc[past.base94]
    known_evidence = BASE.score_matrix(known, past, rules)
    test_evidence = BASE.score_matrix(known, test, rules)
    outgoing = {'base94': test.base94.to_numpy()}
    identity = outgoing['base94']
    for q in sorted(past[DATE].dt.quarter.unique()):
        held = past.loc[past[DATE].dt.quarter.eq(q)]
        train = past.loc[~past[DATE].dt.quarter.eq(q)]
        reference = train.loc[train.base94]
        parts.append((train, BASE.score_matrix(reference, train, rules), held, BASE.score_matrix(reference, held, rules)))
    for scope, margin in product(SCOPE, MARGINS):
        limits, support = fit_limits(past, known_evidence, scope, margin)
        inside = (known_evidence < limits) & past[scope].to_numpy()[:, None]
        assert not inside[past.spike_label.eq(1).to_numpy()].any()
        fit_fp = inside.sum(axis=0)
        cv_fp, cv_tp = np.zeros(len(rules), dtype=int), np.zeros(len(rules), dtype=int)
        for train, a, held, b in parts:
            trial, _ = fit_limits(train, a, scope, margin)
            clipped = (b < trial) & held[scope].to_numpy()[:, None]
            true = held.spike_label.eq(1).to_numpy()
            cv_fp += clipped[~true].sum(axis=0)
            cv_tp += clipped[true].sum(axis=0)
        eligible = [i for i, rule in enumerate(rules) if fit_fp[i] and cv_fp[i] and not cv_tp[i]]
        choices = {}
        for family in ['any', 'market', 'composition', 'combined']:
            valid = [i for i in eligible if family == 'any' or rules[i].family == family]
            i = min(valid, key=lambda j: (-cv_fp[j], -fit_fp[j], len(rules[j].inputs), j)) if valid else None
            choices[f'quarter_recheck/{scope}/{margin:g}/{family}'] = i
        choices.update({f'fixed/{scope}/{margin:g}/{rule.name}': i for i, rule in enumerate(rules)})
        for name, i in choices.items():
            if i is None:
                outgoing[name] = identity.copy()
                row = dict(rule='keep all', cutoff=np.nan, past_cv_false=0, past_cv_true=0, past_fit_false=0)
            else:
                outgoing[name] = identity & ~(test[scope].to_numpy() & (test_evidence[:, i] < limits[i]))
                row = dict(rule=rules[i].name, cutoff=limits[i], past_cv_false=cv_fp[i], past_cv_true=cv_tp[i], past_fit_false=fit_fp[i])
            record.append(dict(year=year, method=name, last_past_target=past.resolved_at.max(), prior_hits=support, **row))

    sets = {
        'same_market_moves': ['week_within_market_price', 'week_median_return', 'week_fraction_up_five_pct',
                              'week_weighted_up5', 'persistent_market_breadth', 'week_up_thin_share'],
        'market_composition': ['week_mix_share', 'short_mix_share', 'week_share_turnover', 'short_share_turnover',
                               'week_top_market_contribution', 'week_breadth_gap', 'hhi', 'top3_market_share'],
        'both': ['week_within_market_price', 'week_fraction_up_five_pct', 'persistent_market_breadth',
                 'week_mix_share', 'week_share_turnover', 'week_top_market_contribution', 'top3_market_share'],
    }
    for scope, group in product(SCOPE, sets):
        mask, limit = PREVIOUS.logistic_veto(past, test, scope, sets[group])
        name = f'logistic/{scope}/{group}'
        outgoing[name] = identity & ~mask
        record.append(dict(year=year, method=name, rule=group, last_past_target=past.resolved_at.max(), cutoff=limit))
    return pd.DataFrame(outgoing, index=test.index), record


def dominance(a, b):
    if not len(a) or not len(b):
        return np.nan
    delta = a[:, None] - b
    return float(np.mean((delta > 0) + .5*(delta == 0)))


def diagnostics(test):
    alerts = test.loc[test.base94].copy()
    alerts['actual_return_7d_pct'] = 100*(alerts[TARGET]/alerts.origin_price - 1)
    fields = {
        'week_within_market_price': '약 일주일간 동일 시장 내 가격 변화 기여',
        'week_median_return': '약 일주일간 시장별 가격 변화율 중앙값',
        'week_fraction_up_five_pct': '약 일주일간 5% 이상 오른 시장의 비율',
        'persistent_market_breadth': '최근 3거래일과 약 일주일 모두 가격이 오른 시장 비율',
        'week_weighted_up5': '약 일주일간 5% 이상 오른 시장의 거래량 가중 비율',
        'week_up_thin_share': '약 일주일간 가격이 오르고 물량은 감소한 시장 비율',
        'week_mix_share': '약 일주일간 시장별 가격 효과와 비중 효과 중 비중 효과의 절대 비율',
        'short_mix_share': '최근 3거래일 시장별 가격 효과와 비중 효과 중 비중 효과의 절대 비율',
        'week_mix_signed': '약 일주일간 시장 거래 비중 변화의 가격 기여',
        'week_share_turnover': '약 일주일간 시장 간 이동한 거래 비중',
        'short_share_turnover': '최근 3거래일 시장 간 이동한 거래 비중',
        'week_top_market_contribution': '동일 시장 가격 변화 기여 중 최대 시장의 절대 비율',
        'top3_market_share': '상위 3개 시장의 당일 거래 비중',
    }
    tp = alerts.spike_label.eq(1)
    first = alerts.loc[tp].drop_duplicates('run_id').index
    result = []
    for key, title in fields.items():
        values = 100*alerts[key]
        a, b, initial = values[tp].dropna(), values[~tp].dropna(), values.loc[first].dropna()
        by_year = []
        for _, group in alerts.groupby(alerts[DATE].dt.year):
            y = group.spike_label.eq(1)
            by_year.append(dominance(values.loc[group.index[y]].dropna().to_numpy(), values.loc[group.index[~y]].dropna().to_numpy()))
        result.append(dict(feature=key, description=title, tp_n=len(a), fp_n=len(b), tp_median=a.median(), fp_median=b.median(),
                           first_alert_median=initial.median(), tp_q25=a.quantile(.25), tp_q75=a.quantile(.75),
                           fp_q25=b.quantile(.25), fp_q75=b.quantile(.75), within_year_rank_concordance=np.nanmean(by_year)))
    alerts[[DATE, 'target_date', 'spike_label', 'run_id', 'actual_return_7d_pct', *fields]].to_csv(OUT/'case_comparison.csv', index=False)
    table = pd.DataFrame(result)
    table.to_csv(OUT/'market_feature_comparison.csv', index=False)
    return table


def main():
    weekly = study.market_inputs()
    panel = PREVIOUS.augment(BASE.load_panel()).merge(weekly, on=[DATE, 'item'], validate='one_to_one').merge(
        market_panel(weekly), on=DATE, validate='one_to_one')
    source = combined.OUT
    originals = pd.read_csv(source/'evaluation_decisions.csv.gz', parse_dates=[DATE,'target_date']).set_index(DATE)
    cutoffs = pd.read_csv(source/'prior_year_cutoffs.csv', float_precision='round_trip').set_index(['year','check'])
    audit = pd.read_csv(BASE.OUT/'evaluation_decisions.csv.gz', usecols=[DATE,'alert_tab','alert_lgb'], parse_dates=[DATE]).set_index(DATE)
    ref = pd.read_csv(PREVIOUS.OUT/'evaluation_decisions.csv.gz', usecols=[DATE,'alert_prior_104',f'alert_{study.RESCUE}',f'alert_{study.REFERENCE}'],
                      parse_dates=[DATE]).set_index(DATE)
    prior_rules = pd.read_csv(PREVIOUS.OUT/'past_year_rules.csv', float_precision='round_trip')
    audit_rules = pd.read_csv(BASE.OUT/'past_year_rules.csv', float_precision='round_trip')
    rules = signals()
    OUT.mkdir(exist_ok=False)
    BASE.write_json(OUT/'protocol.json', dict(
        outcome='Observed price exactly seven calendar days ahead is at least 120% of the issue-date price.',
        calibration='Recompute the locked 94-alert policy using the preceding year. Fit any removal threshold and choose rechecked rules solely using resolved data within that year.',
        benchmark='Same 1495 issue dates, 54 detected episodes, 85 dated hits, 94 false alerts.',
        scope=SCOPE, margins=MARGINS, checks=[rule.__dict__ for rule in rules],
        primary='quarter_recheck/market_all/0.05/any',
        interpretation='Retrospective comparison. Diagnostics across evaluation years are calculated after applying the past-only rules.',
    ))

    pieces, decisions, logs = [], [], []
    for year in range(2022, 2027):
        start = pd.Timestamp(year, 1, 1)
        past = panel.loc[panel[DATE].dt.year.eq(year-1) & panel.resolved_at.lt(start)].copy()
        test = panel.loc[panel[DATE].dt.year.eq(year)].copy()
        assert past.resolved_at.max() < start <= test[DATE].min()
        replay_anchor(past, test, audit, ref, prior_rules, audit_rules, cutoffs, year)
        saved = originals.reindex(test[DATE]).set_axis(test.index)
        for col, alias in [('target_date','target_date'),('spike_label','spike_label'),('run_id','run_id'),('base94','combined')]:
            np.testing.assert_array_equal(test[col], saved[alias])
        flags, rows = fit_rules(past, test, rules, year)
        pieces.append(test)
        decisions.append(flags)
        logs.extend(rows)
        print(f'{year}: {len(past)} prior-year and {len(test)} evaluation dates', flush=True)

    test, flags = pd.concat(pieces), pd.concat(decisions)
    np.testing.assert_array_equal(test[DATE], originals.index)
    assert (flags.to_numpy() <= flags.base94.to_numpy()[:, None]).all()
    true = test.spike_label.eq(1)
    assert int((test.base94 & true).sum()) == 85 and int((test.base94 & ~true).sum()) == 94
    result = BASE.metrics(test.assign(tab=test.base94), flags)
    total = result.loc[result.year.eq('all')].copy()
    total['passes_target'] = total.kept.eq(54) & total.later_first.eq(0) & total.tp.eq(85) & total.fp.lt(94)
    total = total.sort_values(['passes_target','lost','fp','tp'], ascending=[False, True, True, False])
    total.to_csv(OUT/'overall_metrics.csv', index=False)
    result.to_csv(OUT/'metrics.csv', index=False)
    pd.DataFrame(logs).to_csv(OUT/'past_year_rules.csv', index=False)
    pd.concat([test[[DATE,'target_date','spike_label','run_id']], flags.add_prefix('alert_')], axis=1).to_csv(
        OUT/'evaluation_decisions.csv.gz', index=False)
    print(diagnostics(test)[['feature','tp_median','fp_median','first_alert_median','within_year_rank_concordance']].round(3).to_string(index=False), flush=True)
    print(total.loc[total.method.isin(['base94','quarter_recheck/market_all/0.05/any'])].to_string(index=False), flush=True)
    print(total.loc[total.tp.eq(85)].head(12).to_string(index=False), flush=True)
    print('Qualifying rules:', int(total.passes_target.sum()), flush=True)


if __name__ == '__main__':
    main()
