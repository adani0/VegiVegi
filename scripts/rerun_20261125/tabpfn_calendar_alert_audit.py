"""Audit added TabPFN-3 alerts and replay prior-year-only confirmation rules."""

from dataclasses import dataclass
import json

import numpy as np
import pandas as pd

from calendar_price_error_analysis import PRICE
from compare_calendar_cascade_pairs import ORIGINAL, OUT as SUPPORT, calibrated_alerts
from evaluate_calendar_cascade import DATE, INPUTS, OUT as BASE, TARGET
from tabpfn_calendar_cascade import CROP, FOLDS, OUT as TAB_OUT, TABPFN, write_json


OUT = TAB_OUT.parent / 'calendar7_tabpfn_v3_alert_audit_v01'
CASCADE = f'FNO -> {TABPFN}'
MODELS = ['FNO', 'LightGBM', TABPFN]
PAIRS = [('FNO', 'LightGBM'), ('FNO', TABPFN)]
VOTES = ['CatBoost_score', 'ExtraTrees_score', 'LogisticRegression_score']
SCOPES = ['added', 'all']
TREATMENTS = {
    'past_quarter_recheck': ('cv', 'episodes', .05),
    'past_episode_retention': ('fit', 'episodes', 0.),
    'past_alert_retention': ('fit', 'dates', 0.),
}
FEATURES = {
    'scores': [f'{TABPFN}_score', 'FNO_score', 'LightGBM_score', *VOTES],
    'price': ['ret1', 'ret3', 'ret7', 'ret14', 'price_above_median', 'price_acceleration',
              'required_from_high', 'required_in_weekly_mad', 'weekly_mad', 'recent_range', 'supported_trend'],
    'volume': ['log_weekday_volume', 'log_volume_28', 'log_volume_change', 'price_jump_on_thin_volume'],
    'market': ['breadth_3', 'within_3', 'within_market_price_7d', 'median_return_3',
               'fraction_up_five_pct_1', 'fraction_up_five_pct_7d', 'mix_size_3', 'mix_size_7d', 'within_less_mix'],
}
DIAGNOSTICS = {
    '최근 3거래일 전국가격 변화율(%)': ('ret3', 'percent_log'),
    '최근 7달력일 전국가격 변화율(%)': ('ret7', 'percent_log'),
    '급등 목표가의 최근 고점 대비 거리(%)': ('required_from_high', 'percent_log'),
    '평소 같은 요일 대비 거래량(%)': ('log_weekday_volume', 'ratio_log'),
    '최근 28거래일 대비 거래량(%)': ('log_volume_28', 'ratio_log'),
    '최근 3일 가격이 오른 시장 비율(%)': ('breadth_3', 'percent'),
    '최근 3일 시장 내 가격 변화 기여(%)': ('within_3', 'percent'),
    '최근 3일 시장 비중 변화 기여 절댓값(%)': ('mix_size_3', 'percent'),
    '최근 7일 시장 내 가격 변화 기여(%)': ('within_market_price_7d', 'percent'),
    '최근 7일 5% 이상 오른 시장 비율(%)': ('fraction_up_five_pct_7d', 'percent'),
    'TabPFN-3 점수': (f'{TABPFN}_score', 'identity'),
    'FNO 점수': ('FNO_score', 'identity'),
    'LightGBM 점수': ('LightGBM_score', 'identity'),
}


@dataclass(frozen=True)
class Rule:
    name: str
    family: str
    inputs: tuple
    operation: str = 'mean'


def candidates():
    rules = []
    for family, fields in FEATURES.items():
        for field in fields:
            for direction in ((1,) if family == 'scores' else (1, -1)):
                rules.append(Rule(f'{field}:{direction:+}', family, ((field, direction),)))
    tab = f'{TABPFN}_score'
    for group in [('FNO_score', tab), (tab, 'LightGBM_score'), (*VOTES,),
                  ('FNO_score', tab, 'LightGBM_score'), (tab, *VOTES)]:
        rules.append(Rule('mean:'+'+'.join(group), 'scores', tuple((field, 1) for field in group)))
    rules.append(Rule('median:three supporting models', 'scores', tuple((field, 1) for field in VOTES), 'median'))
    combinations = [
        (('within_3', 1), ('breadth_3', 1)), (('within_market_price_7d', 1), ('fraction_up_five_pct_7d', 1)),
        (('within_3', 1), ('mix_size_3', -1)), (('ret3', 1), ('log_weekday_volume', 1)),
        (('ret3', -1), ('required_from_high', -1)), (('ret7', -1), ('required_from_high', -1)),
        (('required_from_high', -1), ('within_3', 1)), (('supported_trend', 1), ('breadth_3', 1)),
        ((tab, 1), ('within_3', 1)), ((tab, 1), ('mix_size_3', -1)),
        ((tab, 1), ('required_from_high', -1)), ((tab, 1), ('log_weekday_volume', 1)),
        (('FNO_score', 1), ('supported_trend', 1)),
    ]
    for parts in combinations:
        for operation in ('min', 'max', 'mean'):
            name = operation+':'+ '+'.join(f'{field}:{direction:+}' for field, direction in parts)
            rules.append(Rule(name, 'combined', parts, operation))
    return rules


def load_panel():
    dates = [DATE, 'target_date', 'resolved_at']
    base = pd.read_csv(BASE / f'{CROP}_scores.csv.gz', parse_dates=dates, float_precision='round_trip')
    shared = [*dates, 'spike_label', 'FNO_score', 'LightGBM_score']
    support = pd.read_csv(SUPPORT / f'{CROP}_scores.csv.gz', usecols=[*shared, *VOTES], parse_dates=dates,
                          float_precision='round_trip')
    pd.testing.assert_frame_equal(base[shared], support[shared])
    base = base.join(support[VOTES])
    tab = pd.concat([pd.read_csv(TAB_OUT / f'folds/{fold:%Y-%m-%d}.csv', parse_dates=[DATE, 'last_trained_target'])
                     for fold in FOLDS], ignore_index=True)
    pd.testing.assert_series_equal(tab[DATE], base[DATE])
    assert tab.last_trained_target.lt(tab[DATE]).all()
    design = pd.read_csv(TAB_OUT / 'design.csv.gz', parse_dates=[DATE], float_precision='round_trip')
    fields = sorted({x for group in FEATURES.values() for x in group}.intersection(design.columns) | {'mix_3', 'mix_7d'})
    panel = base.join(tab[[f'{TABPFN}_score']]).merge(design[[DATE, *fields]], on=DATE, validate='one_to_one')
    assert len(panel) == len(base)
    trend = np.minimum(panel.ret1, panel.ret3 / 3)
    panel['supported_trend'] = trend.clip(upper=0) + trend.clip(lower=0) * np.exp(panel.log_weekday_volume.clip(upper=0))
    panel['mix_size_3'] = panel.mix_3.abs()
    panel['mix_size_7d'] = panel.mix_7d.abs()
    panel['within_less_mix'] = panel.within_3 - panel.mix_size_3
    panel = panel.loc[panel.target_price_source.eq('observed')].copy()
    assert panel.resolved_at.eq(panel[DATE] + pd.Timedelta(days=7)).all()
    assert panel.spike_label.eq(panel[TARGET].ge(1.20*panel.origin_price)).all()
    return panel


def score_matrix(known, query, rules):
    """Scale each signed input using past candidate scores; missing inputs pass the filter."""
    ranks = {}
    for feature, sign in sorted({part for rule in rules for part in rule.inputs}):
        ref = np.sort(known[feature].dropna().to_numpy(dtype=float) * sign)
        values = query[feature].to_numpy(dtype=float) * sign
        ranks[feature, sign] = (np.searchsorted(ref, values, side='right') / len(ref)
                                if len(ref) else np.full(len(values), np.nan))
        ranks[feature, sign][~np.isfinite(values)] = np.nan
    ops = {'mean': np.mean, 'min': np.min, 'max': np.max, 'median': np.median}
    columns = [ops[rule.operation](np.column_stack([ranks[part] for part in rule.inputs]), axis=1) for rule in rules]
    evidence = np.column_stack(columns)
    evidence[~np.isfinite(evidence)] = np.inf
    return evidence


def fit_cut(rows, evidence, scope, retention, margin):
    exposed = rows[scope].to_numpy() & rows.spike_label.eq(1).to_numpy()
    if exposed.sum() < 3:
        return np.full(evidence.shape[1], -np.inf)
    if retention == 'dates':
        limits = evidence[exposed].min(axis=0)
        return np.where(np.isfinite(limits), limits - margin, -np.inf)
    valid = rows.tab & rows.spike_label.eq(1)
    protected = set(rows.loc[valid & ~rows[scope], 'run_id'])
    groups = rows.run_id.to_numpy()
    must_keep = sorted(set(groups[exposed]) - protected)
    if not must_keep:
        # With no exposed-only event, preserve every dated hit for unseen seasons.
        limits = evidence[exposed].min(axis=0)
    else:
        peaks = [evidence[exposed & (groups == ident)].max(axis=0) for ident in must_keep]
        limits = np.min(peaks, axis=0)
    return np.where(np.isfinite(limits), limits - margin, -np.inf)


def removed_counts(rows, blocked):
    true = rows.spike_label.eq(1).to_numpy()
    original = rows.tab.to_numpy() & true
    groups = rows.run_id.to_numpy()
    misses = np.zeros(blocked.shape[1], dtype=int)
    for ident in np.unique(groups[original]):
        misses += blocked[original & (groups == ident)].all(axis=0)
    return misses, blocked[true].sum(axis=0), blocked[~true].sum(axis=0)


def fit_rules(past, rules, scope, retention, margin):
    known = past.loc[past.tab]
    evidence = score_matrix(known, past, rules)
    cut = fit_cut(past, evidence, scope, retention, margin)
    blocked = past[scope].to_numpy()[:, None] & (evidence < cut)
    lost, hit, false = removed_counts(past, blocked)
    assert not lost.any()
    cv = np.zeros((3, len(rules)), dtype=int)
    for quarter in sorted(past[DATE].dt.quarter.unique()):
        validation = past.loc[past[DATE].dt.quarter.eq(quarter)]
        earlier_year_pool = past.loc[~past[DATE].dt.quarter.eq(quarter)]
        rank_source = earlier_year_pool.loc[earlier_year_pool.tab]
        cv_cut = fit_cut(earlier_year_pool, score_matrix(rank_source, earlier_year_pool, rules), scope, retention, margin)
        rejects = validation[scope].to_numpy()[:, None] & (score_matrix(rank_source, validation, rules) < cv_cut)
        cv += np.array(removed_counts(validation, rejects))
    return cut, (hit, false), cv


def select(rules, family, objective, full, cv):
    hit, false = full
    cv_episodes, cv_hits, cv_false = cv
    eligible = [i for i, rule in enumerate(rules) if (family == 'any' or family == rule.family) and false[i] > 0]
    if objective == 'cv':
        eligible = [i for i in eligible if cv_episodes[i] == 0 and cv_false[i] > 0]
        key = lambda i: (-cv_false[i], cv_hits[i], -false[i], hit[i], len(rules[i].inputs), i)
    else:
        key = lambda i: (-false[i], hit[i], cv_episodes[i], -cv_false[i], cv_hits[i], len(rules[i].inputs), i)
    return min(eligible, key=key) if eligible else None


def apply_year(past, test, rules, year):
    flags, cuts = calibrated_alerts(past, test, models=MODELS, pairs=PAIRS)
    cuts = {row['model']: row for row in cuts}
    for name, score in [('tab', TABPFN), ('lgb', 'LightGBM')]:
        cascade = f'FNO -> {score}'
        past[name] = past.FNO_score.ge(cuts[cascade]['first_cut']) & past[f'{score}_score'].ge(cuts[cascade]['second_cut'])
        test[name] = flags[cascade]
    for part in (past, test):
        part['added'] = part.tab & ~part.lgb
        part['all'] = part.tab
    alerts = {'tab': test.tab.to_numpy(), 'lgb': test.lgb.to_numpy()}
    log = []
    evidence = score_matrix(past.loc[past.tab], test, rules)
    for scope in SCOPES:
        for name, (objective, retention, margin) in TREATMENTS.items():
            cut, full, cv = fit_rules(past, rules, scope, retention, margin)
            for family in ['any', *FEATURES, 'combined']:
                i = select(rules, family, objective, full, cv)
                method = f'{name}/{scope}/{family}'
                blocked = np.zeros(len(test), dtype=bool) if i is None else test[scope].to_numpy() & (evidence[:, i] < cut[i])
                alerts[method] = alerts['tab'] & ~blocked
                log.append(dict(year=year, method=method, rule=rules[i].name if i is not None else 'keep all',
                                cutoff=cut[i] if i is not None else np.nan,
                                last_past_target=past.resolved_at.max(),
                                past_removed_false=full[1][i] if i is not None else 0,
                                past_removed_true=full[0][i] if i is not None else 0,
                                past_cv_lost_episodes=cv[0, i] if i is not None else 0,
                                past_cv_removed_false=cv[2, i] if i is not None else 0))
            if name == 'past_episode_retention':
                for i, rule in enumerate(rules):
                    method = f'fixed/{scope}/{rule.name}'
                    alerts[method] = alerts['tab'] & ~(test[scope].to_numpy() & (evidence[:, i] < cut[i]))
                    log.append(dict(year=year, method=method, rule=rule.name, cutoff=cut[i],
                                    last_past_target=past.resolved_at.max(), past_removed_false=full[1][i],
                                    past_removed_true=full[0][i], past_cv_lost_episodes=cv[0, i], past_cv_removed_false=cv[2, i]))
    return test, pd.DataFrame(alerts, index=test.index), log


def metrics(test, flags):
    rows = []
    for year, group in [('all', test), *test.groupby(test[DATE].dt.year)]:
        true = group.spike_label.eq(1)
        anchors = group.loc[true & group.tab].groupby('run_id')[DATE].min()
        for method, selected in flags.loc[group.index].items():
            first = group.loc[true & selected].groupby('run_id')[DATE].min()
            overlap = first.reindex(anchors.index)
            rows.append(dict(year=year, method=method, episodes=len(first), kept=int(overlap.notna().sum()),
                             lost=int(overlap.isna().sum()), later_first=int(overlap.gt(anchors).sum()),
                             tp=int((true & selected).sum()), fp=int((~true & selected).sum()), alerts=int(selected.sum())))
    return pd.DataFrame(rows)


def audit_changes(test):
    test = test.copy()
    true = test.spike_label.eq(1)
    lgb_events = set(test.loc[true & test.lgb, 'run_id'])
    new = test.loc[true & test.tab & ~test.run_id.isin(lgb_events)].copy()
    new_first = new.drop_duplicates('run_id')
    extra_false = test.loc[~true & test.added]
    removed_false = test.loc[~true & test.lgb & ~test.tab]
    assert len(new_first) == 9 and len(extra_false) - len(removed_false) == 6
    raw = pd.read_csv(INPUTS / f'{CROP}_release.csv.gz', usecols=[DATE, PRICE], parse_dates=[DATE]).set_index(DATE)[PRICE]
    test['actual_return7_pct'] = 100 * (test[TARGET] / test.origin_price - 1)
    neighbors = pd.DataFrame({lag: raw.reindex(test[DATE] + pd.Timedelta(days=lag)).to_numpy()
                              for lag in [5, 6, 8, 9]}, index=test.index)
    test['nearby_actual_return_pct'] = 100*(neighbors.max(axis=1)/test.origin_price - 1)
    cols = [DATE, 'target_date', 'run_id', 'spike_label', 'actual_return7_pct', 'nearby_actual_return_pct']
    stats = []
    for label, (field, unit) in DIAGNOSTICS.items():
        x = test[field]
        if unit == 'percent_log':
            x = 100 * np.expm1(x)
        elif unit == 'ratio_log':
            x = 100 * np.exp(x)
        elif unit == 'percent':
            x = 100 * x
        test[label] = x
        a, b = x.loc[new_first.index].dropna(), x.loc[extra_false.index].dropna()
        comparisons = a.to_numpy()[:, None] - b.to_numpy()
        stats.append(dict(feature=label, new_episodes_n=len(a), added_false_n=len(b),
                          new_median=a.median(), false_median=b.median(), new_q25=a.quantile(.25),
                          new_q75=a.quantile(.75), false_q25=b.quantile(.25), false_q75=b.quantile(.75),
                          probability_new_higher=np.mean((comparisons > 0) + .5*(comparisons == 0))))
    groups = [('new episode first alert', new_first.index), ('new episode later alert', new.index.difference(new_first.index)),
              ('added false alert', extra_false.index), ('removed false alert', removed_false.index)]
    cases = pd.concat([test.loc[index, cols + list(DIAGNOSTICS)].assign(group=label) for label, index in groups])
    cases.to_csv(OUT/'case_comparison.csv', index=False)
    pd.DataFrame(stats).to_csv(OUT/'case_features.csv', index=False)
    false = cases.loc[cases.group.eq('added false alert')]
    print(f'New episodes {len(new_first)} ({len(new)} hit dates); added false {len(extra_false)}; '
          f'LightGBM-only false {len(removed_false)}; added false near +7 target {false.nearby_actual_return_pct.ge(20).sum()}', flush=True)
    print(pd.DataFrame(stats)[['feature', 'new_median', 'false_median', 'probability_new_higher']].round(3).to_string(index=False), flush=True)


def main():
    panel = load_panel()
    rules = candidates()
    OUT.mkdir(exist_ok=False)
    write_json(OUT/'protocol.json', dict(
        target='At least 20% on the exact seventh calendar day, observed outcomes.',
        inputs='Base FNO, TabPFN-3 and LightGBM scores frozen. Supporting-model scores use the same past-label cutoff.',
        fitting='Use only previous calendar year with all outcomes known before January 1. Candidate and comparison flags use the frozen original procedure. Only remove existing TabPFN cascade alerts.',
        scopes=SCOPES, treatments=TREATMENTS, rules=[rule.__dict__ for rule in rules],
        primary='past_quarter_recheck/added/any',
        validation='The quarter recheck selects gates within prior-year calibration and requires no lost prior held-quarter episode. Fixed rules are parallel historical comparisons, with no current-year threshold tuning.',
        cases='Descriptive comparisons, one first hit per new episode vs all added false alert dates. Computed after gate application.',
    ))
    tests, decisions, selected = [], [], []
    for year in range(2022, 2027):
        start = pd.Timestamp(year, 1, 1)
        past = panel.loc[panel[DATE].dt.year.eq(year-1) & panel.resolved_at.lt(start)].copy()
        test = panel.loc[panel[DATE].dt.year.eq(year)].copy()
        assert past.resolved_at.max() < test[DATE].min()
        test, flags, log = apply_year(past, test, rules, year)
        tests.append(test)
        decisions.append(flags)
        selected.extend(log)
        print(f'{year}: {len(past)} resolved previous-year days, {len(test)} evaluated days', flush=True)

    test = pd.concat(tests)
    flags = pd.concat(decisions)
    archive = pd.read_csv(TAB_OUT/'evaluation_predictions.csv.gz', parse_dates=[DATE])
    for actual, field in [(test[DATE], DATE), (test.spike_label, 'spike_label'), (test.run_id, 'run_id'),
                          (test.tab, f'alert_{CASCADE}'), (test.lgb, f'alert_{ORIGINAL}')]:
        np.testing.assert_array_equal(actual, archive[field])
    summary = metrics(test, flags)
    summary.to_csv(OUT/'metrics.csv', index=False)
    pd.DataFrame(selected).to_csv(OUT/'past_year_rules.csv', index=False)
    pd.concat([test[[DATE, 'target_date', 'spike_label', 'run_id']], flags.add_prefix('alert_')], axis=1).to_csv(
        OUT/'evaluation_decisions.csv.gz', index=False)
    audit_changes(test)
    total = summary.loc[summary.year.eq('all')]
    closest = total.loc[~total.method.isin(['tab', 'lgb'])].sort_values(['lost', 'fp', 'tp'], ascending=[True, True, False])
    print(f"Rules meeting same 54 and fewer than 110 false alerts: {len(closest.loc[closest.lost.eq(0) & closest.fp.lt(110)])}", flush=True)
    print(closest.head(12).to_string(index=False), flush=True)
    return total


if __name__ == '__main__':
    main()
