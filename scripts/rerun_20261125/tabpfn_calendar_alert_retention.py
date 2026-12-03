"""Compare prior-year-only confirmation rules that preserve every dated hit."""

import argparse
from dataclasses import dataclass
from itertools import product

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import tabpfn_calendar_alert_audit as prior
from evaluate_calendar_cascade import DATE, INPUTS, TARGET


SOURCE = prior.OUT
OUT = SOURCE.parent / 'calendar7_tabpfn_v3_alert_retention_v01'
OLD_104 = 'past_alert_retention/added/price'
OLD_108 = 'past_alert_retention/added/any'
GROUPS = ('added', 'agreed', 'all')
LEVELS = (.25, .40, .55, .70, .85)
BUFFER = .05
MIN_HITS = 3


# A larger signed value is stronger evidence to keep an alert. Both directions
# are specified where the role of the feature can differ across years.
EVIDENCE = {
    'price': {'ret1': (-1, 1), 'ret3': (-1, 1), 'ret7': (-1, 1), 'ret14': (-1, 1),
              'required_from_high': (-1,), 'required_in_weekly_mad': (-1,),
              'price_above_median': (-1, 1), 'drawdown_3': (-1,), 'drawdown_7': (-1,),
              'recent_pause': (-1, 1), 'weekly_mad': (-1, 1), 'supported_trend': (-1, 1)},
    'market': {'breadth_3': (-1, 1), 'within_3': (-1, 1), 'median_return_3': (-1, 1),
               'within_market_price_7d': (-1, 1), 'mix_size_3': (-1, 1), 'mix_size_7d': (-1, 1),
               'within_less_mix': (-1, 1), 'fraction_up_five_pct_7d': (-1, 1)},
    'volume': {'log_weekday_volume': (-1, 1), 'log_volume_28': (-1, 1),
               'price_jump_on_thin_volume': (-1,)},
    'scores': {f'{prior.TABPFN}_score': (1,), 'FNO_score': (1,), 'LightGBM_score': (1,),
               **{field: (1,) for field in prior.VOTES}},
}
DIAGNOSTICS = {
    'ret1': '당일 전국가격 변화율(%)', 'ret3': '최근 3거래일 전국가격 변화율(%)',
    'ret7': '최근 7달력일 전국가격 변화율(%)', 'ret14': '최근 14거래일 전국가격 변화율(%)',
    'required_from_high': '20% 상승 목표가의 최근 28거래일 고점 대비 거리(%)',
    'drawdown_3': '최근 3거래일 고점 대비 현재 가격(%)',
    'price_above_median': '최근 28거래일 중앙가격 대비 현재 가격(%)',
    'log_weekday_volume': '평소 같은 요일 대비 거래량(%)',
    'breadth_3': '최근 3일 가격이 오른 시장 비율(%)',
    'within_3': '최근 3일 시장 내 가격 변화 기여(%p)',
    'mix_size_3': '최근 3일 시장 거래 비중 변화 기여의 크기(%p)',
    'median_return_3': '최근 3일 시장별 가격 변화율 중앙값(%)',
    'within_market_price_7d': '최근 7일 시장 내 가격 변화 기여(%p)',
    'fraction_up_five_pct_7d': '최근 7일 5% 이상 오른 시장 비율(%)',
    'FNO_score': 'FNO 점수', f'{prior.TABPFN}_score': 'TabPFN-3 점수', 'LightGBM_score': 'LightGBM 점수',
}


@dataclass(frozen=True)
class Candidate:
    first: int
    second: int = -1
    level: float = 0.


def augment(panel):
    data = pd.read_csv(INPUTS / f'{prior.CROP}_release.csv.gz', usecols=[DATE, prior.PRICE], parse_dates=[DATE])
    price = np.log(data.set_index(DATE)[prior.PRICE])
    changes = pd.DataFrame({
        'drawdown_3': price - price.shift(1).rolling(3).max(),
        'drawdown_7': price - price.shift(1).rolling(7).max(),
        'recent_pause': price.diff(2)/2 - (price.shift(2)-price.shift(7))/5,
    })
    return panel.merge(changes, on=DATE, validate='one_to_one')


def diagnose(panel, original):
    joined = panel.merge(original, on=[DATE, 'target_date', 'spike_label', 'run_id'], validate='one_to_one')
    assert len(joined) == len(original)
    rows = joined.loc[joined.alert_tab & ~joined[f'alert_{OLD_104}']].copy()
    assert rows.spike_label.sum() == 2 and rows.spike_label.eq(0).sum() == 12
    rows['actual_return7_pct'] = 100 * (rows[TARGET]/rows.origin_price - 1)
    rows['year'] = rows[DATE].dt.year
    rows['date_already_warned'] = rows.run_id.map(joined.loc[joined.alert_tab & joined.spike_label.eq(1)].groupby('run_id')[DATE].min())
    for field, title in DIAGNOSTICS.items():
        if field == 'log_weekday_volume':
            rows[title] = 100*np.exp(rows[field])
        elif field.startswith('ret') or field in ('required_from_high', 'drawdown_3', 'price_above_median'):
            rows[title] = 100*np.expm1(rows[field])
        elif not field.endswith('_score'):
            rows[title] = 100*rows[field]
        else:
            rows[title] = rows[field]
    old_rules = pd.read_csv(SOURCE/'past_year_rules.csv')
    rules = old_rules.loc[old_rules.method.eq(OLD_104), ['year','rule']]
    cols = [DATE, 'target_date', 'spike_label', 'run_id', 'date_already_warned', 'year', 'actual_return7_pct']
    rows = rows[cols + list(DIAGNOSTICS.values())].merge(rules, on='year', validate='many_to_one').sort_values(DATE)
    rows.to_csv(OUT/'removed_alerts_104.csv', index=False)
    numbers = list(DIAGNOSTICS.values())
    false = rows.loc[rows.spike_label.eq(0)]
    hits = rows.loc[rows.spike_label.eq(1)]
    same_year = false.loc[false.year.isin(hits.year)]
    overview = pd.DataFrame({'alert_a': hits.iloc[0][numbers], 'alert_b': hits.iloc[1][numbers],
                             'false_median': false[numbers].median(), 'same_year_false_median': same_year[numbers].median(),
                             'same_year_false_min': same_year[numbers].min(), 'same_year_false_max': same_year[numbers].max()})
    overview.to_csv(OUT/'removed_alert_features.csv', index_label='feature')
    print(rows.loc[rows.spike_label.eq(1), cols + ['rule']].to_string(index=False), flush=True)
    print('Removed false alerts in the same year:', len(same_year), flush=True)
    print(overview.astype(float).round(3).to_string(), flush=True)


def plans():
    signals = [prior.Rule(f'{field}:{sign:+}', family, ((field, sign),))
               for family, fields in EVIDENCE.items() for field, signs in fields.items() for sign in signs]
    tab = f'{prior.TABPFN}_score'
    for label, group in [('tab_and_mix', ((tab, 1), ('mix_size_3', 1))),
                         ('tab_and_market_price', ((tab, 1), ('within_market_price_7d', 1))),
                         ('tab_and_other_scores', ((tab, 1), *((v, 1) for v in prior.VOTES))),
                         ('tab_and_fno', ((tab, 1), ('FNO_score', 1))),
                         ('low_price_and_market_mix', (('required_from_high', -1), ('mix_size_3', 1)))]:
        for operation in ('mean', 'max', 'min'):
            signals.append(prior.Rule(f'{label}:{operation}', 'combined', group, operation))
    indices = {signal.name: i for i, signal in enumerate(signals)}
    candidates = [Candidate(i, i, 2.) for i in range(len(signals))]
    triggers = ['ret1:-1', 'ret1:+1', 'ret3:-1', 'ret7:-1', 'ret14:-1', 'required_from_high:-1',
                'price_above_median:-1', 'supported_trend:-1', 'within_3:-1', 'median_return_3:-1',
                'log_weekday_volume:+1', 'mix_size_7d:-1', 'LightGBM_score:+1']
    confirms = [f'{tab}:+1', 'FNO_score:+1', 'CatBoost_score:+1', 'ExtraTrees_score:+1',
                'mix_size_3:+1', 'within_market_price_7d:+1', 'drawdown_3:-1', 'tab_and_mix:mean',
                'tab_and_other_scores:mean']
    candidates.extend(Candidate(indices[a], indices[b], level)
                      for a, b, level in product(triggers, confirms, LEVELS) if a != b)
    return signals, candidates, indices


def ranks(rows, query, signals):
    return prior.score_matrix(rows.loc[rows.tab], query, signals)


def candidate_arrays(grid):
    return (np.asarray([choice.first for choice in grid]), np.asarray([choice.second for choice in grid]),
            np.asarray([choice.level for choice in grid]))


def fit_all(rows, scope, evidence, grid, margin):
    first, second, thresholds = grid
    member = rows[scope].to_numpy()
    true = rows.spike_label.eq(1).to_numpy()
    lower = member[:, None] & (evidence[:, first] < thresholds)
    matched = lower & true[:, None]
    limits = np.where(matched, evidence[:, second], np.inf).min(axis=0)
    allowed = np.isfinite(limits) & (matched.sum(axis=0) > 0) & (sum(true & member) >= MIN_HITS)
    cuts = np.where(allowed, limits - margin, -np.inf)
    removed = lower & (evidence[:, second] < cuts)
    assert not removed[true].any()
    return cuts, removed[~true].sum(axis=0)


def blocked(rows, scope, evidence, grid, cuts):
    first, second, levels = grid
    return rows[scope].to_numpy()[:, None] & (evidence[:, first] < levels) & (evidence[:, second] < cuts)


def fit_history(past, signals, candidates, grid):
    base_ranks = ranks(past, past, signals)
    parts = []
    for quarter in sorted(past[DATE].dt.quarter.unique()):
        valid = past.loc[past[DATE].dt.quarter.eq(quarter)]
        known = past.loc[~past[DATE].dt.quarter.eq(quarter)]
        parts.append((known, ranks(known, known, signals), valid, ranks(known, valid, signals)))
    by_scope = {}
    for scope, margin in product(GROUPS, (0., BUFFER)):
        cuts, removed_false = fit_all(past, scope, base_ranks, grid, margin)
        cv_true = np.zeros(len(candidates), dtype=int)
        cv_false = cv_true.copy()
        for known, a, valid, b in parts:
            inner_cuts, _ = fit_all(known, scope, a, grid, margin)
            masked = blocked(valid, scope, b, grid, inner_cuts)
            true = valid.spike_label.eq(1).to_numpy()
            cv_true += masked[true].sum(axis=0)
            cv_false += masked[~true].sum(axis=0)
        by_scope[scope, margin] = cuts, removed_false, cv_true, cv_false
    return by_scope, base_ranks


def preferred(candidates, signals, evidence, objective, strength, family):
    _, fit_fp, cv_tp, cv_fp = evidence
    eligible = []
    for i, c in enumerate(candidates):
        if fit_fp[i] <= 0 or (strength == 'single' and c.first != c.second) or (strength == 'pair' and c.first == c.second):
            continue
        if family != 'any' and family not in (signals[c.first].family, signals[c.second].family):
            continue
        if objective == 'cv' and (cv_tp[i] or not cv_fp[i]):
            continue
        eligible.append(i)
    if objective == 'cv':
        key = lambda i: (-cv_fp[i], -fit_fp[i], candidates[i].first != candidates[i].second, i)
    else:
        key = lambda i: (-fit_fp[i], cv_tp[i], -cv_fp[i], candidates[i].first != candidates[i].second, i)
    return min(eligible, key=key) if eligible else None


def logistic_veto(past, test, scope, fields):
    known = past.loc[past[scope]]
    current = test.loc[test[scope]]
    keep = pd.Series(False, index=test.index)
    if known.spike_label.sum() < 8 or len(current) == 0:
        return keep.to_numpy(), np.nan
    blocks = []
    for quarter in sorted(known[DATE].dt.quarter.unique()):
        inner = known.loc[~known[DATE].dt.quarter.eq(quarter)]
        held = known.loc[known[DATE].dt.quarter.eq(quarter)]
        if inner.spike_label.nunique() != 2:
            return keep.to_numpy(), np.nan
        model = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), LogisticRegression(C=.15))
        model.fit(inner[fields], inner.spike_label)
        blocks.extend(model.predict_proba(held.loc[held.spike_label.eq(1), fields])[:, 1].tolist()
                      if held.spike_label.any() else [])
    assert len(blocks) == known.spike_label.sum()
    model = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), LogisticRegression(C=.15))
    model.fit(known[fields], known.spike_label)
    seen = model.predict_proba(known.loc[known.spike_label.eq(1), fields])[:, 1]
    cut = min(min(blocks), seen.min())
    keep.loc[current.index] = model.predict_proba(current[fields])[:, 1] < cut
    return keep.to_numpy(), cut


def further_checks(alerts, past, test, evidence, history, signals, candidates, details, year):
    field_sets = {
        'model_scores': [f'{prior.TABPFN}_score', 'FNO_score', 'LightGBM_score', *prior.VOTES],
        'market_price': ['ret3', 'ret7', 'required_from_high', 'price_above_median', 'log_weekday_volume',
                         'breadth_3', 'within_market_price_7d', 'mix_size_3'],
    }
    rescue = alerts['rescue/tab_and_mix:mean/0.75']
    for (label, fields), scope in product(field_sets.items(), GROUPS):
        veto, cut = logistic_veto(past, test, scope, fields)
        method = f'logistic/{scope}/{label}'
        alerts[method] = alerts['tab'] & ~veto
        alerts[f'check_rescued/{method}'] = rescue & ~veto
        details.append(dict(year=year, method=method, last_past_target=past.resolved_at.max(),
                            confirmation=label, confirmation_cut=cut))

    # Stable two-signal checks use the same signals every year. Their confirmation
    # limit still comes exclusively from preceding-year true alerts.
    chosen_pairs = {
        ('ret7:-1', 'tab_and_mix:mean'), ('ret7:-1', 'mix_size_3:+1'),
        ('ret7:-1', f'{prior.TABPFN}_score:+1'), ('ret1:-1', 'tab_and_mix:mean'),
        ('required_from_high:-1', 'tab_and_other_scores:mean'),
        ('required_from_high:-1', 'within_market_price_7d:+1'),
        ('price_above_median:-1', 'tab_and_other_scores:mean'),
        ('within_3:-1', 'tab_and_mix:mean'), ('median_return_3:-1', 'tab_and_mix:mean'),
        ('LightGBM_score:+1', 'tab_and_mix:mean'), ('LightGBM_score:+1', 'tab_and_other_scores:mean'),
    }
    extra = [i for i, c in enumerate(candidates) if c.first == c.second or
             (signals[c.first].name, signals[c.second].name) in chosen_pairs]
    for scope, margin in product(GROUPS, (0., BUFFER)):
        cuts, fit_fp, cv_tp, cv_fp = history[scope, margin]
        for i in extra:
            c = candidates[i]
            name = f'{signals[c.first].name}/{c.level:g}/{signals[c.second].name}'
            method = f'check_rescued/{scope}/{margin:g}/{name}'
            mask = test[scope].to_numpy() & (evidence[:, c.first] < c.level) & (evidence[:, c.second] < cuts[i])
            alerts[method] = rescue & ~mask
            details.append(dict(year=year, method=method, last_past_target=past.resolved_at.max(),
                                first_signal=signals[c.first].name, first_cut=c.level,
                                confirmation=signals[c.second].name, confirmation_cut=cuts[i],
                                past_removed_false=fit_fp[i], inner_removed_true=cv_tp[i], inner_removed_false=cv_fp[i]))


def fit_year(past, test, archive, signals, candidates, indices, year):
    default, cuts = prior.calibrated_alerts(past, test, models=prior.MODELS, pairs=prior.PAIRS)
    for name, model in [('tab', prior.TABPFN), ('lgb', 'LightGBM')]:
        rule = next(row for row in cuts if row['model'] == f'FNO -> {model}')
        past[name] = past.FNO_score.ge(rule['first_cut']) & past[f'{model}_score'].ge(rule['second_cut'])
        test[name] = default[rule['model']]
        np.testing.assert_array_equal(test[name], archive.loc[test.index, f'alert_{name}'])
    for part in (past, test):
        part['added'] = part.tab & ~part.lgb
        part['agreed'] = part.tab & part.lgb
        part['all'] = part.tab
    grid = candidate_arrays(candidates)
    history, base_ranks = fit_history(past, signals, candidates, grid)
    query_ranks = ranks(past, test, signals)
    alerts = {'tab': test.tab.to_numpy(), 'lgb': test.lgb.to_numpy(),
              'prior_104': archive.loc[test.index, f'alert_{OLD_104}'].to_numpy(dtype=bool),
              'prior_108': archive.loc[test.index, f'alert_{OLD_108}'].to_numpy(dtype=bool)}
    details = []
    guarded = {}
    choices = [('cv', BUFFER), ('fit', 0.)]
    for (objective, margin), scope, strength, family in product(choices, GROUPS, ('single', 'pair', 'both'),
                                                               ('any', 'price', 'market', 'scores', 'combined')):
        evidence = history[scope, margin]
        cut, fit_fp, cv_tp, cv_fp = evidence
        i = preferred(candidates, signals, evidence, objective, strength, family)
        method = f'{objective}/{scope}/{strength}/{family}'
        remove = np.zeros(len(test), dtype=bool)
        if i is not None:
            c = candidates[i]
            remove = test[scope].to_numpy() & (query_ranks[:, c.first] < c.level) & (query_ranks[:, c.second] < cut[i])
            stats = dict(first_signal=signals[c.first].name, first_cut=c.level, confirmation=signals[c.second].name,
                         confirmation_cut=cut[i], past_removed_false=fit_fp[i], inner_removed_true=cv_tp[i],
                         inner_removed_false=cv_fp[i])
        else:
            stats = dict(first_signal='keep all', past_removed_false=0, inner_removed_true=0, inner_removed_false=0)
        guarded[objective, scope, strength, family] = remove
        alerts[method] = alerts['tab'] & ~remove
        details.append(dict(year=year, method=method, last_past_target=past.resolved_at.max(), **stats))

    for (objective, _), strength, family in product(choices, ('single', 'pair', 'both'), ('any', 'price', 'market', 'scores', 'combined')):
        a = guarded[objective, 'added', strength, family]
        b = guarded[objective, 'agreed', strength, family]
        alerts[f'{objective}/separate/{strength}/{family}'] = alerts['tab'] & ~(a | b)

    # Expose fixed combinations as comparisons, with the same thresholds learned
    # from the previous year and no choice based on the current-year outcomes.
    fixed_names = [f'{prior.TABPFN}_score:+1', 'mix_size_3:+1', 'tab_and_mix:mean', 'tab_and_mix:max',
                   'tab_and_mix:min', 'tab_and_market_price:mean', 'tab_and_other_scores:mean',
                   'breadth_3:-1', 'median_return_3:-1']
    for name, scope in product(fixed_names, GROUPS):
        i = indices[name]
        cut, fit_fp, cv_tp, cv_fp = history[scope, 0.]
        method = f'fixed/{scope}/{name}'
        alerts[method] = alerts['tab'] & ~(test[scope].to_numpy() & (query_ranks[:, i] < cut[i]))
        details.append(dict(year=year, method=method, last_past_target=past.resolved_at.max(), confirmation=name,
                            confirmation_cut=cut[i], past_removed_false=fit_fp[i], inner_removed_true=cv_tp[i],
                            inner_removed_false=cv_fp[i]))

    # Reopen 104-rule vetoes only when a support signal exceeds a quartile of
    # the previous year's real TabPFN-only hits. Check the agreed alerts
    # separately with the already-fitted past-only veto, as a second option.
    prior_hits = (past.added & past.spike_label.eq(1)).to_numpy()
    reopened = alerts['tab'] & ~alerts['prior_104']
    for name, level in product(fixed_names[:7], (.50, .75)):
        i = indices[name]
        support = base_ranks[prior_hits, i]
        support = support[np.isfinite(support)]
        gate = np.quantile(support, level) if len(support) >= MIN_HITS else np.inf
        restore = reopened & np.isfinite(query_ranks[:, i]) & (query_ranks[:, i] >= gate)
        method = f'rescue/{name}/{level:g}'
        alerts[method] = alerts['prior_104'] | restore
        alerts[f'{method}/check_agreed'] = alerts[method] & ~guarded['cv', 'agreed', 'both', 'any']
        details.append(dict(year=year, method=method, last_past_target=past.resolved_at.max(),
                            confirmation=name, confirmation_cut=gate, past_support_hits=len(support)))
    further_checks(alerts, past, test, query_ranks, history, signals, candidates, details, year)
    return test, pd.DataFrame(alerts, index=test.index), details


def replay(panel, original):
    if not (OUT/'removed_alerts_104.csv').exists():
        raise ValueError('Run the dated audit before evaluating the new policies')
    signals, candidates, indices = plans()
    prior.write_json(OUT/'protocol.json', dict(
        target='Exactly +7 calendar days, increase at least 20%, evaluated only on observed target prices.',
        original='Same frozen 54 episodes and 85 dated FNO → TabPFN-3 hits on 1,495 observed endpoints.',
        selections='All calibration rows, threshold ranks, family selection and leave-one-quarter-out rechecks use the immediately previous calendar year, resolved before January 1.',
        design='Consider price patterns, market and volume evidence, or model scores singly or in a two-signal veto. Restore some 104-rule vetoes with support from the previous year. These are retrospective follow-ups.',
        additional_checks='Add predeclared fixed confirmation signals and regularized logistic scoring, preserving all known hits in calibration. Compare their incremental effect on the score-and-market-mix rescue.',
        primary='cv/separate/both/any', switches=list(GROUPS), guard_margin=BUFFER,
        thresholds=list(LEVELS), min_past_hits=MIN_HITS, signals=[signal.__dict__ for signal in signals],
        gates=[gate.__dict__ for gate in candidates],
    ))
    archive = original.set_index(DATE).reindex(panel[DATE]).set_axis(panel.index)
    pieces, decisions, details = [], [], []
    for year in range(2022, 2027):
        start = pd.Timestamp(year, 1, 1)
        past = panel.loc[panel[DATE].dt.year.eq(year-1) & panel.resolved_at.lt(start)].copy()
        test = panel.loc[panel[DATE].dt.year.eq(year)].copy()
        assert past.resolved_at.max() < test[DATE].min()
        observed, flags, log = fit_year(past, test, archive, signals, candidates, indices, year)
        pieces.append(observed)
        decisions.append(flags)
        details.extend(log)
        print(f'{year}: {len(past)} past calibration dates, {len(test)} evaluation dates', flush=True)
    test, flags = pd.concat(pieces), pd.concat(decisions)
    assert len(test) == len(original) == 1495
    for k in (DATE, 'target_date', 'spike_label', 'run_id'):
        np.testing.assert_array_equal(test[k], original[k])
    assert (flags.drop(columns='lgb').to_numpy() <= flags.tab.to_numpy()[:, None]).all()

    results = prior.metrics(test, flags)
    baseline = results.loc[results.year.eq('all') & results.method.eq('tab')].iloc[0]
    assert (baseline.episodes, baseline.tp, baseline.fp) == (54, 85, 116)
    original_hits = results.loc[results.method.eq('tab')].set_index('year').tp
    results['all_original_hits'] = results.tp.eq(results.year.map(original_hits))
    total = results.loc[results.year.eq('all')].copy()
    total['passes_target'] = total.kept.eq(54) & total.later_first.eq(0) & total.tp.eq(85) & total.fp.lt(104)
    total.sort_values(['passes_target', 'lost', 'fp', 'tp'], ascending=[False, True, True, False]).to_csv(
        OUT/'overall_metrics.csv', index=False)
    results.to_csv(OUT/'metrics.csv', index=False)
    pd.DataFrame(details).to_csv(OUT/'past_year_rules.csv', index=False)
    pd.concat([test[[DATE, 'target_date', 'spike_label', 'run_id']], flags.add_prefix('alert_')], axis=1).to_csv(
        OUT/'evaluation_decisions.csv.gz', index=False)
    print(total.loc[total.method.isin(['tab', 'lgb', 'prior_104', 'prior_108', 'cv/separate/both/any'])].to_string(index=False), flush=True)
    print(total.loc[total.kept.eq(54) & total.tp.eq(85)].sort_values('fp').head(16).to_string(index=False), flush=True)


def main(stage):
    panel = augment(prior.load_panel())
    original = pd.read_csv(SOURCE/'evaluation_decisions.csv.gz', parse_dates=[DATE, 'target_date'])
    if stage == 'audit':
        OUT.mkdir(exist_ok=False)
        diagnose(panel, original)
    else:
        replay(panel, original)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['audit', 'replay'])
    main(parser.parse_args().stage)
