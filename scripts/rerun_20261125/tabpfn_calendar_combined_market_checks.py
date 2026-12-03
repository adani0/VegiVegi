"""Combine the two fixed market checks on the original 99-alert benchmark."""

import numpy as np
import pandas as pd

import tabpfn_calendar_market_followthrough as study


DATE = study.DATE
TARGET = study.TARGET
OUT = study.OUT.parent / 'calendar7_tabpfn_v3_combined_market_checks_v01'
CHECKS = {
    'restored_median': ('fixed/restored/past_added_hits/0.05/week_median_return',
                        'restored', 'past_added_hits', 'week_median_return'),
    'all_breadth': ('fixed/all/past_all_hits/0.05/week_and_recent_breadth/min',
                    'all', 'past_all_hits', 'week_and_recent_breadth/min'),
}
MARGIN = .05


def main():
    base, prior = study.base, study.previous
    columns = [DATE, 'alert_tab', 'alert_lgb', 'alert_prior_104', f'alert_{study.REFERENCE}', f'alert_{study.RESCUE}']
    archive = pd.read_csv(prior.OUT/'evaluation_decisions.csv.gz', usecols=columns, parse_dates=[DATE]).set_index(DATE)
    audit = pd.read_csv(base.OUT/'evaluation_decisions.csv.gz', usecols=[DATE, 'alert_tab', 'alert_lgb'],
                        parse_dates=[DATE]).set_index(DATE)
    prior_rules = pd.read_csv(prior.OUT/'past_year_rules.csv', float_precision='round_trip')
    audit_rules = pd.read_csv(base.OUT/'past_year_rules.csv', float_precision='round_trip')
    saved_cuts = pd.read_csv(study.OUT/'past_year_rules.csv', float_precision='round_trip').set_index(['year', 'method'])
    saved_decisions = pd.read_csv(study.OUT/'evaluation_decisions.csv.gz', parse_dates=[DATE, 'target_date'], usecols=[
        DATE, 'target_date', 'spike_label', 'run_id', 'alert_base99', *[f'alert_{x[0]}' for x in CHECKS.values()]
    ]).set_index(DATE)
    panel = prior.augment(base.load_panel()).merge(study.market_inputs(), on=[DATE, 'item'], validate='one_to_one')
    specs = {rule.name: rule for rule in study.signal_plans()}

    frames, cut_records = [], []
    for year in range(2022, 2027):
        start = pd.Timestamp(year, 1, 1)
        past = panel.loc[panel[DATE].dt.year.eq(year-1) & panel.resolved_at.lt(start)].copy()
        test = panel.loc[panel[DATE].dt.year.eq(year)].copy()
        assert past.resolved_at.max() < start <= test[DATE].min()
        study.original_alerts(past, test, audit.reindex(test[DATE]).set_axis(test.index),
                              archive.reindex(test[DATE]).set_axis(test.index), prior_rules, audit_rules, year)
        verify = saved_decisions.reindex(test[DATE]).set_axis(test.index)
        np.testing.assert_array_equal(test.base99, verify.alert_base99)
        for label, (method, scope, training, signal) in CHECKS.items():
            rank_source = past.loc[past.tab]
            historical = base.score_matrix(rank_source, past, [specs[signal]])
            evidence = base.score_matrix(rank_source, test, [specs[signal]])[:, 0]
            limits, support = study.cutoffs(past, historical, training, MARGIN)
            saved = saved_cuts.loc[year, method]
            np.testing.assert_allclose(limits[0], saved.cutoff, rtol=0, atol=1e-15)
            assert support == saved.past_support and str(past.resolved_at.max().date()) == saved.last_past_target
            test[label] = test.base99 & ~(test[scope] & (evidence < limits[0]))
            np.testing.assert_array_equal(test[label], verify[f'alert_{method}'])
            cut_records.append(dict(year=year, check=label, signal=signal, applied_to=scope,
                                    last_calibration_outcome=past.resolved_at.max(), prior_hits=support, cutoff=limits[0]))
        test['combined'] = test.restored_median & test.all_breadth
        frames.append(test)

    test = pd.concat(frames)
    assert len(test) == len(saved_decisions) == 1495 and test[DATE].is_unique
    np.testing.assert_array_equal(test[DATE], saved_decisions.index)
    for field in ('target_date', 'spike_label', 'run_id'):
        np.testing.assert_array_equal(test[field], saved_decisions[field])
    assert test['target_date'].eq(test[DATE] + pd.Timedelta(days=7)).all()
    assert test.spike_label.eq(test[TARGET].ge(1.20*test.origin_price)).all()

    true = test.spike_label.eq(1)
    pd.testing.assert_series_equal(test.loc[true & test.base99, DATE], test.loc[true & test.combined, DATE])
    first = test.loc[true & test.base99].groupby('run_id')[DATE].min().rename('base99_first_alert')
    after = test.loc[true & test.combined].groupby('run_id')[DATE].min().rename('combined_first_alert')
    pd.testing.assert_series_equal(first, after, check_names=False)
    assert len(first) == 54 and (true & test.combined).sum() == 85

    result = base.metrics(test, test[['base99', *CHECKS, 'combined']])
    total = result.loc[result.year.eq('all')]
    expected = {'base99': 99, 'restored_median': 97, 'all_breadth': 96, 'combined': 94}
    assert total.set_index('method').fp.to_dict() == expected
    excluded = test.loc[test.base99 & ~test.combined, [DATE, 'target_date', 'spike_label', 'restored_median',
                                                       'all_breadth', TARGET, 'origin_price']].copy()
    assert excluded.spike_label.eq(0).all() and len(excluded) == 5
    assert not (~excluded.restored_median & ~excluded.all_breadth).any()
    excluded['excluded_by'] = np.where(~excluded.restored_median, 'restored_median', 'all_breadth')
    excluded['actual_return_7d_pct'] = 100 * (excluded[TARGET]/excluded.origin_price - 1)

    OUT.mkdir(exist_ok=False)
    result.to_csv(OUT/'metrics.csv', index=False)
    pd.DataFrame(cut_records).to_csv(OUT/'prior_year_cutoffs.csv', index=False)
    excluded[[DATE, 'target_date', 'excluded_by', 'actual_return_7d_pct']].to_csv(OUT/'excluded_alerts.csv', index=False)
    pd.concat([first, after], axis=1).to_csv(OUT/'first_alert_dates.csv')
    test[[DATE, 'target_date', 'spike_label', 'run_id', 'base99', *CHECKS, 'combined']].to_csv(
        OUT/'evaluation_decisions.csv.gz', index=False)
    base.write_json(OUT/'protocol.json', dict(
        prior_study=study.OUT.name, target='Observed price exactly seven calendar days later, 20% or more above issue price.',
        policy='Keep a 99-policy alert only when both existing checks keep it.',
        calibration='Use only resolved data from the immediate prior year. Recompute each fixed check and verify its stored cutoff and decisions.',
        checks=CHECKS, cutoff_margin=MARGIN,
    ))
    print(total.to_string(index=False), flush=True)
    print(excluded[[DATE, 'excluded_by', 'actual_return_7d_pct']].round(3).to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
