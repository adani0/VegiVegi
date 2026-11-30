"""Separate baseline-price arithmetic from future peaks and test a seasonal-peak forecast."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import window_alert_signal_correlations as prior


DATE, KEYS, c, veto = prior.DATE, prior.KEYS, prior.c, prior.veto
PRICE = prior.previous.PRICE
COMMON = prior.previous.CHANGES + ('month_sin', 'month_cos')
TARGETS = {'seasonal_peak': 'season_future_peak', 'direct_return': 'observed_future_return'}
FEATS = {family: tuple(f'{family}_{regressor}' for regressor in ('ridge', 'hgb')) for family in TARGETS}


def known_windows(raw):
    records = []
    for item, group in raw.sort_values(KEYS).groupby('item'):
        dates = group[DATE].to_numpy(dtype='datetime64[D]')
        prices = group[PRICE].to_numpy(dtype=float)
        left = np.searchsorted(dates, dates + np.timedelta64(5, 'D'))
        right = np.searchsorted(dates, dates + np.timedelta64(9, 'D'), side='right')
        peak = [prices[a:b].max() if a < b else np.nan for a, b in zip(left, right, strict=True)]
        records.append(group[KEYS + [PRICE]].assign(future_peak=peak, end_of_window=group[DATE] + pd.Timedelta(days=9)))
    labels = pd.concat(records, ignore_index=True)
    labels = labels.merge(prior.previous.states(raw), on=KEYS, validate='one_to_one')
    labels['observed_future_return'] = np.log(labels.future_peak / labels[PRICE])
    labels['season_future_peak'] = labels.observed_future_return + labels.price_season_residual
    return labels


def estimate(training, targets, origins, cutoff):
    valid = origins[origins.anchor_73].copy()
    future_features = valid[KEYS].merge(targets[KEYS + list(COMMON)], on=KEYS, validate='one_to_one')
    scores = future_features[KEYS].copy()
    for item, group in future_features.groupby('item'):
        known = training[training.item.eq(item) & training.end_of_window.lt(cutoff)].dropna(
            subset=['season_future_peak', 'observed_future_return'])
        fit = known[known.end_of_window.lt(cutoff - pd.Timedelta(days=90))]
        calibrate = known[known.end_of_window.ge(cutoff - pd.Timedelta(days=90))]
        if len(fit) < 30 or len(calibrate) < 20 or known.end_of_window.max() >= group[DATE].min():
            raise ValueError('The seasonal price model needs enough resolved prices before the issue date')
        for family, target in TARGETS.items():
            for regressor in ('ridge', 'hgb'):
                learner = (make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), Ridge(alpha=10.)) if regressor == 'ridge'
                    else make_pipeline(SimpleImputer(strategy='median'), HistGradientBoostingRegressor(max_iter=100, max_leaf_nodes=7,
                                      min_samples_leaf=20, l2_regularization=2., random_state=c.SEED)))
                learner.fit(fit[list(COMMON)], fit[target])
                residuals = np.sort(calibrate[target].to_numpy() - learner.predict(calibrate[list(COMMON)]))
                forecast = learner.predict(group[list(COMMON)])
                bound = np.log(1.20) + (group.price_season_residual.to_numpy() if family == 'seasonal_peak' else 0.)
                sufficient = group.price_season_residual.notna().to_numpy()
                exceed = len(residuals) - np.searchsorted(residuals, bound - forecast, side='left')
                scores.loc[group.index, f'{family}_{regressor}'] = np.where(sufficient, (exceed + .5)/(len(residuals) + 1), np.nan)
    return origins.merge(scores, on=KEYS, how='left', validate='one_to_one')


def historical_selection(past):
    prepared = past.assign(anchor_74=past.anchor_73)
    base, _ = prior.audit(past, past.anchor_73)
    all_choices, selected = [], {}
    for family, models in FEATS.items():
        grid = [dict(family=family, spec=None, **base)]
        for feature, mode, margin, scope in product(models, prior.previous.MODES, prior.previous.MARGINS, prior.previous.SCOPES):
            cut = prior.previous.cutoff_table(prepared, feature, mode, margin, scope)
            spec = dict(score=feature, mode=mode, margin=margin, scope=scope, cuts=cut)
            m, _ = prior.audit(past, prior.previous.issue(prepared, spec))
            if m['removed_tp'] != 0:
                raise ValueError('A calibration rule dropped a true alert')
            grid.append(dict(family=family, spec=spec, **m))
        selected[family] = max(grid, key=lambda x: x['removed_fp'])
        all_choices += grid
    return selected, pd.DataFrame(all_choices)


def decompose(origins, windows, scope):
    selected = origins[origins.anchor_73][KEYS + ['analysis_period', 'spike_label']].merge(windows[KEYS + [
        'price_season_residual', 'observed_future_return', 'season_future_peak']], on=KEYS, validate='one_to_one')
    selected = selected.dropna()
    fields = ['price_season_residual', 'observed_future_return', 'season_future_peak']
    centered = selected[fields] - selected.groupby(['item', 'analysis_period'])[fields].transform('mean')
    matrices = centered.cov()
    x, y, z = fields
    np.testing.assert_allclose(matrices.loc[x, y], matrices.loc[x, z] - matrices.loc[x, x], atol=1e-12)
    centered = centered.assign(item=selected.item, analysis_period=selected.analysis_period)
    return dict(scope=scope, n=len(centered), rho_residual_vs_return=prior.correlation(selected, x, y)[0],
                rho_residual_vs_peak=prior.correlation(selected, x, z)[0], covariance_residual_and_return=matrices.loc[x,y],
                covariance_residual_and_peak=matrices.loc[x,z], variance_residual=matrices.loc[x,x])


@threadpool_limits.wrap(limits=2)
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ('data', 'source', 'out'):
        parser.add_argument('--' + field, type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    raw = veto.read(args.data)
    historic_windows = known_windows(raw[raw[DATE].lt(veto.START)])
    past = veto.read(args.source / 'past_features.csv')
    check = past.merge(historic_windows[KEYS + ['observed_future_return']], on=KEYS, validate='one_to_one')
    if not check.observed_future_return.ge(np.log(1.20)).eq(check.spike_label.astype(bool)).all():
        raise ValueError('The 5–9 day outcomes did not reproduce the frozen labels')
    scored = pd.concat([estimate(historic_windows, historic_windows, group, pd.Timestamp(fold))
                        for fold, group in past.groupby('fold')], ignore_index=True)
    chosen, scans = historical_selection(scored)
    scans.to_csv(args.out / 'past_candidates.csv', index=False)
    c.writejson(args.out / 'protocol_before_test.json', dict(window=[5, 9], rise=.20, rules=chosen,
        latest_calibration_label=past.future_date.max(), data_sha256=c.sha(args.data), past_sha256=c.sha(args.source / 'past_features.csv'),
        script_sha256=c.sha(Path(__file__))))
    test = veto.read(args.source / 'test_decisions.csv')
    available = prior.previous.states(raw[raw[DATE].le(test[DATE].max())])
    review = estimate(historic_windows, available, test, veto.START)
    base, _ = prior.audit(review, review.anchor_73)
    if [base[k] for k in ('n', 'detected', 'early', 'fp', 'tp')] != [476, 36, 6, 73, 72]:
        raise ValueError('The 73 alarm comparison changed')
    summaries, timings = [], []
    for family, rule in chosen.items():
        sent = prior.previous.issue(review.assign(anchor_74=review.anchor_73), rule['spec'])
        value, firsts = prior.audit(review, sent)
        summaries.append(dict(family=family, past_fp_removed=rule['removed_fp'], **value))
        timings.append(firsts.assign(method=family))
        review[f'alert_{family}'] = sent
    summary = pd.DataFrame(summaries)
    summary.to_csv(args.out / 'test_summary.csv', index=False)
    pd.concat(timings).to_csv(args.out / 'test_first_alerts.csv', index=False)
    review.to_csv(args.out / 'test_decisions.csv', index=False)
    pieces = pd.DataFrame([decompose(past, historic_windows, 'past'), decompose(test, known_windows(raw), 'retrospective')])
    pieces.to_csv(args.out / 'baseline_covariance_decomposition.csv', index=False)
    print(summary.to_string(index=False), flush=True)
    print(pieces.to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
