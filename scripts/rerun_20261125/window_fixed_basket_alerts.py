"""Test price-only confirmation and dual-duration confirmation of existing alerts."""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import window_market_composition_veto as veto
import window_market_diffusion_alerts as diffusion


c = veto.c
DATE, KEYS, RULE = veto.DATE, veto.KEYS, veto.RULE
PRICE, VOLUME, MARKET = diffusion.PRICE, diffusion.VOLUME, diffusion.MARKET
ANCHOR = veto.screen.RESULTS / 'window_market_diffusion_alerts_v01'
DURATION = veto.screen.RESULTS / 'window_price_persistence_alerts_v01'
MARKET_INPUTS = tuple(name for name in diffusion.NATIONAL if name.startswith(('national_', 'season_', 'item_'))) + diffusion.CROSS + diffusion.DIFFUSION
TARGET_MODELS = {'basket_lr': 'basket20', 'median_lr': 'median20', 'basket_hgb': 'basket20'}
PER_FAMILY = {
    'fixed_basket': [(name, cut, None, scope) for name, cut, scope in product(
        (*TARGET_MODELS, 'basket_and_median'), (.025, .05, .075, .10, .15, .20, .25, .30), ('all', 'additional'))],
    'duration_confirmation': [('one_day', c1, c2, scope) for c1, c2, scope in product(
        (.10, .20, .30, .40), (.10, .20, .30, .40), ('all', 'additional'))],
}


def future_confirmation(raw, markets):
    book = []
    for item, crop in markets.groupby('item'):
        dates = pd.DatetimeIndex(raw.loc[raw.item.eq(item), DATE].sort_values())
        p = crop.pivot(index=DATE, columns=MARKET, values=PRICE).reindex(dates)
        v = crop.pivot(index=DATE, columns=MARKET, values=VOLUME).reindex(dates)
        basket, medians, valid_days, market_days = [], [], [], []
        for lead in range(5, 10):
            later_dates = dates + pd.Timedelta(days=lead)
            later = p.reindex(later_dates).set_axis(dates)
            common = p.gt(0) & v.gt(0) & later.gt(0)
            origin_weight = v.where(common)
            share = origin_weight.sum(axis=1, min_count=1) / v.sum(axis=1, min_count=1)
            coverage = common.sum(axis=1).ge(10) & share.ge(.80)
            reference_cost = (p * origin_weight).sum(axis=1, min_count=1)
            future_cost = (later * origin_weight).sum(axis=1, min_count=1)
            basket.append((future_cost / reference_cost - 1).where(coverage))
            medians.append((later / p - 1).where(common).median(axis=1).where(coverage))
            valid_days.append(coverage.to_numpy())
            market_days.append(later_dates.isin(dates))
        market_count = np.sum(market_days, axis=0)
        verified = (np.sum(valid_days, axis=0) == market_count) & (market_count > 0)
        table = pd.DataFrame({DATE: dates, 'item': item, 'known_on': dates + pd.Timedelta(days=9), 'verified': verified,
            'basket_max_return': pd.concat(basket, axis=1).max(axis=1).to_numpy(),
            'median_max_return': pd.concat(medians, axis=1).max(axis=1).to_numpy()})
        table['basket20'] = table.basket_max_return.ge(.20).where(verified)
        table['median20'] = table.median_max_return.ge(.20).where(verified)
        book.append(table)
    return pd.concat(book, ignore_index=True)


def inputs(raw, markets):
    frame = diffusion.features(raw, markets)
    for item in c.ITEMS:
        frame[f'item_{item}'] = frame.item.eq(item).astype(int)
    return frame


def market_scores(training, predictors, origins, cutoff):
    sources = training[training.known_on.lt(cutoff) & training.verified & training.market_ready]
    if sources.empty or not sources.known_on.lt(cutoff).all() or origins[DATE].min() < cutoff:
        raise ValueError('Fixed-basket targets must be known before the prediction period')
    valid = origins.merge(predictors[KEYS + ['market_ready', *MARKET_INPUTS]], on=KEYS, validate='one_to_one')
    available = valid.market_ready & valid[RULE]
    for name, label in TARGET_MODELS.items():
        y = sources[label].astype(int)
        if y.nunique() < 2:
            raise ValueError('The auxiliary market target cannot be fitted without both classes')
        if name.endswith('hgb'):
            model = make_pipeline(SimpleImputer(strategy='median'), HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=7,
                                   min_samples_leaf=20, l2_regularization=2., random_state=c.SEED))
        else:
            model = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), LogisticRegression(C=.1, max_iter=1000))
        valid[name] = np.nan
        model.fit(sources[list(MARKET_INPUTS)], y)
        if available.any():
            valid.loc[available, name] = model.predict_proba(valid.loc[available, list(MARKET_INPUTS)])[:, 1]
    valid['basket_and_median'] = valid[['basket_lr', 'median_lr']].max(axis=1, skipna=False)
    return valid, dict(cutoff=cutoff, known_through=sources.known_on.max(), n=len(sources),
                       basket_positive=int(sources.basket20.sum()), median_positive=int(sources.median20.sum()))


def add_references(origins, reference, duration):
    joined = origins.merge(reference[KEYS + ['diffusion_lr']], on=KEYS, validate='one_to_one')
    joined = joined.merge(duration[KEYS + ['one_day', 'two_days']], on=KEYS, validate='one_to_one')
    if len(joined) != len(origins):
        raise ValueError('The archived prediction scores did not match the original origins')
    return joined.assign(reference_78=joined[RULE], reference_76=joined[RULE] & ~joined.diffusion_lr.lt(.10))


def decide(group, spec):
    if spec is None:
        return group[RULE]
    name, cut, duration_cut, scope = spec
    weak = group[name].lt(cut)
    if duration_cut is not None:
        weak &= group.two_days.lt(duration_cut)
    eligible = ~group[veto.BASE] if scope == 'additional' else True
    return group[RULE] & ~(weak & eligible)


def choose(past):
    selected, details = [], []
    for anchor in ('reference_78', 'reference_76'):
        rows = past.assign(**{RULE: past[anchor]})
        prior_alert_scores = rows.loc[rows[RULE], ['one_day', 'two_days']]
        for family, variants in PER_FAMILY.items():
            options = [None, *variants]
            alternatives = []
            for i, raw_spec in enumerate(options):
                spec = raw_spec
                if spec is not None and family == 'duration_confirmation':
                    name, q1, q2, scope = spec
                    spec = (name, float(prior_alert_scores.one_day.quantile(q1)),
                            float(prior_alert_scores.two_days.quantile(q2)), scope)
                summary, _ = veto.evaluate(rows, decide(rows, spec))
                alternatives.append(dict(i=i, anchor=anchor, family=family, spec=spec, rule_definition=raw_spec, **summary))
            details.extend(alternatives)
            eligible = [r for r in alternatives if r['lost'] == 0 and r['early_kept'] == r['early']]
            for objective, valid in [('same_dates', [r for r in eligible if r['later'] == 0]), ('retain_early', eligible)]:
                best = min(valid, key=lambda r: (r['fp'], r['later'], r['i']))
                selected.append(dict(anchor=anchor, family=family, objective=objective, spec=best['spec'], historical_fp=best['fp'],
                    rule_definition=best['rule_definition'], historical_later=best['later'], historical_baseline_fp=alternatives[0]['fp']))
    return selected, pd.DataFrame(details)


@threadpool_limits.wrap(limits=2)
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('data', 'markets', 'market-update', 'out'):
        parser.add_argument('--' + arg, type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    raw = veto.read(args.data)
    old_markets = veto.read(args.markets)
    past_raw = raw[raw[DATE].lt(veto.START)]
    past_markets = old_markets[old_markets[DATE].lt(veto.START)]
    alts = future_confirmation(past_raw, past_markets.rename(columns={'품목명': 'item'}))
    features = inputs(past_raw, past_markets)
    training = alts.merge(features, on=KEYS, validate='one_to_one')
    past_ref = veto.read(ANCHOR / 'past_scores.csv')
    history = veto.historical(args.data)
    audit, past = [], []
    for fold, group in history[history.fold.isin(past_ref.fold.unique())].groupby('fold'):
        score, fact = market_scores(training, features, group, pd.Timestamp(fold))
        audit.append(fact)
        past.append(score)
    past = add_references(pd.concat(past, ignore_index=True), past_ref, veto.read(DURATION / 'past_scores.csv'))
    if len(past) != 832 or not past.future_date.lt(veto.START).all():
        raise ValueError('The comparison did not match the common three calibration quarters')
    chosen, scans = choose(past)
    scans.to_csv(args.out / 'past_candidates.csv', index=False)
    past[KEYS + ['fold', 'future_date', 'spike_label', 'reference_78', 'reference_76', *TARGET_MODELS,
                'basket_and_median', 'one_day', 'two_days']].to_csv(args.out / 'past_forecasts.csv', index=False)
    c.writejson(args.out / 'protocol_before_test.json', dict(window_days=[5, 9], threshold=.20, selected=chosen,
        fitted_periods=audit, latest_calibration_outcome=past.future_date.max(),
        hashes={str(path): c.sha(path) for path in (args.data, args.markets, ANCHOR / 'past_scores.csv',
                                                    DURATION / 'past_scores.csv', Path(__file__))}))
    new = veto.read(args.market_update)
    combined = pd.concat([old_markets[old_markets[DATE].lt(new[DATE].min())], new], ignore_index=True)
    original = veto.test_reference()
    test_features = inputs(raw[raw[DATE].le(original[DATE].max())], combined)
    score, trained = market_scores(training, test_features, original, veto.START)
    score = add_references(score, veto.read(ANCHOR / 'test_decisions.csv'), veto.read(DURATION / 'test_decisions.csv'))
    summary, pairs = [], []
    for cfg in chosen:
        view = score.assign(**{RULE: score[cfg['anchor']]})
        original_counts, _ = veto.evaluate(view, view[RULE])
        expected_fp = int(cfg['anchor'].split('_')[1])
        if [original_counts[key] for key in ('n', 'detected', 'early', 'fp')] != [476, 36, 6, expected_fp]:
            raise ValueError('An archived reference failed to reproduce')
        sent = decide(view, cfg['spec'])
        current, times = veto.evaluate(view, sent)
        summary.append(dict(**cfg, test_baseline_fp=expected_fp, **current))
        pairs.append(times.assign(anchor=cfg['anchor'], family=cfg['family'], objective=cfg['objective']))
        score[f"{cfg['anchor']}_{cfg['family']}_{cfg['objective']}"] = sent
    pd.DataFrame(summary).to_csv(args.out / 'test_summary.csv', index=False)
    pd.concat(pairs).to_csv(args.out / 'test_episode_dates.csv', index=False)
    score.to_csv(args.out / 'test_decisions.csv', index=False)
    c.writejson(args.out / 'test_training.json', trained)
    print(pd.DataFrame(summary).to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
