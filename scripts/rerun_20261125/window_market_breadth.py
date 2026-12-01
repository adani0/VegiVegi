"""Compare national-only prediction with matched-market breadth and price decomposition."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import window_episode_alerts as event
from window_episode_objectives import calibrate


c = event.c
DATE, KEY = event.DATE, event.KEY
PRICE = event.screen.PRICE
VOLUME = '거래물량_kg'
MARKET = '도매시장코드'
TEST = '2026-01-01'
END = '2026-06-30'
BUDGETS = (.10, .15, .20)
MODES = ('national', 'breadth', 'composition', 'both')
MODELS = {'lr': 'LogisticRegression', 'hgb': 'HistGradientBoosting'}
BREADTH = ('fraction_up', 'fraction_up_five_pct', 'median_return', 'iqr_return')
COMPOSITION = ('within_market_price', 'mix', 'common_markets', 'share_of_current_volume_matched')
PHASES = (*[(a, b, a) for a, b in event.screen.w.public.VALIDATION if a < TEST], (TEST, END, 'test'))


def market_features(markets, national, *, lags=(1, 3), calendar_lags=()):
    data = []
    for item, rows in markets.groupby('item'):
        px = rows.pivot(index=DATE, columns=MARKET, values=PRICE)
        qty = rows.pivot(index=DATE, columns=MARKET, values=VOLUME)
        dates = national.loc[national.item.eq(item), DATE].sort_values().unique()
        px, qty = px.reindex(dates), qty.reindex(dates)
        qty = qty.where(qty.gt(0))
        features = pd.DataFrame({DATE: dates, 'item': item})
        windows = [(str(k), px.shift(k), qty.shift(k)) for k in lags]
        for k in calendar_lags:
            lag = pd.DatetimeIndex(dates) - pd.Timedelta(days=k)
            windows.append((f'{k}d', px.reindex(lag).set_axis(dates), qty.reindex(lag).set_axis(dates)))
        for window, prior_px, prior_qty in windows:
            common = px.gt(0) & prior_px.gt(0) & qty.gt(0) & prior_qty.gt(0)
            p, q = px.where(common), qty.where(common)
            p0, q0 = prior_px.where(common), prior_qty.where(common)
            w, w0 = q.div(q.sum(axis=1), axis=0), q0.div(q0.sum(axis=1), axis=0)
            relative = p / p0 - 1.
            baseline = (w0 * p0).sum(axis=1, min_count=1)
            prices = ((w + w0) * (p - p0) / 2.).sum(axis=1, min_count=1).div(baseline)
            mix = ((w - w0) * (p + p0) / 2.).sum(axis=1, min_count=1).div(baseline)
            change = (w * p).sum(axis=1, min_count=1).div(baseline) - 1.
            np.testing.assert_allclose(prices + mix, change, equal_nan=True, atol=1e-12)
            count = common.sum(axis=1).where(common.sum(axis=1).gt(0))
            signals = dict(fraction_up=relative.gt(0).sum(axis=1).div(count),
                fraction_up_five_pct=relative.ge(.05).sum(axis=1).div(count), median_return=relative.median(axis=1),
                iqr_return=relative.quantile(.75, axis=1) - relative.quantile(.25, axis=1),
                within_market_price=prices, mix=mix, common_markets=count,
                share_of_current_volume_matched=q.sum(axis=1, min_count=1).div(qty.sum(axis=1, min_count=1)),
                share_of_prior_volume_matched=q0.sum(axis=1, min_count=1).div(prior_qty.sum(axis=1, min_count=1)))
            for name, signal in signals.items():
                features[f'{name}_{window}'] = signal.to_numpy()
        data.append(features)
    return pd.concat(data, ignore_index=True)


def scores(crops, signals, test):
    out = []
    for start, end, fold in PHASES:
        if (fold == 'test') != test:
            continue
        for item, (panel, groups) in crops.items():
            panel = panel.merge(signals, on=['item', DATE], how='left', validate='one_to_one')
            train = panel[panel.all_resolved.lt(start)]
            valid = panel[panel[DATE].ge(start) & panel.all_resolved.le(end)].sort_values(DATE)
            if train.all_resolved.max() >= valid[DATE].min() or valid[DATE].max() > pd.Timestamp(END):
                raise ValueError('Invalid train or evaluation boundary')
            pred = valid[KEY + ['observation_index']].assign(fold=fold)
            for model, name in MODELS.items():
                for mode in MODES:
                    diagnostics = {'national': (), 'breadth': BREADTH, 'composition': COMPOSITION,
                                   'both': (*BREADTH, *COMPOSITION)}[mode]
                    columns = groups['original'] + [f'{col}_{k}' for col in diagnostics for k in (1, 3)]
                    pred[f'{model}_{mode}'] = c.predict(train, valid, columns, name)
            out.append(pred)
    return pd.concat(out, ignore_index=True)


def evaluate(past, future=None):
    stats, times, rules = [], [], []
    for item, history in past.groupby('item'):
        history = history.sort_values(DATE)
        folds = ['test'] if future is not None else sorted(history.fold.unique())[1:]
        for fold in folds:
            known = history if future is not None else history[history.future_date.lt(fold)]
            valid = (future[future.item.eq(item)] if future is not None else history[history.fold.eq(fold)]).sort_values(DATE)
            if known.future_date.max() >= valid[DATE].min():
                raise ValueError('Threshold candidate used a future label')
            runs = event.episodes(valid)
            panel = valid[KEY].assign(run=runs)
            begins = panel[panel.run.ge(0)].groupby('run')[DATE].min().rename('start')
            for model in MODELS:
                for mode in MODES:
                    score = f'{model}_{mode}'
                    for budget in BUDGETS:
                        cutoff, cap, fpo = calibrate(known, score, budget)
                        alert = event.notifications(valid, score, cutoff, pause=1)[0]
                        first = panel[alert & (runs >= 0)].groupby('run')[DATE].min().rename('first_alert')
                        comparison = begins.to_frame().join(first).reset_index()
                        times.append(comparison.assign(item=item, fold=fold, model=model, mode=mode, budget=budget))
                        stats.append(dict(item=item, fold=fold, model=model, mode=mode, budget=budget, n=len(panel),
                            fp=int((alert & (runs < 0)).sum()), tp=int((alert & (runs >= 0)).sum()), episodes=len(begins),
                            detected=len(first), first_day=int(comparison.start.eq(comparison.first_alert).sum())))
                        rules.append(dict(item=item, fold=fold, model=model, mode=mode, budget=budget, cutoff=str(cutoff),
                                          cap=cap, fp_in_calibration=fpo, latest_outcome=known.future_date.max()))
    by_crop = pd.DataFrame(stats)
    summary = by_crop.groupby(['model', 'mode', 'budget'])[['n', 'fp', 'tp', 'episodes', 'detected', 'first_day']].sum().reset_index()
    timing = pd.concat(times, ignore_index=True)
    match = ['item', 'fold', 'model', 'budget', 'run']
    reference = timing[timing['mode'].eq('national')][match + ['first_alert']].rename(columns={'first_alert': 'national_first'})
    timing = timing.merge(reference, on=match, validate='many_to_one')
    timing = timing.assign(lost=timing.national_first.notna() & timing.first_alert.isna(),
        new=timing.national_first.isna() & timing.first_alert.notna(), earlier=timing.first_alert.lt(timing.national_first),
        later=timing.first_alert.gt(timing.national_first))
    counts = timing.groupby(['model', 'mode', 'budget'])[['lost', 'new', 'earlier', 'later']].sum().reset_index()
    return summary.merge(counts, on=['model', 'mode', 'budget'], validate='one_to_one'), timing, pd.DataFrame(rules), by_crop


@threadpool_limits.wrap(limits=2)
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--markets', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    national = pd.read_csv(args.data, parse_dates=[DATE])
    markets = pd.read_csv(args.markets, parse_dates=[DATE]).rename(columns={'품목명': 'item'})
    if markets[DATE].max() < pd.Timestamp(END) or markets.duplicated(['item', DATE, MARKET]).any():
        raise ValueError('Market source has inadequate coverage or repeated keys')
    signals = market_features(markets, national[national[DATE].le(END)])
    panels = event.load_crops(args.data)
    past = scores(panels, signals, test=False)
    past_summary, past_times, past_rules, past_crop = evaluate(past)
    primary = past_summary[past_summary.budget.eq(.15)]
    prior = primary.sort_values(['detected', 'first_day', 'fp'], ascending=[False, False, True]).iloc[0]
    c.writejson(args.out / 'protocol_before_test.json', dict(data_hash=c.sha(args.data), markets_hash=c.sha(args.markets),
        evaluation=[TEST, END], outcome='same-crop +20% within 5–9 calendar days', budgets=BUDGETS, primary=.15,
        past_selected=[prior.model, prior['mode']], daily_market_comparison=[1, 3], groups=MODES))
    future = scores(panels, signals, test=True)
    summary, timing, rules, crop = evaluate(past, future)
    for name, frame in dict(past_summary=past_summary, past_first_alerts=past_times, past_rules=past_rules,
                            past_by_crop=past_crop, test_summary=summary, test_first_alerts=timing,
                            test_rules=rules, test_by_crop=crop, test_scores=future, market_features=signals).items():
        frame.to_csv(args.out / f'{name}.csv', index=False)
    print(summary[summary.budget.eq(.15)].to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
