"""Compare a past-selected market-composition veto with the frozen 78-alarm rule."""

import argparse
from itertools import product
import json
from pathlib import Path

import pandas as pd

import window_cabbage_two_model_rescue as vote
import window_breakout_cabbage_consensus as consensus
import window_breakout_extra_filter as screen
import window_market_breadth as market


c = vote.c
DATE = screen.DATE
KEYS = screen.CROP_DATE
BASE = screen.BASE
RULE = 'percentile_65'
REFERENCE = screen.RESULTS / 'window_cabbage_two_model_sensitivity_v01'
SCREEN_CONFIG = screen.RESULTS / 'window_breakout_extra_filter_v01/frozen_extra_filter.json'
START = pd.Timestamp('2026-07-01')
CANDIDATES = [dict(lag=lag, max_breadth=width, min_mix_share=mix, scope=scope)
              for lag, width, mix, scope in product((1, 3), (.45, .50, .55), (.5, .65, .8), ('additional', 'all'))]


def read(path):
    return pd.read_csv(path, parse_dates=[DATE])


def historical(raw):
    config = consensus.screening_config(SCREEN_CONFIG)
    history, prior = screen.historic_inputs(raw)
    records = []
    for fold, rows in prior.groupby('fold'):
        ranked = screen.cross_rank(rows.copy().reset_index(drop=True), history[history.future_date.lt(fold)])
        marked = consensus.before_rescue(ranked, config)
        records.append(marked.assign(**{RULE: vote.restore(marked, .65)}))
    data = pd.concat(records, ignore_index=True)
    if len(data) != 1116 or int((data[RULE] & data.spike_label.eq(0)).sum()) != 214:
        raise ValueError('The historical version of the 65th-percentile policy did not reproduce')
    return data


def test_reference():
    rows = screen.load_prior('test')
    flags = read(REFERENCE / 'test_decisions_before_audit.csv')
    data = rows.merge(flags[KEYS + [RULE]], on=KEYS, validate='one_to_one')
    if len(data) != 476 or data.spike_label.sum() != 137 or int((data[RULE] & data.spike_label.eq(0)).sum()) != 78:
        raise ValueError('The existing 476-row, 78-false-alert test population did not reproduce')
    return data


def signal(raw, transactions):
    joined = market.market_features(transactions, raw)
    total = transactions.groupby(KEYS)[market.VOLUME].sum().rename('market_quantity').reset_index()
    joined = joined.merge(total, on=KEYS, how='left', validate='one_to_one').merge(
                         raw[KEYS + [market.VOLUME]], on=KEYS, validate='one_to_one')
    joined['share_of_national_volume_available'] = joined.market_quantity / joined[market.VOLUME]
    return joined


def decide(rows, rule):
    if rule is None:
        return rows[RULE].copy()
    lag = rule['lag']
    matched = (rows[f'share_of_current_volume_matched_{lag}'].ge(.8) & rows[f'share_of_prior_volume_matched_{lag}'].ge(.8) &
               rows[f'common_markets_{lag}'].ge(10) & rows.share_of_national_volume_available.between(.8, 1.2))
    mix, within = rows[f'mix_{lag}'], rows[f'within_market_price_{lag}']
    mix_share = mix / (mix.abs() + within.abs())
    reject = matched & (mix + within).gt(0) & mix.gt(0) & mix_share.ge(rule['min_mix_share']) & (
        rows[f'fraction_up_{lag}'].le(rule['max_breadth']))
    eligible = ~rows[BASE] if rule['scope'] == 'additional' else True
    return rows[RULE] & ~(eligible & reject)


def evaluate(rows, sent):
    panel = rows.assign(sent=sent)
    firsts = []
    for (item, fold), block in panel.groupby(['item', 'fold']):
        positives = block[block.spike_label.eq(1)]
        for run, dates in positives.groupby('run_id'):
            original = dates.loc[dates[RULE], DATE].min()
            base = dates.loc[dates[BASE], DATE].min()
            first = dates.loc[dates.sent, DATE].min()
            firsts.append(dict(item=item, fold=fold, run_id=run, start=dates[DATE].min(), base=base, old_first=original, new_first=first))
    dates = pd.DataFrame(firsts)
    covered = dates.old_first.notna()
    early = covered & dates.base.notna() & dates.old_first.lt(dates.base)
    new = dates.new_first.notna()
    return dict(n=len(rows), episodes=len(dates), baseline_detected=int(covered.sum()), detected=int(new.sum()),
        lost=int((covered & ~new).sum()), later=int(dates.new_first.gt(dates.old_first).sum()), early=int(early.sum()),
        early_kept=int((early & dates.new_first.eq(dates.old_first)).sum()),
        fp=int((panel.sent & panel.spike_label.eq(0)).sum()), tp=int((panel.sent & panel.spike_label.eq(1)).sum())), dates


def freeze(args):
    raw = read(args.data).rename(columns={'품목명': 'item'})
    a = raw[raw[DATE].lt(START)]
    transactions = read(args.markets).rename(columns={'품목명': 'item'})
    transactions = transactions[transactions[DATE].lt(START)]
    rows = historical(args.data).merge(signal(a, transactions), on=KEYS, validate='one_to_one')
    if not rows.future_date.lt(START).all():
        raise ValueError('A threshold used a July or later label')
    past = []
    for index, rule in enumerate([None, *CANDIDATES]):
        summary, _ = evaluate(rows, decide(rows, rule))
        past.append(dict(index=index, **(rule or {}), **summary))
    table = pd.DataFrame(past)
    allowed = table[table.lost.eq(0) & table.later.eq(0) & table.early.eq(table.early_kept)]
    winner = int(allowed.sort_values(['fp', 'index']).iloc[0]['index'])
    args.out.mkdir(parents=True, exist_ok=False)
    table.to_csv(args.out / 'past_candidates.csv', index=False)
    c.writejson(args.out / 'frozen_market_rule.json', dict(rule=[None, *CANDIDATES][winner], candidate=winner,
        baseline_fp=int(table.iloc[0].fp), past_fp=int(table.loc[table['index'].eq(winner), 'fp'].iat[0]),
        market_input_sha256=c.sha(args.markets), national_input_sha256=c.sha(args.data), script_sha256=c.sha(Path(__file__)),
        selection='Minimize earlier-fold false alarms without dropping or delaying any previously detected episode.',
        outcomes_max=str(rows.future_date.max()), days=[5, 9], threshold=.2))
    print(table[table['index'].isin([0, winner])].to_string(index=False), flush=True)


def run_test(args):
    path = args.out / 'frozen_market_rule.json'
    settings = json.loads(path.read_text(encoding='utf-8'))
    if settings['script_sha256'] != c.sha(Path(__file__)) or settings['market_input_sha256'] != c.sha(args.markets) or (
            settings['national_input_sha256'] != c.sha(args.data)):
        raise ValueError('The frozen design or calibration sources changed')
    dates = test_reference()
    raw = read(args.data)
    old = read(args.markets)
    fresh = read(args.market_update)
    old = old[old[DATE].lt(fresh[DATE].min())]
    transactions = pd.concat([old, fresh], ignore_index=True).rename(columns={'품목명': 'item'})
    if transactions.duplicated(KEYS + [market.MARKET]).any():
        raise ValueError('The market input contains duplicate rows')
    features = signal(raw[raw[DATE].le(dates[DATE].max())], transactions)
    rows = dates.merge(features, on=KEYS, validate='one_to_one')
    if len(rows) != 476 or not rows.share_of_national_volume_available.notna().all():
        raise ValueError('Not all 476 origin dates have market observations; do not treat missing as agreement')
    results = []
    for label, rule in [('reference_78', None), ('past_selected_market_rule', settings['rule'])]:
        actions = decide(rows, rule)
        summary, timeline = evaluate(rows, actions)
        results.append(dict(method=label, **summary))
        timeline.to_csv(args.out / f'{label}_first_alerts.csv', index=False)
        if label == 'past_selected_market_rule':
            rows.assign(market_alert=actions).to_csv(args.out / 'test_decisions.csv', index=False)
    reference = results[0]
    if (reference['detected'], reference['early'], reference['fp']) != (36, 6, 78):
        raise ValueError('The comparator did not reproduce the same 36 events, 6 early warnings, and 78 false alarms')
    pd.DataFrame(results).to_csv(args.out / 'test_summary.csv', index=False)
    print(pd.DataFrame(results).to_string(index=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('freeze', 'test'))
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--markets', type=Path, required=True)
    parser.add_argument('--market-update', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.stage == 'test' and args.market_update is None:
        parser.error('test requires --market-update')
    (freeze if args.stage == 'freeze' else run_test)(args)


if __name__ == '__main__':
    main()
