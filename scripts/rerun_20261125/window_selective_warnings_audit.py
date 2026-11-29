"""Audit the selected filters and compare crop-specific policies on matched origins."""

import argparse
import json
from pathlib import Path

import pandas as pd

import core as c
from post_qwen_model_screen import DATE, PRICE
from window_episode_alert_audit import paired_counts


def freeze_each_crop(historical):
    choices = []
    for item, frame in historical.groupby('item'):
        base = frame[frame.model.eq('TabPFN')].set_index('fold')
        winners = []
        for (model, policy), group in frame[~frame.model.isin(['CatBoost', 'TabPFN'])].groupby(['model', 'policy']):
            part = group.set_index('fold').reindex(base.index)
            if part.lost_tab.sum() == 0 and part.fp.lt(base.fp).sum() >= 2 and part.fp.sum() < base.fp.sum():
                winners.append((int(part.fp.sum()), model, policy))
        choice = min(winners) if winners else (int(base.fp.sum()), 'TabPFN', 'original')
        choices.append(dict(item=item, model=choice[1], policy=choice[2], qualifying=len(winners), past_false=choice[0]))
    return pd.DataFrame(choices)


def outcome_table(alerts):
    positives = alerts[alerts.positive_run.ge(0)]
    grouped = positives.groupby(['item', 'positive_run'])[['alert_candidate', 'alert_base']].any()
    negatives = alerts[alerts.spike_label.eq(0)]
    return dict(detected=int(grouped.alert_candidate.sum()), lost=int((grouped.alert_base & ~grouped.alert_candidate).sum()),
                fp=int(negatives.alert_candidate.sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--directory', required=True, type=Path)
    args = parser.parse_args()
    out = args.directory
    history_path = out / 'past_per_crop_quarter.csv'
    history = pd.read_csv(history_path)
    crops = freeze_each_crop(history)
    crops.to_csv(out / 'crop_frozen_selection.csv', index=False)
    c.writejson(out / 'crop_selection_protocol.json', dict(historical_sha256=c.sha(history_path),
        script_sha256=c.sha(Path(__file__)), rule='Preserve every TabPFN interval in the four past forward folds and reduce false alerts in at least two folds.'))
    frozen = json.loads((out / 'frozen_selection.json').read_text(encoding='utf-8'))
    scored = pd.read_csv(out / 'test_alerts.csv', parse_dates=[DATE, 'future_date'])
    raw = pd.read_csv(args.data, parse_dates=[DATE])
    prices = {item: g.set_index(DATE)[PRICE].sort_index() for item, g in raw.groupby('item')}
    options = [(model, config['pair']) for model, config in frozen.items()]
    options += [('previous_repeat', ['previous_repeat', 'fixed']), ('crop_specific', None)]
    summaries, comparisons = [], []
    for name, pair in options:
        flag = scored.merge(crops[['item', 'model', 'policy']], on=['item', 'model', 'policy'],
                            validate='many_to_one') if pair is None else scored[scored.model.eq(pair[0]) & scored.policy.eq(pair[1])]
        flag = flag.rename(columns={'tab_alert': 'alert_base', 'alert': 'alert_candidate'})
        if len(flag) != 476 or flag.duplicated(['item', DATE]).any():
            raise ValueError('The choice is not matched to the original issue dates')
        comparisons.append(paired_counts(flag, prices, name)[0])
        summaries.append(dict(choice=name, **outcome_table(flag)))
    summary = pd.DataFrame(summaries)
    summary.to_csv(out / 'audited_comparison.csv', index=False)
    pd.concat(comparisons, ignore_index=True).to_csv(out / 'paired_alert_deltas.csv', index=False)
    false = scored[scored.model.eq('TabPFN') & scored.alert & scored.spike_label.eq(0)].copy()
    lagged = []
    for row in false.to_dict('records'):
        item, date = row['item'], row[DATE]
        series = prices[item]
        window = series.loc[date + pd.Timedelta(days=5):date + pd.Timedelta(days=9)]
        lagged.append(float(window.max() / series.loc[date] - 1.))
    false['realized_max_rise'] = lagged
    false['rise_band'] = pd.cut(false.realized_max_rise, [-float('inf'), .10, .15, .20], right=False,
                                labels=['under_10pct', '10_to_15pct', '15_to_20pct'])
    counts = false.groupby(['item', 'rise_band'], observed=False).size().rename('count').reset_index()
    counts.to_csv(out / 'baseline_false_alarm_severity.csv', index=False)
    print(summary.to_string(index=False))
    print(false.rise_band.value_counts().to_string())


if __name__ == '__main__':
    main()
