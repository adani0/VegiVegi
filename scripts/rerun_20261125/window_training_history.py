"""Measure the effect of added training years on five-to-nine-day spike warnings."""

import argparse
from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

import window_weather_incremental_warning as audit


DATE, KEYS = audit.DATE, audit.KEYS
HORIZON = pd.Timedelta(days=9)
EXTENDED = pd.Timestamp('2022-01-01')
ORIGINAL = pd.Timestamp('2024-01-01')
MODEL_TYPES = ('lr', 'hgb')
WINDOWS = ('short', 'long', 'long_weighted')
SCORES = [f'{model}_{window}' for model, window in product(MODEL_TYPES, WINDOWS)]
# Use the same causally observed inputs in all arms, including in the early study.
INPUTS = [name for name in audit.PRICE if not name.endswith('season_residual')]


def official_rows(reference_path, history_path):
    reference, older = (audit.tail.read(path) for path in (reference_path, history_path))
    required = [*KEYS, audit.trend.PRICE, '거래물량_kg', '거래금액_원']
    overlap = older[older[DATE].ge(reference[DATE].min())][required]
    first = reference[reference[DATE].between(overlap[DATE].min(), overlap[DATE].max())][required]
    if overlap.empty or not (first.sort_values(KEYS).reset_index(drop=True)
                             .equals(overlap.sort_values(KEYS).reset_index(drop=True))):
        raise ValueError('Historical and original aT data disagree in the overlap')
    full = pd.concat([older[older[DATE].lt(ORIGINAL)], reference], ignore_index=True)
    if full.duplicated(KEYS).any() or full[DATE].min() < EXTENDED:
        raise ValueError('Official source dates or crop keys are invalid')
    state = audit.trend.known_windows(full)
    state['target'] = (state['future_peak'] >= 1.2 * state[audit.trend.PRICE]).astype(int)
    ends = full.groupby('item')[DATE].max()
    return state[state.end_of_window.le(state.item.map(ends)) & state.observed_future_return.notna()]


def score(state, base, cutoff, short_start, long_start):
    origins = base.drop(columns=INPUTS, errors='ignore')
    data = origins.merge(state[[*KEYS, 'target', *INPUTS]], on=KEYS, validate='one_to_one')
    if len(data) != len(base) or not data.spike_label.eq(data.target).all():
        raise ValueError(f'Recomputed official labels differ for {cutoff.date()}')
    known = state[state.end_of_window.lt(cutoff) & state[DATE].ge(long_start)]
    output = []
    for item, current in data.groupby('item'):
        long = known[known.item.eq(item)]
        short = long[long[DATE].ge(short_start)]
        # Keep this recency weighting fixed. An example one year old has weight 0.5.
        weights = np.exp2(-(cutoff - long[DATE]).dt.days / 365.25)
        current = current.copy()
        for model in MODEL_TYPES:
            for name, training, weight in (('short', short, None), ('long', long, None),
                                           ('long_weighted', long, weights)):
                if training.target.nunique() != 2:
                    raise ValueError(f'Not enough positive periods for {item}, {cutoff.date()}')
                estimator = audit.learner(model)
                options = {} if weight is None else {f'{estimator.steps[-1][0]}__sample_weight': weight}
                fitted = estimator.fit(training[INPUTS], training.target, **options)
                current[f'{model}_{name}'] = fitted.predict_proba(current[INPUTS])[:, 1]
        current['count_short'] = len(short)
        current['count_long'] = len(long)
        current['positive_short'] = short.target.sum()
        current['positive_long'] = long.target.sum()
        output.append(current)
    print(f'{cutoff.date()}: {len(known)} fully resolved training origins, {len(base)} scored origins', flush=True)
    return pd.concat(output, ignore_index=True)


def early_year(state):
    records = []
    for cutoff in pd.to_datetime(['2024-07-01', '2024-10-01']):
        end = cutoff + pd.offsets.QuarterBegin(startingMonth=1)
        part = state.loc[state[DATE].between(cutoff, end, inclusive='left'), KEYS + ['target']]
        part = part.rename(columns={'target': 'spike_label'}).assign(fold=str(cutoff.date()))
        records.append(score(state, part, cutoff, cutoff - pd.DateOffset(months=6),
                             cutoff - pd.DateOffset(months=18)))
    return pd.concat(records, ignore_index=True)


def ranking(frame, split):
    records = []
    for item, band in [('ALL', frame), *frame.groupby('item')]:
        if band.spike_label.nunique() < 2:
            continue
        records.extend(dict(split=split, item=item, model=name, n=len(band), positives=int(band.spike_label.sum()),
                            ap=average_precision_score(band.spike_label, band[name])) for name in SCORES)
    return records


def cuts(past):
    thresholds = {}
    for name in SCORES:
        thresholds[name] = {item: float(audit.budget.cutoff(band[name].to_numpy(), .10)[0])
                            for item, band in past[past.spike_label.eq(0)].groupby('item')}
    return thresholds


def fit_gates(past):
    records = []
    protected = past[DATE] + HORIZON
    for model in SCORES:
        for group, margin in product(('pooled', 'crop'), (.0, .025, .075)):
            candidate = (model, margin, group, 'all', None)
            spec = audit.learn_rule(past, candidate)
            removed_fp, removed_tp = audit.removals(past, spec)
            if removed_tp:
                raise ValueError('The fitted cutoff removed an observed true alert')
            forward = []
            for fold in sorted(past.fold.unique())[1:]:
                learned = audit.learn_rule(past[protected.lt(pd.Timestamp(fold))], candidate)
                forward.append(audit.removals(past[past.fold.eq(fold)], learned))
            records.append(dict(score=model, mode=group, margin=margin, fit_fp=removed_fp,
                                forward_fp=sum(f[0] for f in forward), forward_tp=sum(f[1] for f in forward), spec=spec))
    picks = {}
    for window in WINDOWS:
        eligible = [row for row in records if row['score'].endswith('_'+window)]
        picks[window+'_past_fit'] = max(eligible, key=lambda r: (r['fit_fp'], -r['forward_tp'], r['forward_fp']))
        picks[window+'_protected'] = max(({'spec': None, 'fit_fp': 0, 'forward_fp': 0, 'forward_tp': 0},
                                        *(r for r in eligible if r['forward_tp'] == 0)),
                                        key=lambda r: (r['forward_fp'], r['fit_fp']))
    return picks, records


@threadpool_limits.wrap(limits=2)
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('official', 'older', 'archive', 'out'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    state = official_rows(args.official, args.older)
    earlier = early_year(state)
    book = audit.base_70(audit.tail.read(args.archive/'past_predictions.csv', ('future_date',)), args.archive, 'past')
    if [int((book.anchor_70 & book.spike_label.eq(y)).sum()) for y in (0, 1)] != [115, 68]:
        raise ValueError('The prior 70-FP alert rule failed to reproduce on prior folds')
    past = pd.concat([score(state, group, pd.Timestamp(fold), ORIGINAL, EXTENDED)
                      for fold, group in book.groupby('fold')], ignore_index=True)
    levels = cuts(past)
    rules, scanned = fit_gates(past)
    past.to_csv(args.out/'past_predictions.csv', index=False)
    earlier.to_csv(args.out/'historical_2024_predictions.csv', index=False)
    pd.DataFrame(scanned).drop(columns='spec').to_csv(args.out/'past_gates.csv', index=False)
    audit.c.writejson(args.out/'protocol_before_test.json', dict(
        features=INPUTS, days=[5, 9], spike=.2, start_short=ORIGINAL, start_long=EXTENDED, historical_year=2024,
        absolute_cutoffs=levels, gate_specs=rules, ref_sha=audit.c.sha(args.official),
        older_sha=audit.c.sha(args.older), script_sha=audit.c.sha(Path(__file__))
    ))
    frozen = audit.base_70(audit.tail.read(args.archive/'test_predictions.csv'), args.archive, 'test')
    result = score(state, frozen, audit.veto.START, ORIGINAL, EXTENDED)
    initial, _ = audit.metric(result, result.anchor_70)
    if [initial[key] for key in ('n', 'fp', 'tp', 'detected', 'early')] != [476, 70, 72, 36, 6]:
        raise ValueError('The late-2026 alert rule failed to reproduce')
    rows = [dict(method='reference', **initial)]
    dates = []
    for key, spec in rules.items():
        alert = audit.decide(result, spec['spec'])
        metrics, first = audit.metric(result, alert)
        rows.append(dict(method=key, past_dropped=spec['fit_fp'], past_forward_dropped_tp=spec['forward_tp'], **metrics))
        dates.append(first.assign(method=key))
        result['sent_'+key] = alert
    alerts = pd.DataFrame(rows)
    alerts.to_csv(args.out/'test_alert_gates.csv', index=False)
    pd.concat(dates, ignore_index=True).to_csv(args.out/'test_first_alerts.csv', index=False)
    absolute = []
    for split, frame in (('past', past), ('late_2026', result)):
        for name, thresholds in levels.items():
            alert = frame[name].ge(frame.item.map(thresholds))
            y = frame.spike_label.eq(1)
            absolute.append(dict(split=split, model=name, tp=int((alert & y).sum()), fp=int((alert & ~y).sum())))
    pd.DataFrame(absolute).to_csv(args.out/'fixed_fpr_counts.csv', index=False)
    ranks = pd.DataFrame([*ranking(earlier, '2024H2'), *ranking(past, 'past_2025_26'), *ranking(result, 'late_2026')])
    ranks.to_csv(args.out/'ranking_ap.csv', index=False)
    result.to_csv(args.out/'test_predictions.csv', index=False)
    print(ranks[ranks.item.eq('ALL')].pivot(index='model', columns='split', values='ap').round(4), flush=True)
    print(pd.DataFrame(absolute).to_string(index=False), flush=True)
    print(alerts.to_string(index=False), flush=True)


if __name__ == '__main__':
    main()

