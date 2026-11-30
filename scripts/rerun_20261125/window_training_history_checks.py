"""Compare warning counts in 2024 and inspect recall by matched warning dates."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

import window_training_history as experiment


def intervals(frame, split):
    origin = frame[experiment.DATE]
    ids = ((origin - origin.min()).dt.days // 14).to_numpy()
    blocks = [np.flatnonzero(ids == label) for label in np.unique(ids)]
    rng = np.random.default_rng(911)
    draws = [np.concatenate([blocks[i] for i in rng.integers(len(blocks), size=len(blocks))]) for _ in range(799)]
    target = frame.spike_label.to_numpy()
    output = []
    for model in experiment.MODEL_TYPES:
        longer = frame[model + '_long'].to_numpy()
        shorter = frame[model + '_short'].to_numpy()
        def ap_difference(row):
            return average_precision_score(target[row], longer[row]) - average_precision_score(target[row], shorter[row])
        samples = [ap_difference(row) for row in draws if np.unique(target[row]).size == 2]
        low, high = np.quantile(samples, [.025, .975])
        output.append(dict(split=split, model=model, ap_difference=ap_difference(np.arange(len(frame))),
                           blocks=len(blocks), lower=low, upper=high))
    return output


@threadpool_limits.wrap(limits=2)
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('official', 'older', 'results'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    out = args.results
    before = json.loads((out / 'protocol_before_test.json').read_text())
    state = experiment.official_rows(args.official, args.older)

    date = experiment.DATE
    april, july = pd.to_datetime(['2024-04-01', '2024-07-01'])
    origins = state.loc[state[date].ge(april) & state.end_of_window.lt(july), experiment.KEYS + ['target']]
    origins = origins.rename(columns={'target': 'spike_label'})
    calibration = experiment.score(state, origins, april, april - pd.DateOffset(months=6),
                                   april - pd.DateOffset(months=18))
    thresholds = experiment.cuts(calibration)
    experiment.audit.c.writejson(out / '2024_thresholds_from_q2.json', thresholds)

    early, past, test = [experiment.audit.tail.read(out / file) for file in (
        'historical_2024_predictions.csv', 'past_predictions.csv', 'test_predictions.csv')]
    absolute = []
    for name, cut in thresholds.items():
        for label, frame in [('2024Q2_calibration', calibration), *early.groupby('fold'), ('2024H2', early)]:
            sent = frame[name].ge(frame.item.map(cut))
            target = frame.spike_label.eq(1)
            absolute.append(dict(period=label, model=name, n=len(frame), spikes=int(target.sum()),
                                 tp=int((sent & target).sum()), fp=int((sent & ~target).sum())))
    counts = pd.DataFrame(absolute)
    counts.to_csv(out / '2024_fixed_fpr_counts.csv', index=False)
    spans = pd.DataFrame([row for split, frame in [('2024H2', early), ('past', past), ('late_2026', test)]
                          for row in intervals(frame, split)])
    spans.to_csv(out / 'ap_difference_14d_blocks.csv', index=False)

    comparison = []
    for model in experiment.MODEL_TYPES:
        a, b = [test[model + '_' + arm].ge(test.item.map(before['absolute_cutoffs'][model + '_' + arm]))
                for arm in ('short', 'long')]
        for target, label in [(1, 'TP'), (0, 'FP')]:
            relevant = test.spike_label.eq(target)
            comparison.append(dict(model=model, type=label, shared=int((a & b & relevant).sum()),
                                   only_short=int((a & ~b & relevant).sum()),
                                   only_long=int((~a & b & relevant).sum())))
    pd.DataFrame(comparison).to_csv(out / 'standalone_alert_overlap.csv', index=False)
    print(counts.to_string(index=False), flush=True)
    print(spans.to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
