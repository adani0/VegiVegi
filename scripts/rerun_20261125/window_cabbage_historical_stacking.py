"""Compare score combinations on earlier high-hurdle dates without reopening the test."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

import core as c
import window_breakout_cabbage_consensus as consensus
import window_breakout_extra_filter as screen
from window_required_rise_ablation import REQUIRED


DATE, CABBAGE = consensus.DATE, consensus.CABBAGE
INPUTS = ['rank_week_catboost', 'rank_base_hgb', 'rank_extra_trees', 'rank_point_max', 'rank_hurdle_support']
METHODS = ('hgb', 'cabbage_logistic', 'pooled_logistic')


def high_hurdle(records):
    return records[records[REQUIRED].gt(0) & records.rank_hurdle_support.lt(.30)]


def logistic_score(prior, current):
    y = prior.spike_label
    if y.nunique() < 2 or y.value_counts().min() < 3:
        return np.full(len(current), np.nan)
    model = LogisticRegression(C=.5, max_iter=1000)
    return model.fit(prior[INPUTS], y).predict_proba(current[INPUTS])[:, 1]


def evaluate(scored):
    valid = scored.dropna(subset=list(METHODS))
    records = []
    for fold, part in [('all_comparable', valid), *valid.groupby('fold')]:
        scores = {model: average_precision_score(part.spike_label, part[model]) if part.spike_label.nunique() == 2 else np.nan
                  for model in METHODS}
        records.append(dict(fold=fold, n=len(part), positives=int(part.spike_label.sum()), **scores))
    return pd.DataFrame(records)


@threadpool_limits.wrap(limits=2)
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('raw', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    earlier, _ = screen.historic_inputs(args.raw)
    folds = sorted(earlier.fold.unique())
    ranks, predictions, trace = [], [], []
    for fold in folds[1:]:
        block = earlier[earlier.fold.eq(fold)]
        known_scores = earlier[earlier.future_date.lt(fold)]
        ranked = high_hurdle(consensus.ranks(block, known_scores))
        cabbage = ranked[ranked.item.eq(CABBAGE)].copy()
        if ranks and not cabbage.empty:
            known = pd.concat(ranks)
            known = known[known.future_date.lt(fold)]
            local = known[known.item.eq(CABBAGE)]
            if known.fold.eq('test').any() or not known.future_date.lt(fold).all():
                raise ValueError('A future outcome could have reached the stack')
            cabbage['hgb'] = cabbage.rank_base_hgb
            cabbage['cabbage_logistic'] = logistic_score(local, cabbage)
            cabbage['pooled_logistic'] = logistic_score(known, cabbage)
            predictions.append(cabbage)
            trace.append(dict(fold=fold, train_cabbage=len(local), train_cabbage_spikes=int(local.spike_label.sum()),
                              train_pooled=len(known), train_pooled_spikes=int(known.spike_label.sum()),
                              scored_origins=len(cabbage), observed_spikes=int(cabbage.spike_label.sum())))
        ranks.append(ranked)
    if not predictions:
        raise ValueError('No dated historical comparison was available')
    scored = pd.concat(predictions, ignore_index=True)
    if scored.fold.eq('test').any():
        raise ValueError('The retrospective test may not be opened in this comparison')
    summary = evaluate(scored)
    scored[screen.CROP_DATE + ['fold', 'spike_label', 'future_date', *METHODS]].to_csv(args.out / 'historical_stacking_predictions.csv', index=False)
    pd.DataFrame(trace).to_csv(args.out / 'historical_stacking_training_trace.csv', index=False)
    summary.to_csv(args.out / 'historical_stacking_summary.csv', index=False)
    c.writejson(args.out / 'historical_stacking_protocol.json', dict(features=INPUTS, model='L2 logistic with C=.5',
        selection='Historical corroboration check only. Predict outcomes on past high-hurdle cabbage dates, '
                  'with no temperature, class weight or model search. One model uses past cabbage only and the other pools crops.',
        high_hurdle='Positive required rise, and the highest 30% of the past crop distribution. Same 5–9 day event with a 20% threshold.',
        evaluation='Each fold trains on strictly earlier resolved outcomes. AP on identical scored dates only.',
        source_sha256=screen.source_hashes(args.raw), script_sha256=c.sha(Path(__file__))))
    print(summary.to_string(index=False), flush=True)
    print(pd.DataFrame(trace).to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
