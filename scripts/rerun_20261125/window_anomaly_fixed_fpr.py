"""Compare anomaly forecasters at the same past false-positive rate budget."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import window_fno_tail_forecast as forecast


MODELS = ('distance', 'logistic', 'cnn', 'fno', *forecast.ARMS)
BUDGETS = (.05, .10, .15)


def cutoff(scores, budget):
    unique = np.r_[-np.inf, np.unique(np.nextafter(scores, np.inf))]
    negative_sorted = np.sort(scores)
    exceed = len(scores) - np.searchsorted(negative_sorted, unique, side='left')
    index = np.flatnonzero(exceed <= int(np.floor(budget * len(scores))))[0]
    return unique[index], exceed[index]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', required=True, type=Path)
    a = parser.parse_args()
    past = forecast.read(a.source / 'past_predictions.csv', ('future_date',))
    if not past.future_date.lt(forecast.veto.START).all():
        raise ValueError('The budget could not be estimated from earlier outcomes')
    configurations = []
    for model in MODELS:
        col = model if model == 'distance' else f'{model}_anomaly'
        negative = past.loc[past.inside & past.upper_excursion.eq(0), col].dropna().to_numpy()
        for budget in BUDGETS:
            cut, fp = cutoff(negative, budget)
            configurations.append(dict(model=model, score=col, budget=budget, threshold=cut,
                                  past_negative=len(negative), past_fp=fp))
    pd.DataFrame(configurations).to_csv(a.source / 'past_false_alarm_budget_thresholds.csv', index=False)
    test = forecast.read(a.source / 'test_predictions.csv')
    output = []
    for rule in configurations:
        subset = test[test.inside].dropna(subset=[rule['score'], 'upper_excursion'])
        y = subset.upper_excursion.eq(1)
        active = subset[rule['score']].ge(rule['threshold'])
        tp = int((active & y).sum())
        fp = int((active & ~y).sum())
        output.append(dict(**rule, test_positives=int(y.sum()), test_negatives=int((~y).sum()), fp=fp, tp=tp,
                           precision=tp/max(1,tp+fp), recall=tp/max(1,y.sum()), fpr=fp/max(1,(~y).sum())))
    report = pd.DataFrame(output)
    report.to_csv(a.source / 'fixed_fpr_comparison.csv', index=False)
    print(report[report.budget.eq(.10)].drop(columns=['score', 'budget']).to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
