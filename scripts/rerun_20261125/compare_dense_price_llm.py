"""Compare archived price scores and Qwen on exactly matched dates and labels."""
from pathlib import Path
import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from cabbage_dense_test_20261128 import fit_rules
from llm_event_forecasting_20261128 import ROOT, dump


PRICE = ROOT / 'model_results/m2_eda_validation_20261126_v01/runs/LogisticRegression/separate/price_calendar'
KEY = ['item', 'role', 'date', 'target_date', 'actual']


def compare(run):
    predictions = pd.read_csv(run / 'predictions.csv')
    item, = predictions.item.unique()
    scores = predictions.pivot(index=KEY, columns='mode', values='score').reset_index()
    price = []
    for role, name in [('validation', 'oof.csv'), ('test', 'test.csv')]:
        rows = pd.read_csv(PRICE / name)
        rows = rows[rows.item.eq(item)].assign(role=role)
        price.append(rows.rename(columns={'경매일자': 'date', 'future_date': 'target_date',
                                         'spike_label': 'actual', 'score': 'price_calendar'}))
    aligned = scores.merge(pd.concat(price)[KEY + ['price_calendar']], on=KEY, how='left', validate='one_to_one')
    if aligned.price_calendar.isna().any():
        raise ValueError(f'Price baseline did not match all dates and labels for {item}')
    modes = ['price_calendar', 'numerical', 'retrieval']
    complete = aligned.dropna(subset=modes)
    if complete.role.value_counts().to_dict() != {'test': 148, 'validation': 53}:
        raise ValueError(f'Unexpected common sample: {complete.role.value_counts().to_dict()}')
    long = complete.melt(id_vars=KEY, value_vars=modes, var_name='mode', value_name='score')
    long.to_csv(run / 'matched_price_llm_predictions.csv', index=False, encoding='utf-8-sig')
    rules = fit_rules(long[long.role.eq('validation')])
    dump(run / 'matched_price_llm_thresholds.json', rules)
    rows = []
    for mode, g in long[long.role.eq('test')].groupby('mode'):
        y, score = g.actual.to_numpy(int), g.score.to_numpy(float)
        for rule, threshold in rules[mode].items():
            alert = score >= threshold
            tp, fp = int(y[alert].sum()), int((1-y)[alert].sum())
            rows.append(dict(item=item, mode=mode, rule=rule, n=len(g), positives=int(y.sum()),
                             prevalence=y.mean(), threshold=threshold,
                             ap=average_precision_score(y, score), brier=np.mean((y-score)**2),
                             tp=tp, fp=fp, precision=tp/(tp+fp) if tp+fp else 0,
                             recall=tp/y.sum(), f1=2*tp/(tp+fp+y.sum())))
    table = pd.DataFrame(rows)
    table.to_csv(run / 'matched_price_llm_metrics.csv', index=False, encoding='utf-8-sig')
    print(table.to_string(index=False))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('run', type=Path)
    compare(cli.parse_args().run)
