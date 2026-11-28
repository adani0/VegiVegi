"""Diagnose ranking, calibration and alarms on the four matched dense test sets."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from cabbage_dense_test_20261128 import fit_rules
from llm_event_forecasting_20261128 import ROOT


OUT = ROOT / 'model_results/four_crop_event_data_v01'
RESULTS = ROOT / 'model_results'
RUNS = ('cabbage_dense_test_20261128', 'green_onion_dense_20pct', 'four_crop_qwen_audit_new_crops')


def main():
    files = [pd.read_csv(RESULTS / run / 'predictions.csv', float_precision='round_trip') for run in RUNS]
    keys = ['item', 'role', 'date', 'target_date', 'actual']
    wide = pd.concat(files).pivot(index=keys, columns='mode', values='score').reset_index()
    panel = pd.read_csv(OUT / 'evaluation_origins.csv', float_precision='round_trip').rename(columns={'endpoint_20': 'actual'})
    fields = keys + ['price_calendar_score', 'combined_logistic_score', 'task_id']
    merged = wide.merge(panel[fields], on=keys, validate='one_to_one')
    if len(merged) != len(wide) or not np.allclose(merged.numerical, merged.combined_logistic_score):
        raise ValueError('Forecast scores or target dates disagree across sources')
    evidence = pd.read_csv(OUT / 'report_index.csv')[['task_id', 'report_document', 'evidence_status', 'report_age_days']]
    merged = merged.merge(evidence, on='task_id', validate='one_to_one')
    merged.to_csv(OUT / 'qwen_audit_predictions.csv', index=False, encoding='utf-8-sig')
    metrics, scores, frequencies = [], [], []
    for item, group in merged.groupby('item'):
        valid, test = group[group.role.eq('validation')], group[group.role.eq('test')]
        if len(test) != 148 or len(valid) != 53 or group.retrieval.isna().any():
            raise ValueError(f'Incomplete comparison for {item}')
        y = test.actual.to_numpy(int)
        for model in ('price_calendar_score', 'combined_logistic_score', 'retrieval'):
            v = valid.assign(mode=model, score=valid[model])
            rules = fit_rules(v)[model]
            s = test[model].to_numpy(float)
            for method, threshold in rules.items():
                alert = s >= threshold
                tp, fp = int(y[alert].sum()), int((1-y)[alert].sum())
                metrics.append(dict(item=item, model=model, method=method, n=len(test), positives=int(y.sum()),
                                    baseline_ap=y.mean(), ap=average_precision_score(y, s),
                                    brier=np.mean((s-y)**2), threshold=threshold, tp=tp, fp=fp))
        q = test.retrieval
        top = q.value_counts()
        ties = np.equal(q[y == 1].to_numpy()[:, None], q[y == 0].to_numpy()[None, :]).mean()
        scores.append(dict(item=item, validation_prevalence=valid.actual.mean(), test_prevalence=y.mean(),
                           validation_mean_score=valid.retrieval.mean(), test_mean_score=q.mean(),
                           median_score=q.median(), distinct_scores=q.nunique(), most_common_score=float(top.index[0]),
                           most_common_count=int(top.iloc[0]), top_three_count=int(top.iloc[:3].sum()),
                           positive_mean_score=q[y == 1].mean(), negative_mean_score=q[y == 0].mean(),
                           positive_negative_tie_rate=ties, roc_auc=roc_auc_score(y, q),
                           constant_validation_rate_brier=np.mean((valid.actual.mean()-y)**2),
                           missing_evidence=int(test.evidence_status.ne('ok').sum()),
                           distinct_report_documents=test.report_document.nunique(), median_report_age=test.report_age_days.median()))
        for p, h in test.groupby('retrieval', sort=True):
            frequencies.append(dict(item=item, score=p, n=len(h), positives=int(h.actual.sum())))
    m, s = pd.DataFrame(metrics), pd.DataFrame(scores)
    m.to_csv(OUT / 'qwen_failure_metrics.csv', index=False, encoding='utf-8-sig')
    s.to_csv(OUT / 'qwen_score_diagnostics.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(frequencies).to_csv(OUT / 'qwen_score_frequencies.csv', index=False, encoding='utf-8-sig')
    print(m[m.method.eq('F1')].round(4).to_string(index=False))
    print(s.round(4).to_string(index=False))


if __name__ == '__main__':
    main()
