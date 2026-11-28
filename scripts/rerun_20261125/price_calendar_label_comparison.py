"""Keep the price-and-calendar model and evaluation dates fixed across target definitions."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

import core
from cabbage_dense_test_20261128 import fit_rules


ROOT = core.ROOT
SOURCE = ROOT / 'model_results/rerun_20261125_v01'
OUT = ROOT / 'model_results/green_onion_dense_20pct'
CONTROL = ROOT / 'model_results/m2_eda_validation_20261126_v01/runs/LogisticRegression/separate/price_calendar'
ITEMS = ('배추', '대파')
SPECS = (('endpoint', .20), ('endpoint', .15), ('endpoint', .10), ('within', .20))


def main():
    panel = pd.read_csv(SOURCE / 'national_ifs.csv', parse_dates=['경매일자', 'future_date'])
    tasks = pd.read_json(SOURCE / 'llm_tasks.json', convert_dates=False)
    columns = json.loads((CONTROL / 'feature_columns.json').read_text(encoding='utf-8'))
    archived = {role: pd.read_csv(CONTROL / filename) for role, filename in [('validation', 'oof.csv'), ('test', 'test.csv')]}
    metrics, forecasts = [], []
    for item in ITEMS:
        data = panel[panel.item.eq(item)].sort_values('경매일자').copy()
        valid_dates = set(tasks.loc[tasks.item.eq(item) & tasks.role.eq('validation'), 'date'])
        for kind, level in SPECS:
            sample = data.copy()
            by_horizon = [sample['가격_원kg'].shift(-i) for i in range(1, 8)]
            future = by_horizon[-1] if kind == 'endpoint' else pd.concat(by_horizon, axis=1).max(axis=1, skipna=False)
            sample['spike_label'] = (future/sample['가격_원kg']-1).ge(level).where(future.notna()).astype('Float64')
            validation = []
            with threadpool_limits(limits=2):
                for _, train, test in core.slices(sample):
                    p = test[['경매일자', 'future_date', 'spike_label']].copy()
                    p['score'] = core.predict(train, test, columns, 'LogisticRegression')
                    validation.append(p)
                test = sample[sample['경매일자'].ge('2026-01-01') & sample.spike_label.notna()]
                train = sample[sample.future_date.lt('2026-01-01') & sample.spike_label.notna()]
                heldout = test[['경매일자', 'future_date', 'spike_label']].copy()
                heldout['score'] = core.predict(train, test, columns, 'LogisticRegression')
            validation = pd.concat(validation)
            if kind == 'endpoint' and level == .20:
                for role, fresh in [('validation', validation), ('test', heldout)]:
                    old = archived[role][archived[role].item.eq(item)]
                    compare = fresh.assign(경매일자=fresh['경매일자'].dt.strftime('%Y-%m-%d')).merge(
                        old[['경매일자', 'score', 'spike_label']], on='경매일자', validate='one_to_one')
                    assert len(compare) == len(old) == len(fresh)
                    assert np.array_equal(compare.spike_label_x, compare.spike_label_y)
                    assert np.allclose(compare.score_x, compare.score_y, atol=1e-10)
            validation = validation[validation['경매일자'].dt.strftime('%Y-%m-%d').isin(valid_dates)]
            assert len(validation) == 53 and len(heldout) == 148
            a = validation.assign(mode='price_calendar', actual=validation.spike_label.astype(int))
            threshold = fit_rules(a)['price_calendar']['F1']
            y = heldout.spike_label.to_numpy(int)
            alert = heldout.score >= threshold
            tp, fp = int(y[alert].sum()), int((1-y)[alert].sum())
            metrics.append(dict(item=item, target=kind, pct=level, validation_n=len(validation),
                                validation_positives=int(validation.spike_label.sum()), test_n=len(y),
                                test_positives=int(y.sum()), base_rate=y.mean(),
                                ap=average_precision_score(y, heldout.score), threshold=threshold, tp=tp, fp=fp))
            forecasts.extend([d.assign(item=item, target=kind, pct=level, role=role) for role,d in
                              [('validation', validation), ('test', heldout)]])
    pd.concat(forecasts).to_csv(OUT / 'label_comparison_predictions.csv', index=False, encoding='utf-8-sig')
    report = pd.DataFrame(metrics)
    report.to_csv(OUT / 'label_comparison_metrics.csv', index=False, encoding='utf-8-sig')
    print(report.to_string(index=False))


if __name__ == '__main__':
    main()
