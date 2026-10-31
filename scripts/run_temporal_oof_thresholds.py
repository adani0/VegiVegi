"""Compare single-quarter and pooled expanding-window F1 thresholds.

Baseline price/volume/calendar predictors only. External features are excluded
so weather-standardization issues cannot contaminate this comparison.
The exact +7 observed-record / +20% target and estimator settings are unchanged.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score, average_precision_score
import run_market_weather_event_models as market
import run_prediction_models as national

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'model_results' / 'temporal_oof_thresholds'
FOLDS = [('2024-10-01', '2024-12-31'), ('2025-01-01', '2025-03-31'),
         ('2025-04-01', '2025-06-30'), ('2025-07-01', '2025-09-30'),
         ('2025-10-01', '2025-12-31')]

def fit(estimator, name, frame, features):
    y = frame.spike_label.astype(int).to_numpy()
    if len(np.unique(y)) != 2:
        raise ValueError('Training split must contain both classes')
    kwargs = {'model__sample_weight': market.class_weights(y)} if name == 'HistGradientBoosting' else {}
    model = clone(estimator)
    model.fit(frame[features], y, **kwargs)
    return model

def threshold(y, score):
    # A single-class quarter provides no identifiable F1 optimum.
    if len(np.unique(y)) != 2:
        return None
    return market.choose_threshold(y, score)

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    raw_market, raw_national = market.load_data(), national.load_data()
    counts, metrics, oof_rows, test_rows = [], [], [], []
    for scope, raw, module in [('national', raw_national, national), ('market', raw_market, market)]:
        estimators = national.model_definitions() if scope == 'national' else market.models()
        for item in market.ITEMS:
            frame, features = (national.build_item_features(raw[raw['품목명'] == item]) if scope == 'national'
                               else market.build_features(raw[raw['품목명'] == item]))
            assert 'future_date' not in features
            assert not set(features) & set(market.WEATHER_FEATURES + market.IMPORT_FEATURES)
            usable = frame.dropna(subset=['spike_label']).copy()
            final_train = usable[(usable['경매일자'] <= module.VALID_END) & (usable.future_date <= module.VALID_END)]
            test = usable[usable['경매일자'] >= module.TEST_START].copy()
            assert final_train.future_date.max() < test['경매일자'].min()
            for name, estimator in estimators.items():
                print(f'{scope} {item} {name}', flush=True)
                parts = []
                single = None
                for start, end in FOLDS:
                    start, end = pd.Timestamp(start), pd.Timestamp(end)
                    train = usable[(usable['경매일자'] < start) & (usable.future_date < start)]
                    valid = usable[(usable['경매일자'] >= start) & (usable['경매일자'] <= end) & (usable.future_date <= end)]
                    assert train.future_date.max() < valid['경매일자'].min()
                    assert valid.future_date.max() <= end
                    model = fit(estimator, name, train, features)
                    score = model.predict_proba(valid[features])[:, 1]
                    y = valid.spike_label.astype(int).to_numpy()
                    th = threshold(y, score)
                    counts.append(dict(scope=scope, item=item, model=name, fold_start=str(start.date()),
                                       fold_end=str(end.date()), train_n=len(train), valid_n=len(valid),
                                       valid_positive=int(y.sum()), fold_threshold=th,
                                       threshold_identifiable=th is not None))
                    p = pd.DataFrame(dict(date=valid['경매일자'].to_numpy(), actual=y, score=score))
                    p['fold_start'], p['scope'], p['item'], p['model'] = str(start.date()), scope, item, name
                    if scope == 'market':
                        p['market_code'] = valid['도매시장코드'].to_numpy()
                    parts.append(p)
                    if end == module.VALID_END:
                        # Reproduce the old algorithm even for a zero-positive
                        # quarter, but explicitly mark its threshold as undefined.
                        single = market.choose_threshold(y, score)
                        single_ok = th is not None
                pooled = pd.concat(parts, ignore_index=True)
                oof_rows.append(pooled)
                pooled_th = threshold(pooled.actual.to_numpy(), pooled.score.to_numpy())
                if pooled_th is None:
                    raise ValueError(f'Pooled OOF lacks both classes: {scope}/{item}')
                final = fit(estimator, name, final_train, features)
                score = final.predict_proba(test[features])[:, 1]
                actual = test.spike_label.astype(int).to_numpy()
                for method, th, identifiable in [('single_quarter', single, single_ok), ('pooled_oof', pooled_th, True)]:
                    pred = (score >= th).astype(int)
                    metrics.append(dict(scope=scope, item=item, model=name, method=method,
                        threshold=float(th), threshold_identifiable=identifiable, test_samples=len(test),
                        test_positive=int(actual.sum()), alert_count=int(pred.sum()),
                        true_positive=int(((pred == 1) & (actual == 1)).sum()),
                        false_positive=int(((pred == 1) & (actual == 0)).sum()),
                        average_precision=average_precision_score(actual, score),
                        precision=precision_score(actual, pred, zero_division=0),
                        recall=recall_score(actual, pred, zero_division=0),
                        f1=f1_score(actual, pred, zero_division=0), accuracy=accuracy_score(actual, pred)))
                    p = pd.DataFrame(dict(date=test['경매일자'].to_numpy(), actual=actual, score=score, predicted=pred))
                    p['scope'], p['item'], p['model'], p['method'], p['threshold'] = scope, item, name, method, th
                    if scope == 'market':
                        p['market_code'] = test['도매시장코드'].to_numpy()
                    test_rows.append(p)
            # Checkpoint after each commodity, preserving other experiment folders.
            pd.DataFrame(counts).to_csv(OUT/'fold_diagnostics.csv', index=False, encoding='utf-8-sig')
            pd.DataFrame(metrics).to_csv(OUT/'metrics.csv', index=False, encoding='utf-8-sig')
    result = pd.DataFrame(metrics)
    pd.concat(oof_rows, ignore_index=True).to_csv(OUT/'oof_predictions.csv', index=False, encoding='utf-8-sig')
    pd.concat(test_rows, ignore_index=True).to_csv(OUT/'test_predictions.csv', index=False, encoding='utf-8-sig')
    keys = ['scope', 'item', 'model']
    paired = result[result.method == 'single_quarter'].merge(result[result.method == 'pooled_oof'], on=keys, suffixes=('_single', '_oof'))
    for c in ['average_precision','precision','recall','f1','accuracy','alert_count']:
        paired[f'delta_{c}'] = paired[f'{c}_oof'] - paired[f'{c}_single']
    assert np.allclose(paired.delta_average_precision, 0)
    paired.to_csv(OUT/'paired_comparison.csv', index=False, encoding='utf-8-sig')
    (OUT/'protocol.json').write_text(json.dumps(dict(folds=FOLDS,
        selection='F1 maximization on concatenated expanding-window OOF predictions',
        final_training_end='2025-12-31', test_start='2026-01-01',
        target='price 7 observed rows later >= current price * 1.20',
        safeguards=['label-end purge at every train/validation boundary', 'external features excluded',
                    'identical final model scores for both threshold methods', 'no test-based threshold tuning'],
        limitation='Test period was examined in prior experiments; it is a comparative holdout, not an untouched confirmatory test.'), indent=2), encoding='utf-8')
    print(paired.groupby('scope')[[f'delta_{c}' for c in ['precision','recall','f1','accuracy','alert_count']]].mean().round(4).to_string())
    write_report(result, paired, pd.DataFrame(counts))

def write_report(result, paired, counts):
    lines = ['# Temporal OOF threshold comparison', '',
        'Target: +20% price increase at the seventh subsequent observed trading record.',
        'Forecast origin: after the current trading day closes.',
        'Five expanding-window validation quarters: 2024Q4 through 2025Q4; initial training starts in 2024Q1.',
        'Every fold purges origins with labels extending beyond the training or validation boundary.',
        'Both threshold methods use exactly the same final model and test scores. AP must be identical.',
        'The single-quarter control reproduces the old algorithm, including its arbitrary threshold when no validation positives exist.',
        'Only baseline features are used. Existing model and external-feature experiment files are preserved.', '',
        '## Mean test metrics (four commodities x four models per scope)', '',
        '| Scope | Method | Precision | Recall | F1 | Accuracy | Mean alerts |',
        '|---|---|---:|---:|---:|---:|---:|']
    for (scope, method), g in result.groupby(['scope','method']):
        values = [g[c].mean() for c in ['precision','recall','f1','accuracy','alert_count']]
        lines.append(f'| {scope} | {method} | ' + ' | '.join(f'{v:.4f}' for v in values) + ' |')
    lines += ['', '## National onion validation coverage', '', '| Quarter start | Samples | Positive rows |', '|---|---:|---:|']
    onion = counts[(counts.scope=='national') & (counts.item=='양파') & (counts.model=='LogisticRegression')]
    for r in onion.itertuples():
        lines.append(f'| {r.fold_start} | {r.valid_n} | {r.valid_positive} |')
    lines += ['', 'Positive rows are overlapping forecast origins, not independent shock events.', '',
        '## National onion threshold comparison', '', '| Model | Method | Threshold | Precision | Recall | F1 | Alerts | False alerts |',
        '|---|---|---:|---:|---:|---:|---:|---:|']
    for r in result[(result.scope=='national') & (result.item=='양파')].itertuples():
        lines.append(f'| {r.model} | {r.method} | {r.threshold:.6f} | {r.precision:.4f} | {r.recall:.4f} | {r.f1:.4f} | {r.alert_count} | {r.false_positive} |')
    lines += ['', '## Interpretation limits', '',
        '- Threshold selection cannot improve AP because ranking scores are unchanged.',
        '- Pooled OOF gives every validation row equal weight; older and newer models may have different score calibration.',
        '- More validation positives make F1 selection possible; they do not guarantee temporal stability or better test F1.',
        '- Market-level observations and overlapping targets are dependent; these are descriptive paired comparisons without significance claims.',
        '- The 2026 test period was previously inspected. No threshold is selected using it, but an untouched future period is needed for confirmation.',
        '- NeuralProphet is excluded: its price-to-event threshold defines a different decision procedure.',
        '- Use this result to resolve the zero-positive validation problem; do not choose thresholds from the best test result.', '']
    (OUT/'report.md').write_text('\n'.join(lines), encoding='utf-8')

if __name__ == '__main__':
    main()
