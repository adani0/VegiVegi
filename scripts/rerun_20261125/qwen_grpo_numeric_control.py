"""Measure how well the same 512 training origins support soft- and hard-label numerical prediction."""

import argparse
from datetime import date
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from llm_event_forecasting_20261128 import ITEMS, digest
from qwen_levy_grpo import soft_nce


def features(row):
    source = row['context']
    prices = np.array([round(p) for p in source['price_history_oldest_to_newest']], dtype=float)
    volumes = np.array([round(v / 1000, 1) for v in source['volume_history_oldest_to_newest']], dtype=float)
    if len(prices) != 14 or len(volumes) != 14 or (prices <= 0).any() or (volumes < 0).any():
        raise ValueError(f'Unexpected price and volume context for {row["task_id"]}')
    date_value = date.fromisoformat(row['date'])
    year_angle = 2 * math.pi * date_value.timetuple().tm_yday / 365.25
    week_angle = 2 * math.pi * date_value.weekday() / 7
    weather = source['weather']
    names = ['origin_rain_prev3_sum', 'origin_temperature_2m_mean_prev3']
    names += [f'ifs_{field}_d{i}' for field in ('rain_mm', 'temp_c') for i in range(1, 4)]
    return [*np.log(prices), *np.log1p(volumes), math.sin(year_angle), math.cos(year_angle), math.sin(week_angle),
            math.cos(week_angle), *(int(row['item'] == item) for item in ITEMS),
            *(np.nan if weather.get(name) is None else round(weather[name], 1) for name in names)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--examples', type=Path, required=True)
    parser.add_argument('--training-manifest', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.training_manifest.read_text(encoding='utf-8'))
    if digest(args.examples) != manifest['examples_sha256']:
        raise ValueError('Training manifest and examples do not match')
    rows = json.loads(args.examples.read_text(encoding='utf-8'))
    by_id = {row['task_id']: row for row in rows}
    train = [by_id[task_id] for task_id in manifest['selected']]
    if (len(train) != 512 or len({r['task_id'] for r in train}) != 512
            or any(r['split'] != 'train' or r['target_date'] >= '2025-10-01' for r in train)):
        raise ValueError('Expected the same 512 chronological training origins as GRPO')
    heldout = [row for row in rows if row['split'] != 'train']
    x_train, x_test = (np.array([features(row) for row in group]) for group in (train, heldout))
    q_train = np.array([row['teacher'] for row in train])
    prediction = pd.DataFrame([{key: row[key] for key in ('task_id', 'date', 'item', 'split', 'actual', 'teacher')} for row in heldout])
    if prediction.groupby('split').size().to_dict() != {'test': 592, 'validation': 276}:
        raise ValueError('Incomplete holdout dates')
    for name, labels in [('numeric_soft', q_train), ('numeric_outcome', np.array([r['actual'] for r in train]))]:
        estimator = make_pipeline(SimpleImputer(strategy='median', add_indicator=True), StandardScaler(),
                                  LogisticRegression(C=1.0, max_iter=2000))
        # Weighted copies are the Bernoulli cross-entropy for a target probability, without resampling observations.
        estimator.fit(np.vstack([x_train, x_train]), np.r_[np.ones(len(train)), np.zeros(len(train))],
                      logisticregression__sample_weight=np.r_[labels, 1 - labels])
        prediction[name] = estimator.predict_proba(x_test)[:, 1]
    rates = pd.DataFrame(train).groupby('item')['actual'].mean()
    prediction['historical_rate'] = prediction['item'].map(rates)
    metrics = []
    for split, period in prediction.groupby('split'):
        for crop, group in [('ALL', period), *period.groupby('item')]:
            for model in ('numeric_soft', 'numeric_outcome', 'teacher', 'historical_rate'):
                actual, probability = group['actual'], group[model]
                metrics.append(dict(split=split, item=crop, model=model, origins=len(group), positives=int(actual.sum()),
                                    nce=np.mean([soft_nce(p, q) for p, q in zip(probability, group.teacher, strict=True)]),
                                    brier=brier_score_loss(actual, probability),
                                    log_loss=log_loss(actual, probability, labels=[0, 1]),
                                    ap=average_precision_score(actual, probability) if actual.sum() else None))
    table = pd.DataFrame(metrics)
    args.out.mkdir(parents=True, exist_ok=False)
    prediction.to_csv(args.out / 'predictions.csv', index=False, encoding='utf-8-sig')
    table.to_csv(args.out / 'metrics.csv', index=False, encoding='utf-8-sig')
    (args.out / 'manifest.json').write_text(json.dumps(dict(
        train_origins=512, training_manifest_sha256=digest(args.training_manifest), examples_sha256=digest(args.examples),
        settings='Same 512 chronological origins; price, volume, calendar and selected weather; no report text',
        select_using_test=False), indent=2) + '\n', encoding='utf-8')
    print(table[table['item'].eq('ALL')].round(4).to_string(index=False))


if __name__ == '__main__':
    main()
