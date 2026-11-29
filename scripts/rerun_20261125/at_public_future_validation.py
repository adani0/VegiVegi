"""Evaluate frozen per-crop candidates on unused origins from one public price source."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

import core as c
from alert_policy_audit_20261126 import calibrate, threshold as alert_threshold
from ewma_alert_followup import BASE, TAB
from post_qwen_model_screen import DATE, KEY, PRICE, paired_test_ap
from rolling_price_model_followup import MONTH_DAY, causal_inputs, score


TEST_START = '2026-07-01'
VALIDATION = [*c.FOLDS[1:], ('2026-01-01', '2026-03-31'), ('2026-04-01', '2026-06-30')]
LAGS = (1, 3, 7, 14)
WINDOWS = (3, 7, 14)
MODELS = ('logistic', 'ewma', 'spline', 'hgb', 'catboost', 'tabpfn', 'ewma_tabpfn', 'probability_mean')
LABELS = {'logistic': '가격·달력 로지스틱', 'ewma': '가격 지수평활 로지스틱', 'spline': '가격·계절 스플라인',
          'hgb': '히스토그램 부스팅', 'catboost': 'CatBoost', 'tabpfn': '가격·달력 TabPFN',
          'ewma_tabpfn': '지수평활 로지스틱 + 가격·달력 TabPFN 로그 오즈 평균',
          'probability_mean': '지수평활 로지스틱 + 가격·달력 TabPFN 확률 평균'}


def build(crop, include_month_day=False, *, keep_unresolved=False):
    crop = crop.sort_values(DATE).copy()
    if crop[DATE].diff().dt.days.max() > 9:
        raise ValueError('Gap in daily public prices exceeds nine calendar days')
    p = crop[PRICE]
    crop['log_price'] = np.log(p)
    price = ['log_price']
    for lag in LAGS:
        lag_col = f'price_lag_{lag}'
        return_col = f'price_return_{lag}'
        crop[lag_col] = p.shift(lag)
        crop[return_col] = p.pct_change(lag, fill_method=None)
        price.extend((lag_col, return_col))
    for window in WINDOWS:
        avg, std = f'price_mean_{window}', f'price_std_{window}'
        crop[avg], crop[std] = p.rolling(window).mean(), p.rolling(window).std()
        price.extend((avg, std))
    crop['price_vs_mean_7'] = p / crop.price_mean_7 - 1.
    price.append('price_vs_mean_7')
    for name, angles in [('dow', crop[DATE].dt.dayofweek * (2 * np.pi / 7)),
                         ('year', crop[DATE].dt.dayofyear * (2 * np.pi / 365.25))]:
        crop[f'{name}_sin'], crop[f'{name}_cos'] = np.sin(angles), np.cos(angles)
        price.extend((f'{name}_sin', f'{name}_cos'))
    price.extend(c.m.calendar(crop))
    if include_month_day:
        month, day = MONTH_DAY
        crop[month] = crop[DATE].dt.month
        crop[day] = crop[DATE].dt.day
        price.extend(MONTH_DAY)
    crop = causal_inputs(crop)
    crop['future_date'] = crop[DATE].shift(-7)
    future = p.shift(-7)
    crop['spike_label'] = (future / p - 1.).ge(.2).astype(int)
    if not keep_unresolved:
        crop = crop[crop.future_date.notna()].copy()
    return crop, price


def run_models(train, valid, cols, checkpoint):
    from tabpfn import TabPFNClassifier
    import torch

    if train.future_date.max() >= valid[DATE].min() or set(train.item) != set(valid.item):
        raise ValueError('A fit crossed a target date or item boundary')
    rows = valid[KEY].copy()
    rows['logistic'] = c.predict(train, valid, cols, 'LogisticRegression')
    rows['ewma'] = c.predict(train, valid, cols + ['ewma7', 'ewma14', 'ewma28'], 'LogisticRegression')
    rows['spline'] = score(train, valid, cols, 'spline')
    rows['hgb'] = c.predict(train, valid, cols, 'HistGradientBoosting')
    rows['catboost'] = c.predict(train, valid, cols, 'CatBoost')
    y = train.spike_label.astype(int)
    torch.set_num_threads(2)
    clf = make_pipeline(SimpleImputer(strategy='median'), TabPFNClassifier(n_estimators=2, model_path=checkpoint,
                        device='cpu', random_state=c.SEED, n_jobs=2, fit_mode='fit_preprocessors'))
    rows['tabpfn'] = clf.fit(train[cols], y).predict_proba(valid[cols])[:, 1] if y.nunique() == 2 else float(y.mean())
    p = rows[['ewma', 'tabpfn']].to_numpy().clip(1e-6, 1 - 1e-6)
    rows['ewma_tabpfn'] = expit(logit(p).mean(axis=1))
    rows['probability_mean'] = rows[['ewma', 'tabpfn']].mean(axis=1)
    if not np.isfinite(rows[list(MODELS)]).all().all():
        raise ValueError('A model produced an invalid score')
    return rows.assign(train_n=len(train), train_target_max=train.future_date.max())


def review(out, rules, test, winner, include_month_day):
    rows = []
    for r in rules.itertuples(index=False):
        sample = test[test.item.eq(r.item)]
        result = c.metrics(sample.spike_label, sample[r.model], r.threshold)
        rows.append(dict(model=r.model, item=r.item, oof_ap=r.oof_ap, threshold=r.threshold,
                         tp=result['alerts'] - result['false_alerts'], **result))
    result = pd.DataFrame(rows)
    summary = result.groupby('model').agg(oof_ap=('oof_ap', 'mean'), ap=('average_precision', 'mean'),
        prevalence=('prevalence', 'mean'), tp=('tp', 'sum'), positives=('positives', 'sum'), fp=('false_alerts', 'sum'),
        n=('n', 'sum')).sort_values('oof_ap', ascending=False)
    result.to_csv(out / 'per_crop_metrics.csv', index=False)
    summary.to_csv(out / 'macro_metrics.csv')
    if test.groupby('item').spike_label.sum().gt(0).all():
        paired = test[[*KEY, *MODELS]].assign(fold='test').melt(id_vars=[*KEY, 'fold'], var_name='model', value_name='score')
        reference = {'logistic': BASE, 'tabpfn': TAB}
        original = {v: k for k, v in reference.items()}
        paired['model'] = paired.model.replace(reference)
        comparisons = paired_test_ap(paired, reference.get(winner, winner)).replace({'candidate': original, 'reference': original})
        comparisons.to_csv(out / 'paired_test_ap.csv', index=False)
    budget_rows = []
    for r in rules.itertuples(index=False):
        sample = test[test.item.eq(r.item)]
        values = c.metrics(sample.spike_label, sample[r.model], r.budget2_threshold)
        budget_rows.append(dict(model=r.model, item=r.item, threshold=r.budget2_threshold,
                                tp=values['alerts'] - values['false_alerts'], **values))
    budget = pd.DataFrame(budget_rows)
    budget.to_csv(out / 'budget_policy_per_crop.csv', index=False)
    lines = ['# aT 공개 통계로 별도 검증한 2026년 하반기 급등 예측', '',
             'aT 공개 통계의 일별 거래금액을 거래물량으로 나눴다. 학습·검증·시험 전부 같은 공개 출처를 사용했다. '
             '기존 32시장 거래 파일과는 수집 범위가 달라 두 시계열을 이어 붙이지 않았다. '
             '[aT 일자별 통계](https://at.agromarket.kr/domeinfo/statsDay.do)', '',
             '네 품목을 각각 학습했다. 정답은 정확히 7번째 거래 관측에서 20% 이상 오른 경우다. '
             '2025년 1분기부터 2026년 2분기까지 6개 분기의 시간순 검증으로 스코어와 경보 기준을 비교했다. '
             '시험은 2026년 7월부터 시작하고 정답은 11월 25일까지 관측된 자료만 사용했다.', '',
             f'과거 검증에서 지정된 모델은 **{LABELS[winner]}**이다.', '',
             '| 방법 | 과거 평균 AP | 하반기 평균 AP | 잡은 급등 | 오경보 |', '| --- | ---: | ---: | ---: | ---: |']
    if include_month_day:
        lines[6:6] = ['기존 월 구분·요일·계절 변수에 예측 기준일의 월(1~12)과 일(1~31)을 숫자 입력으로 추가했다. '
                      '이 시험 기간은 이미 평가한 결과가 있어 입력 추가에 관한 민감도 분석으로 해석한다.', '']
    for model, r in summary.iterrows():
        lines.append(f'| {LABELS[model]} | {r.oof_ap:.4f} | {r.ap:.4f} | {int(r.tp)}/{int(r.positives)} | {int(r.fp)} |')
    limited = budget[budget.model.eq(winner)]
    lines += ['', f'별도로 과거 경보율을 과거 급등률의 두 배 이하로 제한해 고른 기준도 적용했다. 선택 모델의 시험 탐지는 '
              f'{int(limited.tp.sum())}/{int(limited.positives.sum())}건, 오경보는 {int(limited.false_alerts.sum())}건이었다. '
              '이 조건은 과거 검증에서 기준을 고르는 규칙이다.', '',
              '여기서 AP는 네 품목 동일 비중이다. 하반기 결과는 동일한 공개 통계 안에서 모델끼리 비교했다. '
              '기존 상반기 연구 결과와는 자료 범위와 급등 발생률이 달라 AP를 같은 시험의 전후 수치로 해석할 수 없다. '
              'AP 차이의 불확실성은 `paired_test_ap.csv`에서 확인할 수 있다.']
    (out / 'RESULTS_KO.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print(summary.round(4).to_string(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--tabpfn', required=True, type=Path)
    parser.add_argument('--calendar-month-day', action='store_true',
                        help='Add forecast-origin calendar month (1–12) and day of the month (1–31) to all model inputs')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    file_sha = c.sha(args.data)
    c.writejson(args.out / 'protocol.json', dict(source_sha256=file_sha, script_sha256=c.sha(Path(__file__)),
        checkpoint_sha256=c.sha(args.tabpfn), validation=VALIDATION, test_start=TEST_START, models=MODELS,
        explicit_calendar_origin_columns=list(MONTH_DAY) if args.calendar_month_day else [],
        target='Price at the seventh actual trading observation >= 1.20 times current price',
        selection='Fix global macro-AP winner and thresholds from six historical forward folds before H2 scores.',
        alert_rules=['F1 maximum', 'F1 maximum subject to historical alert rate <= twice historical prevalence']))
    raw = pd.read_csv(args.data, parse_dates=[DATE])
    if set(raw.item) != set(c.ITEMS) or raw.duplicated(['item', DATE]).any() or raw[DATE].max() < pd.Timestamp('2026-11-24'):
        raise ValueError('Input is incomplete or not the declared four-crop public panel')
    crops = {item: build(raw[raw.item.eq(item)], include_month_day=args.calendar_month_day) for item in c.ITEMS}
    c.writejson(args.out / 'price_calendar_features.json', {item: columns for item, (_, columns) in crops.items()})
    validators, tests = [], []
    with threadpool_limits(limits=2):
        for start, end in VALIDATION:
            for item, (crop, columns) in crops.items():
                train = crop[crop.future_date.lt(start)]
                valid = crop[crop[DATE].ge(start) & crop.future_date.le(end)]
                validators.append(run_models(train, valid, columns, args.tabpfn).assign(fold=start))
            print(f'Finished historical fold {start}', flush=True)
        past = pd.concat(validators, ignore_index=True)
        policies = [dict(model=model, item=item, oof_ap=average_precision_score(data.spike_label, data[model]),
                         threshold=c.threshold(data.spike_label, data[model]),
                         budget2_threshold=alert_threshold(calibrate(data.assign(score=data[model]), 'budget_2')))
                    for item, data in past.groupby('item') for model in MODELS]
        rules = pd.DataFrame(policies)
        ranking = rules.groupby('model').oof_ap.mean().sort_values(ascending=False, kind='stable')
        winner = ranking.index[0]
        past.to_csv(args.out / 'oof_predictions.csv', index=False)
        rules.to_csv(args.out / 'frozen_rules.csv', index=False)
        c.writejson(args.out / 'frozen_selection.json', dict(winner=winner, ranking=ranking.to_dict(),
            oof_sha256=c.sha(args.out / 'oof_predictions.csv')))
        for item, (crop, columns) in crops.items():
            train = crop[crop.future_date.lt(TEST_START)]
            valid = crop[crop[DATE].ge(TEST_START)]
            tests.append(run_models(train, valid, columns, args.tabpfn))
    test = pd.concat(tests, ignore_index=True)
    if c.sha(args.data) != file_sha or not test.train_target_max.lt(pd.Timestamp(TEST_START)).all():
        raise ValueError('The raw data or the test training boundary changed')
    test.to_csv(args.out / 'test_predictions.csv', index=False)
    review(args.out, rules, test, winner, args.calendar_month_day)


if __name__ == '__main__':
    main()
