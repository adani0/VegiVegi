"""Train only on green onion and evaluate transfer to three other crops."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

import core as c
from post_qwen_model_screen import DATE, PRICE, SOURCE, evaluation_splits


TRAIN_ITEM = '대파'
TEST_ITEMS = ('배추', '무', '양파')
LEVELS = (10, 15, 20, 25, 30)
PRIMARY = 20
FEATURES = {
    'relative_price_calendar': [*[f'log_return_{k}' for k in (1, 3, 7, 14, 28)],
                                *[f'price_ema_deviation_{k}' for k in (7, 14, 28)],
                                'volatility_7', 'volatility_28', 'dow_sin', 'dow_cos', 'year_sin', 'year_cos',
                                'holiday', 'day_before_holiday', 'day_after_holiday'],
    'supply_extra': ['volume_change_7', 'volume_ema_deviation_7', 'volume_ema_deviation_28',
                     'participation_ema_deviation', 'price_dispersion', 'max_market_share', 'volume_hhi'],
}
LABELS = {'LogisticRegression': '로지스틱', 'RidgeReturn': '릿지 변화율 회귀', 'SVM_RBF': 'RBF-SVM',
          'ExtraTrees': 'ExtraTrees', 'HistGradientBoosting': '히스토그램 부스팅', 'CatBoost': 'CatBoost',
          'LightGBM': 'LightGBM', 'TabPFN': 'TabPFN'}
IDENTITY = ['item', DATE, 'future_date', 'realized_return']


def add_features(crop):
    logprice = np.log(crop[PRICE])
    logvolume = np.log1p(crop['거래물량_kg'])
    for days in (1, 3, 7, 14, 28):
        crop[f'log_return_{days}'] = logprice.diff(days)
    for span in (7, 14, 28):
        crop[f'price_ema_deviation_{span}'] = logprice - logprice.ewm(span=span, adjust=False).mean()
    for length in (7, 28):
        crop[f'volatility_{length}'] = crop.log_return_1.rolling(length, min_periods=3).std()
        crop[f'volume_ema_deviation_{length}'] = logvolume - logvolume.ewm(span=length, adjust=False).mean()
    crop['volume_change_7'] = logvolume.diff(7)
    nmarkets = crop['참여시장수']
    crop['participation_ema_deviation'] = nmarkets / nmarkets.ewm(span=28, adjust=False).mean() - 1.
    p7 = crop[PRICE].shift(-7)
    date7 = crop[DATE].shift(-7)
    if not date7.equals(crop.future_date):
        raise ValueError('Stored target dates do not match seventh subsequent price observations')
    crop['realized_return'] = p7 / crop[PRICE] - 1.
    known = crop[crop.future_date.notna()]
    if not np.array_equal(known.realized_return.ge(.2), known.spike_label.astype(bool)):
        raise ValueError('Original +20% labels did not reproduce')
    return known


def read_panel():
    data = pd.read_csv(SOURCE / 'national_ifs.csv', parse_dates=[DATE, 'future_date']).sort_values(['item', DATE])
    return pd.concat([add_features(group.copy()) for _, group in data.groupby('item')], ignore_index=True)


def features(bundle):
    price = FEATURES['relative_price_calendar']
    return price if bundle == 'price_calendar' else price + FEATURES['supply_extra']


def match_score(model, train, valid, cols, level, checkpoint):
    if set(train.item) != {TRAIN_ITEM} or train.future_date.max() >= valid[DATE].min():
        raise ValueError('Model training crossed the crop or time boundary')
    y = train.realized_return.ge(level / 100.).astype(int)
    if model != 'RidgeReturn' and y.nunique() < 2:
        return np.full(len(valid), float(y.mean())), False
    x, z = train[cols], valid[cols]
    scaler = make_pipeline(SimpleImputer(strategy='median'), StandardScaler())
    if model == 'RidgeReturn':
        est = make_pipeline(scaler, Ridge(alpha=20.))
        return est.fit(x, train.realized_return).predict(z), True
    if model == 'SVM_RBF':
        est = make_pipeline(scaler, SVC(C=1., gamma='scale', class_weight='balanced', random_state=c.SEED))
        return est.fit(x, y).decision_function(z), True
    if model == 'ExtraTrees':
        est = make_pipeline(SimpleImputer(strategy='median'), ExtraTreesClassifier(n_estimators=200, min_samples_leaf=7,
                            class_weight='balanced', n_jobs=2, random_state=c.SEED))
    elif model == 'TabPFN':
        from tabpfn import TabPFNClassifier
        import torch

        torch.set_num_threads(2)
        est = make_pipeline(SimpleImputer(strategy='median'), TabPFNClassifier(n_estimators=2, model_path=checkpoint,
                            device='cpu', random_state=c.SEED, n_jobs=2, fit_mode='fit_preprocessors'))
    else:
        est = c.model(model)
    return est.fit(x, y).predict_proba(z)[:, 1], True


def phase(panel, combos, checkpoint, test):
    rows = []
    source = panel[panel.item.eq(TRAIN_ITEM)]
    testing = panel[panel[DATE].ge('2026-01-01')]
    for fold, train, source_valid in evaluation_splits(source):
        if (fold == 'test') != test:
            continue
        valid = testing if test else source_valid
        for model, bundle in combos:
            cols = features(bundle)
            for level in LEVELS:
                score, fitted = match_score(model, train, valid, cols, level, checkpoint)
                if not np.isfinite(score).all():
                    raise ValueError(f'{model} produced an invalid score')
                rows.append(valid[IDENTITY].assign(model=model, bundle=bundle, level=level, fold=fold,
                    actual=valid.realized_return.ge(level / 100.).astype(int), score=score, fitted=fitted,
                    training_n=len(train), training_positives=int(train.realized_return.ge(level / 100.).sum()),
                    training_max_target=train.future_date.max(), training_crop=TRAIN_ITEM))
        print(f'Finished {fold} with {len(train)} source rows and {len(valid)} evaluation rows', flush=True)
    return pd.concat(rows, ignore_index=True)


def compute_metrics(test, rules):
    rows = []
    for (item, level, model, bundle), part in test.groupby(['item', 'level', 'model', 'bundle']):
        threshold = rules[level, model, bundle]
        stats = c.metrics(part.actual, part.score, threshold)
        rows.append(dict(item=item, level=level, model=model, bundle=bundle, threshold=threshold,
                         tp=stats['alerts'] - stats['false_alerts'], ap_above_base=(stats['average_precision'] - stats['prevalence'])
                         if stats['positives'] else np.nan, **stats))
    return pd.DataFrame(rows)


def report(path, metric, transfers, ranking, selected):
    main = metric[metric.model.eq(selected[0]) & metric.bundle.eq(selected[1])]
    display = f'{LABELS[selected[0]]} · {"가격·달력" if selected[1] == "price_calendar" else "가격·달력·거래량·시장 구성"}'
    lines = ['# 대파에서 학습한 급등 예측의 품목 간 일반화', '',
             f'대파에서만 학습했다. 기존 과거 5분기에서 20% 목표의 AP로 **{display}**를 정해 10·15·20·25·30% 전부에 고정했다. '
             '상승 기준별 모델 적합과 F1 경보 기준 모두 대파 자료로만 수행했다. 배추·무·양파에서 그날까지 관측한 '
             '상대 가격·거래 지표를 입력했다. 네 품목은 2026년 상반기 각각 148개 기준일이며, 다른 세 품목의 평가 표본은 총 444개다.', '',
             '같은 예측 기간을 유지해 정확히 7번째 거래 관측에서 기준 이상 상승했는지를 비교했다. '
             '20%를 주 분석으로 두고 나머지를 민감도 분석으로 보고한다. '
             '[검증 대상과 모델 선택을 분리하는 접근](https://openreview.net/forum?id=lQdXeXDoWtI)', '',
             '## 대파에서 고른 구성의 시험 결과', '',
             '| 상승 기준 | 대파 AP | 다른 세 품목 평균 AP | 다른 세 품목 평균 급등률 | 전이 품목 탐지 | 전이 품목 오경보 |',
             '| ---: | ---: | ---: | ---: | ---: | ---: |']
    for level in LEVELS:
        per_level = main[main.level.eq(level)]
        source = per_level[per_level.item.eq(TRAIN_ITEM)].iloc[0]
        other = per_level[per_level.item.ne(TRAIN_ITEM)]
        lines.append(f'| {level}% | {source.average_precision:.4f} | {other.average_precision.mean():.4f} | '
                     f'{other.prevalence.mean():.1%} | {other.tp.sum()}/{other.positives.sum()} | {other.false_alerts.sum()} |')
    lines += ['', '## 20% 기준의 품목별 결과', '',
              '| 품목 | 급등 기준일 | AP | 탐지 | 오경보 |', '| --- | ---: | ---: | ---: | ---: |']
    for item in (TRAIN_ITEM, *TEST_ITEMS):
        r = main[main.level.eq(PRIMARY) & main.item.eq(item)].iloc[0]
        lines.append(f'| {item} | {r.positives}/{r.n} | {r.average_precision:.4f} | {r.tp}/{r.positives} | {r.false_alerts} |')
    lines += ['', '## 20% 기준의 전체 모델 비교', '',
              '| 모델 | 입력 | 대파 과거 AP | 대파 시험 AP | 전이 시험 평균 AP | 전이 탐지 | 전이 오경보 |',
              '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for r in ranking[ranking.level.eq(PRIMARY)].itertuples():
        result = transfers[transfers.level.eq(PRIMARY) & transfers.model.eq(r.model) & transfers.bundle.eq(r.bundle)].iloc[0]
        source = metric[metric.level.eq(PRIMARY) & metric.model.eq(r.model) & metric.bundle.eq(r.bundle)
                        & metric.item.eq(TRAIN_ITEM)].iloc[0]
        bundle_name = '가격·달력' if r.bundle == 'price_calendar' else '가격·달력·거래량·시장'
        lines.append(f'| {LABELS[r.model]} | {bundle_name} | {r.oof_ap:.4f} | {source.average_precision:.4f} | '
                     f'{result.macro_ap:.4f} | {result.tp}/{result.positives} | {result.false_alerts} |')
    lines += ['', '전이 AP는 배추·무·양파에 동일 비중을 주어 계산했다. 양성이 없는 품목의 AP는 빈 값으로 두고 '
              '계산 가능한 품목 수를 표에 함께 저장했다. 2026년 상반기는 이전 연구에 사용한 기간이므로 새 기간의 독립 검증으로 해석하지 않는다.', '',
              '상승 기준별 전체 모델 표는 `transfer_macro.csv`, 품목별 결과는 `per_crop_metrics.csv`, 예측값은 `test_predictions.csv`에 있다.']
    (path / 'RESULTS_KO.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--tabpfn-checkpoint', type=Path)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    checkpoint = args.tabpfn_checkpoint
    combos = [(model, bundle) for model in LABELS if model != 'TabPFN' for bundle in ('price_calendar', 'price_supply')]
    if checkpoint:
        combos.append(('TabPFN', 'price_calendar'))
    panel_file = SOURCE / 'national_ifs.csv'
    source_hash = c.sha(panel_file)
    c.writejson(out / 'protocol.json', dict(source=TRAIN_ITEM, transfers=TEST_ITEMS, levels=LEVELS, primary=PRIMARY,
        configuration=combos, features=FEATURES, inputs_sha256=source_hash, runner_sha256=c.sha(Path(__file__)),
        tabpfn_sha256=c.sha(checkpoint) if checkpoint else None, folds=c.FOLDS,
        selection='Choose one configuration by 20% OOF AP for green onion; reuse across levels; F1 cutoffs are fitted on green onion OOF per level/configuration. No target samples used in training, calibration or selection.'))
    panel = read_panel()
    before = panel[panel[DATE].ge('2026-01-01')].groupby('item').size()
    if before.to_dict() != dict.fromkeys((TRAIN_ITEM, *TEST_ITEMS), 148):
        raise ValueError('The four test cohorts do not have the expected 148 origins each')
    keys = ['level', 'model', 'bundle']
    with threadpool_limits(limits=2):
        past = phase(panel, combos, checkpoint, False)
        rows = []
        for (level, model, bundle), part in past.groupby(keys):
            rows.append(dict(level=level, model=model, bundle=bundle, n=len(part), positives=int(part.actual.sum()),
                oof_ap=average_precision_score(part.actual, part.score), threshold=c.threshold(part.actual, part.score)))
        ranking = pd.DataFrame(rows).sort_values(['level', 'oof_ap', 'model', 'bundle'], ascending=[True, False, True, True])
        top = ranking[ranking.level.eq(PRIMARY)].iloc[0]
        selected = (top.model, top.bundle)
        rules = {(r.level, r.model, r.bundle): r.threshold for r in ranking.itertuples()}
        ranking.to_csv(out / 'frozen_source_oof_ranking.csv', index=False)
        past.to_csv(out / 'source_oof_predictions.csv', index=False)
        c.writejson(out / 'frozen_selection.json', dict(level=PRIMARY, model=selected[0], bundle=selected[1],
            oof_sha256=c.sha(out / 'source_oof_predictions.csv')))
        test = phase(panel, combos, checkpoint, True)
    test['alert'] = test.score.ge(test.set_index(keys).index.map(rules))
    metric = compute_metrics(test, rules)
    transfers = (metric[metric.item.ne(TRAIN_ITEM)].groupby(keys, as_index=False).agg(macro_ap=('average_precision', 'mean'),
        eligible_crops=('average_precision', 'count'), prevalence=('prevalence', 'mean'), tp=('tp', 'sum'),
        positives=('positives', 'sum'), false_alerts=('false_alerts', 'sum'), alerts=('alerts', 'sum')))
    if len(test) != 592 * len(combos) * len(LEVELS) or set(test.training_crop) != {TRAIN_ITEM} or c.sha(panel_file) != source_hash:
        raise ValueError('Incomplete coverage, source-only training failure or input artifact changed')
    test.to_csv(out / 'test_predictions.csv', index=False)
    metric.to_csv(out / 'per_crop_metrics.csv', index=False)
    transfers.to_csv(out / 'transfer_macro.csv', index=False)
    report(out, metric, transfers, ranking, selected)
    print(f'Completed {len(combos)} model/feature combinations and {len(LEVELS)} levels. Selected {selected}.', flush=True)


if __name__ == '__main__':
    main()
