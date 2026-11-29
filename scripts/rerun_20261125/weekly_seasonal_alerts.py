"""Test calendar-week inputs and forecast targets using the public aT panel."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import at_public_future_validation as public
import core as c
from alert_policy_audit_20261126 import calibrate, threshold as alert_threshold
from post_qwen_model_screen import DATE, KEY, PRICE


ARCHIVE = c.ROOT / 'model_results/at_public_future_validation_v01'
TARGETS = ('trade7', 'calendar7')
SEASON = ('month_sin', 'month_cos', 'month_sin2', 'month_cos2')
WEEK = ('week_price_change', 'previous_week_price_change', 'week_price_vs_mean', 'week_price_volatility',
        'week_volume_change', 'week_volume_vs_mean')
MODEL = ('logistic', 'ewma', 'hgb', 'catboost', 'ridge', 'tabpfn', 'combined')
MODEL_NAME = {'logistic': '로지스틱', 'ewma': '지수평활 로지스틱', 'hgb': '히스토그램 부스팅', 'catboost': 'CatBoost',
              'ridge': '릿지 변화율 회귀', 'tabpfn': 'TabPFN', 'combined': '지수평활 + TabPFN'}
BUNDLE_NAME = {'original': '기존 달력', 'season': '월 계절성', 'season_week': '월 계절성 + 일주일 전'}
POLICY = ('F1', 'budget_2')
REFERENCE = {'trade7': ('original', 'tabpfn', 'F1'), 'calendar7': ('original', 'logistic', 'F1')}


def add_inputs(raw, *, keep_unresolved=False):
    raw = raw.sort_values(DATE).set_index(DATE, drop=False).copy()
    dates = raw[DATE].to_numpy(dtype='datetime64[D]')

    def lag_days(days):
        index = np.searchsorted(dates, dates - np.timedelta64(days, 'D'), side='right') - 1
        valid = index >= 0
        take = raw.iloc[np.maximum(index, 0)].set_index(raw.index)
        return take.where(np.repeat(valid[:, None], len(raw.columns), axis=1))

    wk, prev = lag_days(7), lag_days(14)
    if (wk[DATE].dropna() > raw.loc[wk[DATE].notna(), DATE] - pd.Timedelta(days=7)).any():
        raise ValueError('A weekly input uses an observation later than the reference date')
    p, v = raw[PRICE], raw['거래물량_kg']
    m = 2 * np.pi * (raw[DATE].dt.month - 1) / 12
    raw['month_sin'], raw['month_cos'] = np.sin(m), np.cos(m)
    raw['month_sin2'], raw['month_cos2'] = np.sin(2 * m), np.cos(2 * m)
    raw['week_price_change'] = p / wk[PRICE] - 1.
    raw['previous_week_price_change'] = wk[PRICE] / prev[PRICE] - 1.
    raw['week_price_vs_mean'] = p / p.rolling('7D', min_periods=2).mean() - 1.
    raw['week_price_volatility'] = np.log(p).diff().rolling('7D', min_periods=3).std()
    raw['week_volume_change'] = np.log1p(v) - np.log1p(wk[v.name])
    raw['week_volume_vs_mean'] = np.log1p(v) - np.log1p(v.rolling('7D', min_periods=2).mean())
    raw['week_reference_date'] = wk[DATE]
    after_index = np.searchsorted(dates, dates + np.timedelta64(7, 'D'), side='left')
    inside = after_index < len(raw)
    future = raw.iloc[np.minimum(after_index, len(raw) - 1)].set_index(raw.index)
    raw['calendar_target_date'] = future[DATE].where(inside)
    raw['calendar_target_price'] = future[PRICE].where(inside)
    origin = raw.reset_index(drop=True)
    result, cols = public.build(origin, keep_unresolved=keep_unresolved)
    result['future_return'] = origin[PRICE].shift(-7).loc[result.index] / result[PRICE] - 1.
    season_cols = [name for name in cols if not name.startswith(('year_', 'month_', 'quarter_'))] + list(SEASON)
    features = {'original': cols, 'season': season_cols, 'season_week': season_cols + list(WEEK)}
    return result, features


def target_panel(panel, target):
    if target == 'trade7':
        return panel
    if panel.calendar_target_date.isna().any():
        raise ValueError('The calendar target is unavailable in part of the common comparison sample')
    delay = (panel.calendar_target_date - panel[DATE]).dt.days
    if delay.lt(7).any():
        raise ValueError('The calendar target fell before the requested seven days')
    changes = panel.calendar_target_price / panel[PRICE] - 1.
    return panel.assign(future_date=panel.calendar_target_date, future_return=changes, spike_label=changes.ge(.2).astype(int))


def fit(train, valid, cols, include_tabpfn, checkpoint):
    if train.future_date.max() >= valid[DATE].min() or set(train.item) != set(valid.item):
        raise ValueError('A model crosses a crop or future label boundary')
    x, z = train[cols], valid[cols]
    y = train.spike_label.astype(int)
    result = valid[KEY].copy()
    result['logistic'] = c.predict(train, valid, cols, 'LogisticRegression')
    result['ewma'] = c.predict(train, valid, cols + ['ewma7', 'ewma14', 'ewma28'], 'LogisticRegression')
    result['hgb'] = c.predict(train, valid, cols, 'HistGradientBoosting')
    result['catboost'] = c.predict(train, valid, cols, 'CatBoost')
    ridge = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), Ridge(alpha=20.))
    result['ridge'] = ridge.fit(x, train.future_return).predict(z)
    if include_tabpfn:
        from tabpfn import TabPFNClassifier
        import torch

        torch.set_num_threads(2)
        classifier = make_pipeline(SimpleImputer(strategy='median'), TabPFNClassifier(n_estimators=2, model_path=checkpoint,
                                   device='cpu', n_jobs=2, random_state=c.SEED, fit_mode='fit_preprocessors'))
        result['tabpfn'] = classifier.fit(x, y).predict_proba(z)[:, 1] if y.nunique() == 2 else float(y.mean())
        result['combined'] = expit(logit(result[['ewma', 'tabpfn']].to_numpy().clip(1e-6, 1 - 1e-6)).mean(axis=1))
    return result


def run(crops, archive, target, phase, checkpoint):
    fits = []
    stages = public.VALIDATION if phase == 'oof' else [(public.TEST_START, None)]
    for start, end in stages:
        for item, (frame, features) in crops.items():
            panel = target_panel(frame, target)
            train = panel[panel.future_date.lt(start)]
            valid = panel[panel[DATE].ge(start)]
            if end:
                valid = valid[valid.future_date.le(end)]
            for bundle, cols in features.items():
                if bundle == 'original' and target == 'trade7':
                    cached = archive[archive.item.eq(item) & archive.fold.eq(start if end else 'test')]
                    fields = KEY + ['logistic', 'ewma', 'hgb', 'catboost', 'tabpfn', 'ewma_tabpfn']
                    result = cached[fields].rename(columns={'ewma_tabpfn': 'combined'})
                    pd.testing.assert_frame_equal(result[KEY].reset_index(drop=True), valid[KEY].reset_index(drop=True), check_dtype=False)
                else:
                    result = fit(train, valid, cols, target == 'trade7' or bundle == 'season_week', checkpoint)
                members = [name for name in MODEL if name in result]
                fits.append(result.melt(id_vars=KEY, value_vars=members, var_name='model', value_name='score')
                            .assign(target=target, bundle=bundle, fold=start if end else 'test',
                                    train_target_max=train.future_date.max()))
        print(f'{target} {phase} completed {start}', flush=True)
    return pd.concat(fits, ignore_index=True)


def frozen_rules(past):
    columns = ['target', 'bundle', 'model', 'item']
    rows, forward = [], []
    for key, part in past.groupby(columns):
        for policy in POLICY:
            cutoff = alert_threshold(calibrate(part, policy))
            rows.append(dict(zip(columns, key), policy=policy, threshold=cutoff,
                             oof_ap=average_precision_score(part.spike_label, part.score)))
            for fold in sorted(part.fold.unique())[1:]:
                prior = part[part.future_date.lt(fold)]
                valid = part[part.fold.eq(fold)]
                cutoff_at_fold = alert_threshold(calibrate(prior, policy))
                values = c.metrics(valid.spike_label, valid.score, cutoff_at_fold)
                forward.append(dict(zip(columns, key), policy=policy, fold=fold,
                    tp=values['alerts'] - values['false_alerts'], fp=values['false_alerts'], n=values['n']))
    rules = pd.DataFrame(rows)
    historic = pd.DataFrame(forward)
    summed = historic.groupby(['target', 'bundle', 'model', 'policy'], as_index=False)[['tp', 'fp', 'n']].sum()
    chosen = {}
    for target, table in summed.groupby('target'):
        baseline = table.set_index(['bundle', 'model', 'policy']).loc[REFERENCE[target]]
        eligible = table[(table.fp <= .75 * baseline.fp) & (table.tp >= .75 * baseline.tp)]
        winner = eligible.sort_values(['tp', 'fp', 'bundle', 'model', 'policy'], ascending=[False, True, True, True, True])
        selected = REFERENCE[target] if winner.empty else tuple(winner.iloc[0][['bundle', 'model', 'policy']])
        ap = rules[rules.target.eq(target)].groupby(['bundle', 'model']).oof_ap.mean().sort_values(ascending=False, kind='stable')
        new = ap[ap.index.get_level_values('bundle') != 'original'].index[0]
        chosen[target] = dict(reference=REFERENCE[target], alert=selected, qualified=len(eligible),
                              rank_best=ap.index[0], rank_best_new=new)
    return rules, historic, summed, chosen


def validate(test, rules):
    keys = ['target', 'bundle', 'model', 'item']
    subsets = {tuple(key): part for key, part in test.groupby(keys)}
    result = []
    for row in rules.to_dict('records'):
        part = subsets[tuple(row[k] for k in keys)]
        values = c.metrics(part.spike_label, part.score, row['threshold'])
        result.append(dict(row, tp=values['alerts'] - values['false_alerts'], **values))
    details = pd.DataFrame(result)
    summary = details.groupby(['target', 'bundle', 'model', 'policy'], as_index=False).agg(
        oof_ap=('oof_ap', 'mean'), test_ap=('average_precision', 'mean'), tp=('tp', 'sum'),
        fp=('false_alerts', 'sum'), n=('n', 'sum'), positives=('positives', 'sum'))
    return details, summary


def report(folder, test, summary, historic, chosen):
    lines = ['# 월의 계절성 및 일주일 전 가격을 사용한 급등 경보', '',
             '월은 12월과 1월도 이어지는 순환형 계절 변수로 사용했다. 일주일 전 가격은 기준일에서 7달력일 전 또는 그 이전의 가장 가까운 거래가다. '
             '현재와 전주 가격 차이, 전주 변화, 최근 7일 평균 가격 대비 편차와 거래량 변화를 입력으로 비교했다. '
             '[계절성을 순환 항으로 나타내는 방법](https://otexts.com/fpp3/dhr.html)', '',
             '네 품목을 각각 학습했다. 과거 여섯 분기에서 AP로 순위를 정했다. 경보 선택은 첫 분기를 준비 기간으로 두고 다음 다섯 분기를 차례로 검증했다. '
             '기존 경보 대비 과거 오경보 25% 감소와 탐지 75% 유지 조건을 통과한 후보 중 탐지가 가장 많은 방식을 잠갔다. '
             '과거에 조건을 만족한 후보가 없으면 기존 방식을 유지했다. 같은 aT 하반기 자료를 다시 사용한 민감도 분석이다.', '']
    for target, title in [('trade7', '정확히 7번째 거래 관측일'), ('calendar7', '7달력일 뒤 또는 그 이후 첫 거래일')]:
        selection = chosen[target]
        view = summary[summary.target.eq(target)].set_index(['bundle', 'model', 'policy'])
        history = historic[historic.target.eq(target)].set_index(['bundle', 'model', 'policy'])
        targets = test[test.target.eq(target)].drop_duplicates(['item', DATE])
        span = (targets.future_date - targets[DATE]).dt.days
        lines += [f'## {title}에 20% 상승', '', f'예측일부터 정답일까지 중앙값은 {span.median():g}달력일이다. '
                  f'시험은 {len(targets)}개이며 양성은 {int(targets.spike_label.sum())}개다. 과거 경보 조건을 통과한 구성은 {selection["qualified"]}개였다.', '',
                  '| 비교 | 방법 | 과거 AP | 시험 AP | 과거 탐지 / 오경보 | 시험 탐지 / 오경보 |', '| --- | --- | ---: | ---: | ---: | ---: |']
        comparisons = [('기존 기준', selection['reference']), ('과거 선택 경보', selection['alert']),
                       ('추가 후보 중 과거 AP 최고', (*selection['rank_best_new'], 'F1'))]
        for label, key in comparisons:
            bundle, model, policy = key
            a, b = view.loc[key], history.loc[key]
            lines.append(f'| {label} | {BUNDLE_NAME[bundle]} · {MODEL_NAME[model]} · {policy} | {a.oof_ap:.4f} | {a.test_ap:.4f} | '
                         f'{b.tp:g} / {b.fp:g} | {a.tp:g} / {a.fp:g} |')
        lines.append('')
    lines.append('각 기간 정의 안에서 같은 표본으로 비교했다. 두 정의에서 양성 날짜와 양성률이 달라 AP는 한 모델의 전후 점수로 해석할 수 없다. 전체 모델과 입력 조합은 `test_summary.csv`에 저장했다.')
    (folder / 'RESULTS_KO.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--tabpfn', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    inputs = [args.data, args.tabpfn, ARCHIVE / 'oof_predictions.csv', ARCHIVE / 'test_predictions.csv']
    hashes = {str(p): c.sha(p) for p in inputs}
    c.writejson(args.out / 'protocol.json', dict(inputs_sha256=hashes, script_sha256=c.sha(Path(__file__)),
        targets=TARGETS, model_names=MODEL, policies=POLICY, reference=REFERENCE, level=.2,
        selection='Historical macro AP for ranking. Alert policy: <=75% historical false alerts and >=75% true alerts vs frozen target-specific baseline.'))
    data = pd.read_csv(args.data, parse_dates=[DATE])
    crops = {item: add_inputs(frame) for item, frame in data.groupby('item')}
    c.writejson(args.out / 'feature_columns.json', {item: cols for item, (_, cols) in crops.items()})
    old_past = pd.read_csv(inputs[2], parse_dates=[DATE, 'future_date'], float_precision='round_trip')
    with threadpool_limits(limits=2):
        past = pd.concat([run(crops, old_past, name, 'oof', args.tabpfn) for name in TARGETS], ignore_index=True)
        rules, historic, historic_total, chosen = frozen_rules(past)
        rules.to_csv(args.out / 'frozen_thresholds.csv', index=False)
        historic.to_csv(args.out / 'historical_forward.csv', index=False)
        historic_total.to_csv(args.out / 'historical_alerts_summary.csv', index=False)
        past.to_csv(args.out / 'oof_predictions.csv', index=False)
        c.writejson(args.out / 'frozen_selection.json', chosen)
        old_test = pd.read_csv(inputs[3], parse_dates=[DATE, 'future_date'], float_precision='round_trip').assign(fold='test')
        final = pd.concat([run(crops, old_test, name, 'test', args.tabpfn) for name in TARGETS], ignore_index=True)
    if not final.groupby(['target', 'bundle', 'model', 'item']).size().eq(120).all():
        raise ValueError('A model was evaluated on different test origins')
    if hashes != {str(p): c.sha(p) for p in inputs} or not final.train_target_max.lt(final[DATE]).all():
        raise ValueError('Input hash or time separation verification failed')
    details, summary = validate(final, rules)
    final.to_csv(args.out / 'test_predictions.csv', index=False)
    details.to_csv(args.out / 'per_crop_metrics.csv', index=False)
    summary.to_csv(args.out / 'test_summary.csv', index=False)
    report(args.out, final, summary, historic_total, chosen)
    print(f'Completed {len(summary)} model/input/policy comparisons.', flush=True)


if __name__ == '__main__':
    main()
