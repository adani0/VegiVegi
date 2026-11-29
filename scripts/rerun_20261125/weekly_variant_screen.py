"""Compare seasonal encodings, price references and near-week event definitions."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

import core as c
import weekly_seasonal_alerts as w
from alert_policy_audit_20261126 import calibrate, threshold as alert_threshold


ARCHIVE = c.ROOT / 'model_results/weekly_seasonal_alerts_v01'
DATE, PRICE, KEY = w.DATE, w.PRICE, w.KEY
BASE = ('original', 'logistic', 'F1')
HORIZONS = ('day5', 'day7', 'day9', 'window5_9')
BUNDLES = {'original': '기존 달력', 'none': '연중 계절성 제외', 'season4': '봄·여름·가을·겨울',
    'month1': '월 순환 2항', 'month2': '월 순환 4항', 'lag5': '월 순환 + 5일 전 가격',
    'lag7': '월 순환 + 7일 전 가격', 'lag9': '월 순환 + 9일 전 가격',
    'median7': '월 순환 + 직전 7일 가격 중앙값', 'week_existing': '월 순환 + 기존 전주 가격·거래량'}
TARGET_NAME = {'day5': '5달력일 뒤', 'day7': '7달력일 뒤', 'day9': '9달력일 뒤',
               'window5_9': '5~9달력일 사이 한 번이라도'}
REUSE = {'original': 'original', 'month2': 'season', 'week_existing': 'season_week'}


def past_price(dates, price, days):
    pos = np.searchsorted(dates, dates - np.timedelta64(days, 'D'), side='right') - 1
    return np.where(pos >= 0, price[np.maximum(pos, 0)], np.nan)


def prepare(raw):
    raw = raw.sort_values(DATE).reset_index(drop=True)
    frame, original = w.add_inputs(raw)
    dates = raw[DATE].to_numpy(dtype='datetime64[D]')
    prices = raw[PRICE].to_numpy(float)
    no_season = original['season'][:-len(w.SEASON)]
    names = dict(original=original['original'], none=no_season, month1=no_season + list(w.SEASON[:2]),
                 month2=original['season'], week_existing=original['season_week'])
    seasons = (frame[DATE].dt.month % 12) // 3
    season_flags = [f'season_{index}' for index in range(4)]
    for i, col in enumerate(season_flags):
        frame[col] = seasons.eq(i).astype(int)
    names['season4'] = no_season + season_flags
    for days in (5, 7, 9):
        first, second = past_price(dates, prices, days), past_price(dates, prices, 2 * days)
        recent, previous = f'calendar_return_{days}', f'calendar_previous_{days}'
        frame[recent] = pd.Series(prices / first - 1., index=raw.index)
        frame[previous] = pd.Series(first / second - 1., index=raw.index)
        names[f'lag{days}'] = names['month2'] + [recent, previous]
    series = raw.set_index(DATE)[PRICE]
    recent = series.rolling('7D', closed='left', min_periods=2).median().reindex(frame[DATE]).to_numpy()
    two_weeks = series.rolling('14D', closed='left', min_periods=4).median().reindex(frame[DATE]).to_numpy()
    frame['price_vs_prior_median7'] = frame[PRICE] / recent - 1.
    frame['prior_median7_vs_prior_median14'] = recent / two_weeks - 1.
    names['median7'] = names['month2'] + ['price_vs_prior_median7', 'prior_median7_vs_prior_median14']

    hits_at = {}
    for lead in (5, 7, 9):
        pos = np.searchsorted(dates, dates + np.timedelta64(lead, 'D'))
        has_date = pos < len(dates)
        valid = np.minimum(pos, len(dates) - 1)
        target = pd.DataFrame({DATE: raw[DATE], 'event_date': pd.to_datetime(dates[valid]).where(has_date),
                               'event_return': np.where(has_date, prices[valid] / prices - 1., np.nan)})
        hits_at[f'day{lead}'] = target
    start = np.searchsorted(dates, dates + np.timedelta64(5, 'D'))
    stop = np.searchsorted(dates, dates + np.timedelta64(9, 'D'), side='right')
    highs = np.array([prices[lo:hi].max() if lo < hi else np.nan for lo, hi in zip(start, stop, strict=True)])
    hits_at['window5_9'] = hits_at['day9'].assign(event_return=highs / prices - 1.)
    common = hits_at['day9'].loc[hits_at['day9'].event_date.notna() & hits_at['window5_9'].event_return.notna(),
                                 [DATE, 'event_date']].rename(columns={'event_date': 'all_resolved'})
    for target in HORIZONS:
        hits_at[target] = (frame.merge(hits_at[target], on=DATE, validate='one_to_one')
                           .merge(common, on=DATE, validate='one_to_one')
                           .assign(future_date=lambda a: a.event_date, future_return=lambda a: a.event_return,
                                   spike_label=lambda a: a.event_return.ge(.2).astype(int)))
    return w.target_panel(frame, 'calendar7'), names, hits_at


def inputs_run(panels, cache, test):
    records = []
    for start, end in ([(w.public.TEST_START, None)] if test else w.public.VALIDATION):
        fold = 'test' if test else start
        for item, (panel, bundles, _) in panels.items():
            train = panel[panel.future_date.lt(start)]
            valid = panel[panel[DATE].ge(start)]
            if end:
                valid = valid[valid.future_date.le(end)]
            for bundle, columns in bundles.items():
                if bundle in REUSE:
                    result = cache[cache.target.eq('calendar7') & cache.item.eq(item) & cache.fold.eq(fold)
                                   & cache.bundle.eq(REUSE[bundle])][KEY + ['model', 'score']]
                    before = result[KEY].drop_duplicates().sort_values(KEY).reset_index(drop=True)
                    after = valid[KEY].sort_values(KEY).reset_index(drop=True)
                    pd.testing.assert_frame_equal(before, after, check_dtype=False)
                else:
                    result = w.fit(train, valid, columns, False, None).melt(id_vars=KEY, var_name='model', value_name='score')
                records.append(result.assign(target='calendar7', bundle=bundle, fold=fold, train_target_max=train.future_date.max()))
        print(f'Inputs {fold} complete', flush=True)
    return pd.concat(records, ignore_index=True)


def periods_run(panels, bundle, test):
    values = []
    for start, end in ([(w.public.TEST_START, None)] if test else w.public.VALIDATION):
        for item, (_, definitions, labels) in panels.items():
            for target, source in labels.items():
                train = source[source.all_resolved.lt(start)]
                valid = source[source[DATE].ge(start)]
                if end:
                    valid = valid[valid.all_resolved.le(end)]
                if train.all_resolved.max() >= valid[DATE].min():
                    raise ValueError('Training calendar labels overlap with validation dates')
                p = c.predict(train, valid, definitions[bundle], 'HistGradientBoosting')
                values.append(valid[KEY].assign(target=target, bundle=bundle, model='hgb', score=p,
                              fold='test' if test else start, train_target_max=train.all_resolved.max()))
    return pd.concat(values, ignore_index=True)


def show_time(test, rules, out):
    details, summary = w.validate(test, rules)
    details.to_csv(out / 'horizon_per_crop.csv', index=False)
    summary['test_rate'] = summary.positives / summary.n
    lag = test.assign(days=(test.future_date - test[DATE]).dt.days).groupby('target').days.median()
    summary['calendar_days_median'] = summary.target.map(lag)
    summary.to_csv(out / 'horizon_summary.csv', index=False)
    return summary


def report(out, selection, bundle, inputs, horizon):
    score_table = inputs.set_index(['bundle', 'model', 'policy'])
    lines = ['# 월 계절성과 일주일 전 가격의 변형 비교', '',
             'aT 공개 통계에서 네 품목을 각각 학습했다. 월의 표현, 최근 가격의 비교 기준, 예측기간을 분리해 비교했다. '
             '가격 기준일의 시장이 쉬면 해당 날짜 이전의 마지막 가격을 사용했다. 같은 하반기 자료를 재사용한 비교다.', '',
             '## 같은 7달력일·20% 목표에서 입력 변형', '',
             '| 구분 | 입력 및 모델 | 과거 AP | 시험 AP | 잡은 급등 | 오경보 |', '| --- | --- | ---: | ---: | ---: | ---: |']
    for tag, key in [('기존 로지스틱', BASE), ('과거 경보 조건 선택', tuple(selection['alert'])),
                     ('과거 AP 최고', (*selection['rank_best'], 'F1'))]:
        category, model, policy = key
        row = score_table.loc[key]
        lines.append(f'| {tag} | {BUNDLES[category]} · {w.MODEL_NAME[model]} · {policy} | {row.oof_ap:.4f} | '
                     f'{row.test_ap:.4f} | {row.tp:g}/{row.positives:g} | {row.fp:g} |')
    lines += ['', f'과거 오경보 25% 감소·탐지 75% 유지 조건을 통과한 조합은 {selection["qualified"]}개다. '
              '추가한 모든 계절식과 5·7·9일 전 가격 및 직전 7일 중앙값의 성적은 `input_summary.csv`에 기록했다.', '',
              '## 약 일주일의 예측기간 변형', '',
              f'과거에 히스토그램 부스팅 AP가 가장 좋았던 **{BUNDLES[bundle]}**을 네 예측기간 모두에 적용했다. '
              '기준일은 동일하고 정답만 달라진다. 하루를 지정한 목표는 해당 날 이후 첫 거래가격을 사용했다. '
              '5~9일 구간은 5일째부터 9일째까지 실제 거래된 가격 중 20% 상승일이 있었는지를 평가했다.', '',
              '| 20% 상승 목표 | 표본 | 급등 | AP | 탐지 | 오경보 |', '| --- | ---: | ---: | ---: | ---: | ---: |']
    for goal in HORIZONS:
        row = horizon[horizon.target.eq(goal) & horizon.policy.eq('F1')].iloc[0]
        lines.append(f'| {TARGET_NAME[goal]} | {row.n} | {row.positives} | {row.test_ap:.4f} | {row.tp} | {row.fp} |')
    lines += ['', '예측기간에 따른 AP는 급등 발생률과 함께 해석한다. `input_by_test_period.csv`에서 하반기 구간을 둘로 나눈 경우도 확인할 수 있다.']
    (out / 'RESULTS_KO.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    files = [args.data, ARCHIVE / 'oof_predictions.csv', ARCHIVE / 'test_predictions.csv']
    checks = {str(p): c.sha(p) for p in files}
    c.writejson(out / 'protocol.json', dict(data_sha256=checks, script_sha256=c.sha(Path(__file__)),
        input_variants=BUNDLES, targets=HORIZONS, cutoff=.2,
        selection='Freeze input rank and alert with past folds; use the fixed HGB bundle with highest historical AP to compare the four horizons.'))
    raw = pd.read_csv(args.data, parse_dates=[DATE])
    panels = {item: prepare(part) for item, part in raw.groupby('item')}
    cache = pd.read_csv(files[1], parse_dates=[DATE, 'future_date'], float_precision='round_trip')
    with threadpool_limits(limits=2):
        past = inputs_run(panels, cache, False)
        rules, _, comparison, selected = w.frozen_rules(past)
        hgb = (rules[rules.model.eq('hgb') & rules.policy.eq('F1')].groupby('bundle').oof_ap.mean().sort_values(ascending=False))
        bundle = hgb.index[0]
        horizon_past = periods_run(panels, bundle, False)
        h_rules = pd.DataFrame([dict(target=target, bundle=bundle, model='hgb', item=item, policy=policy,
            threshold=alert_threshold(calibrate(part, policy)), oof_ap=average_precision_score(part.spike_label, part.score))
            for (target, item), part in horizon_past.groupby(['target', 'item']) for policy in w.POLICY])
        c.writejson(out / 'frozen_selection.json', dict(inputs=selected, horizons_fixed_hgb_bundle=bundle))
        rules.to_csv(out / 'input_frozen_thresholds.csv', index=False)
        h_rules.to_csv(out / 'horizon_frozen_thresholds.csv', index=False)
        comparison.to_csv(out / 'input_forward_alert_summary.csv', index=False)
        past.to_csv(out / 'input_oof_predictions.csv', index=False)
        horizon_past.to_csv(out / 'horizon_oof_predictions.csv', index=False)
        cache = pd.read_csv(files[2], parse_dates=[DATE, 'future_date'], float_precision='round_trip')
        test = inputs_run(panels, cache, True)
        periods = periods_run(panels, bundle, True)
    if not test.groupby(['bundle', 'model', 'item']).size().eq(120).all():
        raise ValueError('Input variants do not share the expected 480 labeled origins')
    cohorts = [set(zip(v.item, v[DATE])) for _, v in periods.groupby('target')]
    if not all(k == cohorts[0] for k in cohorts):
        raise ValueError('Horizon comparisons must share identical forecast origins')
    if checks != {str(p): c.sha(p) for p in files} or not periods.train_target_max.lt(periods[DATE]).all():
        raise ValueError('Data hash or training cutoff verification failed')
    d, summary = w.validate(test, rules)
    d.to_csv(out / 'input_per_crop.csv', index=False)
    summary.to_csv(out / 'input_summary.csv', index=False)
    test.to_csv(out / 'input_test_predictions.csv', index=False)
    periods.to_csv(out / 'horizon_test_predictions.csv', index=False)
    slices = []
    for name, keep in [('July-September', test[DATE].lt('2026-10-01')), ('October-November', test[DATE].ge('2026-10-01'))]:
        _, partial = w.validate(test[keep], rules)
        slices.append(partial.assign(period=name))
    pd.concat(slices).to_csv(out / 'input_by_test_period.csv', index=False)
    horizon = show_time(periods, h_rules, out)
    report(out, selected['calendar7'], bundle, summary, horizon)
    print(f'Completed {len(summary)} input/policy combinations and {len(horizon)} horizon/policy combinations.', flush=True)


if __name__ == '__main__':
    main()
