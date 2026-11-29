"""Compare fixed and periodically updated per-crop models on identical +20% labels."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer, StandardScaler
from threadpoolctl import threadpool_limits

import core as c
from ewma_alert_followup import BASE, BLEND, EWMA, TAB
from post_qwen_model_screen import DATE, KEY, PRICE, SOURCE, evaluation_splits, match, paired_test_ap


ARCHIVE = c.ROOT / 'model_results/ewma_alert_followup_v03'
ROLLING = 14
REFERENCE_NAMES = (BASE, EWMA, TAB, BLEND)
NEW = ('ewma_rolling', 'ewma_rolling_decay', 'spline_fixed', 'spline_rolling', 'blend_rolling')
LABELS = {BASE: '가격·달력 로지스틱', EWMA: '지수평활 로지스틱', TAB: 'TabPFN', BLEND: '고정 지수평활 + TabPFN',
          'ewma_rolling': '지수평활 로지스틱 · 순차 갱신', 'ewma_rolling_decay': '최근 정답에 가중 · 순차 갱신',
          'spline_fixed': '가격·계절 스플라인 · 고정', 'spline_rolling': '가격·계절 스플라인 · 순차 갱신',
          'blend_rolling': '순차 갱신 지수평활 + 고정 TabPFN'}
AP_KEY = ['model', 'item']
SMOOTH = ['price_return_3', 'price_return_7', 'price_return_14', 'ewma7', 'ewma28', 'volatility28']
SEASON = ['year_sin', 'year_cos', 'year_sin2', 'year_cos2', 'dow_sin', 'dow_cos', 'holiday',
          'day_after_holiday', 'day_before_holiday']
MONTH_DAY = ('calendar_month', 'calendar_day')


def causal_inputs(frame):
    for span in (7, 14, 28):
        frame[f'ewma{span}'] = frame[PRICE] / frame[PRICE].ewm(span=span, adjust=False).mean() - 1.
    frame['volatility28'] = np.log(frame[PRICE]).diff().rolling(28, min_periods=5).std()
    frame['year_sin2'] = 2 * frame.year_sin * frame.year_cos
    frame['year_cos2'] = frame.year_cos ** 2 - frame.year_sin ** 2
    return frame


def score(train, valid, columns, style):
    y = train.spike_label.astype(int)
    if y.nunique() < 2:
        return np.full(len(valid), y.mean())
    if style == 'spline':
        curved = make_pipeline(SimpleImputer(strategy='median'), SplineTransformer(n_knots=4, degree=2,
                               knots='quantile', include_bias=False, extrapolation='constant'))
        linear = SimpleImputer(strategy='median')
        calendar = SEASON + [column for column in MONTH_DAY if column in columns]
        transform = ColumnTransformer([('price_curves', curved, SMOOTH), ('calendar', linear, calendar)])
        model = make_pipeline(transform, StandardScaler(), LogisticRegression(C=.15, max_iter=2000,
                              class_weight='balanced', random_state=c.SEED))
        return model.fit(train, y).predict_proba(valid)[:, 1]
    if style == 'decay':
        years = (train.future_date.max() - train.future_date).dt.days.to_numpy()
        weights = np.exp2(-years / 180)
        for label in (0, 1):
            mask = y.to_numpy() == label
            weights[mask] *= len(y) / (2 * weights[mask].sum())
        model = make_pipeline(SimpleImputer(strategy='median', add_indicator=True), StandardScaler(),
                              LogisticRegression(C=1., max_iter=2000, random_state=c.SEED))
        return model.fit(train[columns], y, logisticregression__sample_weight=weights).predict_proba(valid[columns])[:, 1]
    return c.predict(train, valid, columns, 'LogisticRegression')


def predictions(panel, groups, archived, is_test):
    predictions, audit = [], []
    for item in c.ITEMS:
        crop = causal_inputs(panel[panel.item.eq(item)].copy())
        known = crop[crop.spike_label.notna()]
        columns = groups[item]['price_only'] + ['ewma7', 'ewma14', 'ewma28']
        for fold, static_train, valid in evaluation_splits(known):
            if (fold == 'test') != is_test:
                continue
            previous = archived[(archived.item == item) & (archived.fold == fold)]
            match(valid, previous)
            rows = valid[KEY].merge(previous[KEY + list(REFERENCE_NAMES)], on=KEY, validate='one_to_one')
            rows['spline_fixed'] = score(static_train, valid, columns, 'spline')
            parts = []
            for start_index in range(0, len(valid), ROLLING):
                block = valid.iloc[start_index:start_index + ROLLING]
                start = block[DATE].iloc[0]
                train = known[known.future_date.lt(start)]
                if train.future_date.max() >= start or set(train.item) != {item}:
                    raise ValueError('The update crossed a label-availability or item boundary')
                next_rows = block[KEY].copy()
                next_rows['ewma_rolling'] = score(train, block, columns, 'plain')
                next_rows['ewma_rolling_decay'] = score(train, block, columns, 'decay')
                next_rows['spline_rolling'] = score(train, block, columns, 'spline')
                parts.append(next_rows)
                audit.append(dict(item=item, fold=fold, update_start=start, last_predicted=block[DATE].iloc[-1],
                                  train_n=len(train), max_resolved_target=train.future_date.max()))
            rows = rows.merge(pd.concat(parts), on=KEY, validate='one_to_one')
            rows['blend_rolling'] = expit((logit(rows[TAB].clip(1e-6, 1 - 1e-6)) +
                                         logit(rows.ewma_rolling.clip(1e-6, 1 - 1e-6))) / 2.)
            predictions.append(rows.assign(fold=fold).melt(id_vars=[*KEY, 'fold'], var_name='model', value_name='score'))
    return pd.concat(predictions, ignore_index=True), pd.DataFrame(audit)


def ranking_and_thresholds(past):
    by_crop = []
    for (model, item), part in past.groupby(AP_KEY):
        by_crop.append(dict(model=model, item=item, oof_ap=average_precision_score(part.spike_label, part.score),
                            threshold=c.threshold(part.spike_label, part.score)))
    result = pd.DataFrame(by_crop)
    return result, result.groupby('model').oof_ap.mean().sort_values(ascending=False, kind='stable')


def metrics(test, decisions):
    rows = []
    for r in decisions.itertuples(index=False):
        part = test[test.model.eq(r.model) & test.item.eq(r.item)]
        result = c.metrics(part.spike_label, part.score, r.threshold)
        rows.append(dict(model=r.model, item=r.item, oof_ap=r.oof_ap, threshold=r.threshold,
                         tp=result['alerts'] - result['false_alerts'], **result))
    details = pd.DataFrame(rows)
    return details, (details.groupby('model').agg(oof_ap=('oof_ap', 'mean'), test_ap=('average_precision', 'mean'),
        tp=('tp', 'sum'), fp=('false_alerts', 'sum'), f1=('f1', 'mean')).sort_values('oof_ap', ascending=False))


def report(out, macro, winner):
    lines = ['# 품목별 급등 예측의 순차 갱신과 비선형 가격 효과', '',
             '네 품목의 가격이 정확히 7번째 거래 관측에서 20% 이상 상승하는지를 예측했다. 기존 2026년 상반기 592개 표본을 사용했다. '
             '고정 모델은 2025년 말까지 확인된 정답을 사용했다. 순차 모델은 14거래 관측마다 그날보다 이른 시점에 이미 확인된 정답을 추가해 다시 학습했다. '
             '[순차 예측 평가 연구](https://doi.org/10.1016/S0169-2070(00)00065-0)', '',
             '스플라인 모형은 최근 가격변화·지수평활 편차·변동성과 급등 사이의 굽은 관계를 학습하고 계절 항을 함께 사용한다. '
             '최근 정답 가중 후보의 가중치는 180달력일마다 절반이 된다. [일반화 가법모형 연구](https://doi.org/10.1214/ss/1177013604)', '',
             f'새 후보 중 과거 5분기 AP가 가장 높은 **{LABELS[winner]}**를 시험 전에 지정했다. 각 모델의 경보 기준은 과거 OOF의 F1을 최대화하도록 정했다.', '',
             '| 방식 | 과거 AP | 시험 AP | 급등 탐지 | 오경보 |', '| --- | ---: | ---: | ---: | ---: |']
    for model, row in macro.iterrows():
        lines.append(f'| {LABELS[model]} | {row.oof_ap:.4f} | {row.test_ap:.4f} | {int(row.tp)}/56 | {int(row.fp)} |')
    lines += ['', '새 후보와 기존 모델의 시험 AP 차이는 `paired_test_ap.csv`에 기록했다. 시험 기간은 기존부터 사용해 온 후향적 비교 구간이다. '
              '`update_audit.csv`에는 각 갱신 시점에 이용 가능한 마지막 정답일이 남아 있다.']
    (out / 'RESULTS_KO.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=False)
    input_files = [SOURCE / 'national_ifs.csv', SOURCE / 'groups.json', ARCHIVE / 'oof_scores.csv', ARCHIVE / 'test_scores.csv']
    hashes = {str(path): c.sha(path) for path in input_files}
    c.writejson(out / 'protocol.json', dict(horizon=7, level=.2, cadence=ROLLING, recent_half_life_days=180,
        candidate_names=NEW, references=REFERENCE_NAMES, data_sha256=hashes, script_sha256=c.sha(Path(__file__)),
        training_boundary='Only target dates strictly before first origin in the block; no cross-crop pooling.',
        freeze='Select best new candidate by macro AP across prior OOF predictions; then evaluate all on the same 592 origins.'))
    panel, groups = c.data()
    panel = panel.sort_values(['item', DATE])
    with threadpool_limits(limits=2):
        past, past_audit = predictions(panel, groups, pd.read_csv(input_files[2], parse_dates=[DATE, 'future_date'],
                                                                   float_precision='round_trip'), False)
        decisions, order = ranking_and_thresholds(past)
        winner = order[order.index.isin(NEW)].index[0]
        past.to_csv(out / 'oof_scores.csv', index=False)
        decisions.to_csv(out / 'frozen_thresholds.csv', index=False)
        c.writejson(out / 'frozen_selection.json', dict(model=winner, oof_ap=order.to_dict()))
        test, test_audit = predictions(panel, groups, pd.read_csv(input_files[3], parse_dates=[DATE, 'future_date'],
                                                                   float_precision='round_trip'), True)
    audit = pd.concat([past_audit, test_audit], ignore_index=True)
    if not audit.max_resolved_target.lt(audit.update_start).all() or not test.groupby(AP_KEY).size().eq(148).all():
        raise ValueError('Incomplete test coverage or an invalid training date')
    if hashes != {str(path): c.sha(path) for path in input_files}:
        raise ValueError('An archived input changed during the experiment')
    details, macro = metrics(test, decisions)
    paired_test_ap(test, winner).to_csv(out / 'paired_test_ap.csv', index=False)
    audit.to_csv(out / 'update_audit.csv', index=False)
    test.to_csv(out / 'test_scores.csv', index=False)
    details.to_csv(out / 'per_crop_metrics.csv', index=False)
    macro.to_csv(out / 'macro_metrics.csv')
    report(out, macro, winner)
    print(macro.round(4).to_string())


if __name__ == '__main__':
    main()
