"""Compare auxiliary-horizon training and first-crossing risk on matched forecast origins."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import core as c
from ewma_alert_followup import BASE, BLEND, EWMA
from post_qwen_model_screen import DATE, KEY, PRICE, SOURCE, evaluation_splits, match


ARCHIVE = c.ROOT / 'model_results/ewma_alert_followup_v03'
HORIZONS = (3, 5, 7)
LEVEL = .20
LABELS = {
    BASE: '가격·달력 로지스틱', EWMA: '가격 지수평활 로지스틱', BLEND: '지수평활 로지스틱 + TabPFN',
    'joint_357': '3·5·7관측 공동학습', 'joint_357_adjusted': '3·5·7관측 공동학습 + 7관측 별도 계수',
    'within_direct': '기간 내 급등 로지스틱', 'within_ewma': '기간 내 급등 지수평활 로지스틱',
    'within_hazard': '첫 급등 시점 예측 · 가격과 달력', 'within_hazard_ewma': '첫 급등 시점 예측 · 지수평활 추가',
}
MODELS = {'endpoint': (BASE, EWMA, BLEND, 'joint_357', 'joint_357_adjusted'),
          'within': ('within_direct', 'within_ewma', 'within_hazard', 'within_hazard_ewma')}


def prepare(crop):
    columns = []
    for span in (7, 14, 28):
        name = f'ewma_price_{span}'
        crop[name] = crop[PRICE] / crop[PRICE].ewm(span=span, adjust=False).mean() - 1.
        columns.append(name)
    future = pd.concat([crop[PRICE].shift(-lead) for lead in range(1, 8)], axis=1)
    hits = future.div(crop[PRICE], axis=0).sub(1.).ge(LEVEL).to_numpy()
    observed = future.notna().all(axis=1)
    crop['first_crossing'] = np.where(hits.any(axis=1), hits.argmax(axis=1) + 1, 8)
    for h in HORIZONS:
        crop[f'event_{h}'] = hits[:, h - 1].astype(int)
    if not np.array_equal(observed, crop.spike_label.notna()):
        raise ValueError('The seven future prices are available on different origins from the original label')
    if not np.array_equal(crop.loc[observed, 'event_7'], crop.loc[observed, 'spike_label']):
        raise ValueError('The original endpoint label changed')
    return crop[observed], columns


def design(values, labels, right_adjustment=False):
    sample_count, period_count = len(values), len(labels)
    times = np.tile(np.eye(period_count), (sample_count, 1))
    repeated = np.repeat(values, period_count, axis=0)
    columns = [repeated, times]
    if right_adjustment:
        columns.append(.5 * repeated * times[:, [-1]])
    return np.column_stack(columns)


def joint_score(train, valid, columns, endpoint_adjustment):
    normalize = make_pipeline(SimpleImputer(strategy='median', add_indicator=True), StandardScaler())
    x = normalize.fit_transform(train[columns])
    z = normalize.transform(valid[columns])
    labels = train[[f'event_{h}' for h in HORIZONS]].to_numpy()
    weights = np.ones_like(labels, dtype=float) / len(HORIZONS)
    for h, y in enumerate(labels.T):
        if y.min() != y.max():
            for val in (0, 1):
                mask = y == val
                weights[mask, h] *= len(y) / (2 * mask.sum())
    x = design(x, HORIZONS, endpoint_adjustment)
    z7 = design(z, HORIZONS, endpoint_adjustment)[2::len(HORIZONS)]
    est = LogisticRegression(C=1., max_iter=2000).fit(x, labels.ravel(), sample_weight=weights.ravel())
    return est.predict_proba(z7)[:, 1]


def hazard_score(train, valid, columns):
    normalize = make_pipeline(SimpleImputer(strategy='median', add_indicator=True), StandardScaler())
    x = normalize.fit_transform(train[columns])
    z = normalize.transform(valid[columns])
    leads = np.arange(1, 8)
    crossing = train.first_crossing.to_numpy()[:, None]
    at_risk = (leads <= crossing).ravel()
    events = (leads == crossing).ravel()
    if not events.any():
        return np.zeros(len(valid))
    est = LogisticRegression(C=1., max_iter=2000).fit(design(x, leads)[at_risk], events[at_risk])
    conditional = est.predict_proba(design(z, leads))[:, 1].reshape(-1, len(leads))
    return 1. - np.prod(1. - conditional, axis=1)


def compute(panel, groups, archive, test):
    results = []
    for item in c.ITEMS:
        crop, ewma = prepare(panel[panel.item.eq(item)].copy())
        simple = groups[item]['price_only']
        richer = simple + ewma
        for fold, train, valid in evaluation_splits(crop):
            if (fold == 'test') != test:
                continue
            if train.future_date.max() >= valid[DATE].min():
                raise ValueError(f'Training target dates leak into {item} {fold}')
            matching = archive[(archive.item == item) & (archive.fold == fold)]
            match(valid, matching)
            rows = valid[KEY + ['first_crossing']].merge(matching[KEY + [BASE, EWMA, BLEND]], on=KEY, validate='one_to_one')
            rows['joint_357'] = joint_score(train, valid, richer, False)
            rows['joint_357_adjusted'] = joint_score(train, valid, richer, True)
            train_within = train.assign(spike_label=train.first_crossing.le(7).astype(int))
            rows['within_direct'] = c.predict(train_within, valid, simple, 'LogisticRegression')
            rows['within_ewma'] = c.predict(train_within, valid, richer, 'LogisticRegression')
            rows['within_hazard'] = hazard_score(train, valid, simple)
            rows['within_hazard_ewma'] = hazard_score(train, valid, richer)
            rows = rows.assign(fold=fold, within_label=rows.first_crossing.le(7).astype(int))
            for target, models in MODELS.items():
                label = 'spike_label' if target == 'endpoint' else 'within_label'
                values = rows.rename(columns={label: 'actual'})
                results.append(values[['item', DATE, 'future_date', 'first_crossing', 'fold', 'actual', *models]].melt(
                    id_vars=['item', DATE, 'future_date', 'first_crossing', 'fold', 'actual'],
                    var_name='model', value_name='score').assign(target=target))
    return pd.concat(results, ignore_index=True)


def evaluate(thresholds, test):
    summaries = []
    for (target, model, item), threshold in thresholds.items():
        selected = test[(test.target == target) & (test.model == model) & (test.item == item)]
        alerted = selected.score.ge(threshold)
        lead = selected.loc[alerted & selected.actual.eq(1), 'first_crossing'].median() if target == 'within' else np.nan
        sums = c.metrics(selected.actual, selected.score, threshold)
        summaries.append(dict(target=target, model=model, item=item, threshold=threshold, median_lead=lead,
                              tp=sums['alerts'] - sums['false_alerts'], **sums))
    return pd.DataFrame(summaries)


def write_report(out, result, ranks):
    lines = ['# 여러 예측 기간을 함께 학습한 급등 예측과 첫 급등 시점 비교', '',
             '네 품목의 기존 5분기 검증과 2026년 상반기 시험 592개 기준일을 사용했다. '
             '각 예측 기간의 정답은 검증 시작 전에 확정된 과거 자료에서 만들었다. 모형 순위와 경보 기준은 과거 검증으로 고정했다.', '',
             '3·5·7관측 공동학습은 짧은 기간의 상승 정답을 보조 신호로 써서 기존 7번째 관측 +20% 급등을 예측했다. '
             '첫 급등 시점 모형은 직전까지 기준을 넘지 않은 조건에서 각 관측일에 처음 +20%에 도달할 가능성을 추정했다. '
             '[Ben Taieb 등의 다중 시점 예측 연구](https://doi.org/10.1016/j.neucom.2009.11.030) · '
             '[Allison의 이산시간 사건 분석](https://doi.org/10.2307/270718)', '']
    for target, heading in [('endpoint', '정확히 7번째 거래 관측에서 +20%'), ('within', '1~7번째 거래 관측 중 처음 +20%')]:
        section = result[result.target.eq(target)]
        group = section.groupby('model').agg(ap=('average_precision', 'mean'), prevalence=('prevalence', 'mean'),
                                            tp=('tp', 'sum'), fp=('false_alerts', 'sum'), positive=('positives', 'sum'))
        ordered = ranks[ranks.target.eq(target)]
        lines += [f'## {heading}', '', f'**{LABELS[ordered.iloc[0].model]}**의 과거 평균 AP가 가장 높았다.', '',
                  '| 모델 | 과거 AP | 시험 AP | 시험 급등률 | 탐지 | 오경보 |', '| --- | ---: | ---: | ---: | ---: | ---: |']
        for row in ordered.itertuples():
            t = group.loc[row.model]
            lines.append(f'| {LABELS[row.model]} | {row.ap:.4f} | {t.ap:.4f} | {t.prevalence:.1%} | {int(t.tp)}/{int(t.positive)} | {int(t.fp)} |')
        lines.append('')
    lines += ['두 표의 급등 정의와 급등률이 다르므로, 표 사이의 AP 차이로 모델 개선을 판단하지 않는다. '
              '시험 기간은 기존 실험에서 확인한 구간이다. `per_crop_metrics.csv`에는 기간 내 급등을 맞힌 원점에서 실제 첫 급등까지의 거래 관측 수 중앙값도 기록했다.']
    (out / 'RESULTS_KO.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    files = [SOURCE / 'national_ifs.csv', SOURCE / 'groups.json', ARCHIVE / 'oof_scores.csv', ARCHIVE / 'test_scores.csv']
    hashes = {str(f): c.sha(f) for f in files}
    c.writejson(out / 'protocol.json', dict(models=MODELS, horizon_auxiliary_labels=HORIZONS, level=LEVEL,
              inputs_sha256=hashes, script_sha256=c.sha(Path(__file__)), folds=c.FOLDS,
              selection='Highest crop-macro AP across five prior OOF folds; lock before fitting final held-out prediction models.',
              hazard='Train one row per origin and at-risk lead through first crossing or lead 7. Include lead indicators. Convert conditional risks to any-crossing probability.'))
    panel, groups = c.data()
    panel = panel.sort_values(['item', DATE])
    with threadpool_limits(limits=2):
        past = compute(panel, groups, pd.read_csv(files[2], parse_dates=[DATE, 'future_date'], float_precision='round_trip'), False)
        ranks = (past.groupby(['target', 'model', 'item']).apply(lambda part: average_precision_score(part.actual, part.score),
                                                               include_groups=False).rename('ap').reset_index()
                 .groupby(['target', 'model'], as_index=False).ap.mean().sort_values(['target', 'ap', 'model'], ascending=[True, False, True]))
        ranks.to_csv(out / 'frozen_oof_ranking.csv', index=False)
        saved = ranks.groupby('target', sort=False).head(1).set_index('target').model.to_dict()
        c.writejson(out / 'frozen_selection.json', saved)
        thresholds = {key: c.threshold(part.actual, part.score) for key, part in past.groupby(['target', 'model', 'item'])}
        chosen_thresholds = [dict(target=target, model=model, item=item, threshold=threshold)
                             for (target, model, item), threshold in thresholds.items()]
        pd.DataFrame(chosen_thresholds).to_csv(out / 'frozen_thresholds.csv', index=False)
        test = compute(panel, groups, pd.read_csv(files[3], parse_dates=[DATE, 'future_date'], float_precision='round_trip'), True)
    if test.groupby(['target', 'model', 'item']).size().ne(148).any() or not np.isfinite(test.score).all():
        raise ValueError('Expected 148 finite scores per crop and method')
    result = evaluate(thresholds, test)
    base = result[result.model.eq(BASE)]
    if (base.n.sum(), base.positives.sum(), base.tp.sum(), base.false_alerts.sum()) != (592, 56, 31, 150):
        raise ValueError('The original endpoint evaluation did not reproduce')
    if hashes != {str(f): c.sha(f) for f in files}:
        raise ValueError('The archived predictions or observations changed')
    past.to_csv(out / 'oof_predictions.csv', index=False)
    test.to_csv(out / 'test_predictions.csv', index=False)
    result.to_csv(out / 'per_crop_metrics.csv', index=False)
    write_report(out, result, ranks)
    print(f'Completed both forecast targets, {len(result)} crop evaluations and {test.shape[0]} test scores.')


if __name__ == '__main__':
    main()
