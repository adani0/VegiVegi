"""Test score-scale and train-only stacking alternatives for EWMA–TabPFN combinations."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score

import core as c
from ewma_alert_followup import BASE, BLEND, EWMA, TAB
from post_qwen_model_screen import DATE, KEY, paired_test_ap


ARCHIVE = c.ROOT / 'model_results/ewma_alert_followup_v03'
REFERENCES = (BASE, TAB, BLEND)
CANDIDATES = ('probability_mean', 'historical_rank_mean', 'historical_rank_min', 'rank_stack', 'logit_stack')
LABELS = {BASE: '가격·달력 로지스틱', TAB: 'TabPFN', BLEND: '기존 로그 오즈 평균',
          'probability_mean': '확률 단순 평균', 'historical_rank_mean': '과거 점수 백분위 평균',
          'historical_rank_min': '두 백분위 중 낮은 점수', 'rank_stack': '백분위 가중 결합',
          'logit_stack': '로그 오즈 가중 결합'}


def quantiles(train, valid):
    x, z = [], []
    for name in (EWMA, TAB):
        past = np.sort(train[name].to_numpy())

        def estimate(values):
            lower = np.searchsorted(past, values, 'left')
            upper = np.searchsorted(past, values, 'right')
            return (1 + (lower + upper) / 2) / (len(past) + 2)

        x.append(estimate(train[name].to_numpy()))
        z.append(estimate(valid[name].to_numpy()))
    return np.column_stack(x), np.column_stack(z)


def positive_stack(train, test, actual):
    actual = np.asarray(actual, dtype=float)
    if len(np.unique(actual)) < 2:
        return test.mean(axis=1)
    center = train.mean(axis=0)
    scale = np.maximum(train.std(axis=0), 1e-4)
    x = np.column_stack((np.ones(len(train)), (train - center) / scale))
    z = np.column_stack((np.ones(len(test)), (test - center) / scale))
    anchor = np.array([0., .35, .35])
    penalty = np.array([0., .10, .10])

    def objective(beta):
        logodds = x @ beta
        gap = beta - anchor
        loss = (np.logaddexp(0., logodds) - actual * logodds).mean() + (penalty * gap ** 2).sum() / 2
        grad = x.T @ (expit(logodds) - actual) / len(actual) + penalty * gap
        return loss, grad

    init = np.r_[logit(actual.mean()), anchor[1:]]
    fit = minimize(objective, init, jac=True, method='L-BFGS-B', bounds=[(None, None), (0., None), (0., None)])
    if not fit.success:
        raise RuntimeError(f'Could not optimize combination: {fit.message}')
    return expit(z @ fit.x)


def predict(history, valid):
    pieces = []
    for (item, fold), part in valid.groupby(['item', 'fold'], sort=False):
        previous = history[(history.item == item) & (history.future_date < part[DATE].min())]
        if len(previous) < 50:
            raise ValueError(f'Insufficient earlier validation points for {item}, {fold}')
        x, z = quantiles(previous, part)
        train_logit = logit(previous[[EWMA, TAB]].to_numpy().clip(1e-6, 1 - 1e-6))
        test_logit = logit(part[[EWMA, TAB]].to_numpy().clip(1e-6, 1 - 1e-6))
        output = part[KEY + ['fold', *REFERENCES]].copy()
        output['probability_mean'] = part[[EWMA, TAB]].mean(axis=1)
        output['historical_rank_mean'] = z.mean(axis=1)
        output['historical_rank_min'] = z.min(axis=1)
        output['rank_stack'] = positive_stack(logit(x), logit(z), previous.spike_label)
        output['logit_stack'] = positive_stack(train_logit, test_logit, previous.spike_label)
        pieces.append(output.melt(id_vars=KEY + ['fold'], var_name='model', value_name='score'))
    return pd.concat(pieces, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    files = [ARCHIVE / 'oof_scores.csv', ARCHIVE / 'test_scores.csv']
    hashes = {str(p): c.sha(p) for p in files}
    c.writejson(out / 'protocol.json', dict(candidate_names=CANDIDATES, references=REFERENCES, source_sha256=hashes,
        script_sha256=c.sha(Path(__file__)), selection='Best new candidate by equal crop macro AP across 2025 forward quarters',
        calibration='Use earlier archived OOF forecasts with already resolved labels per crop; 2024Q4 warm-up; no test labels.' ))
    all_past = pd.read_csv(files[0], parse_dates=[DATE, 'future_date'], float_precision='round_trip')
    past = predict(all_past, all_past[all_past.fold.ne('2024-10-01')])
    rows = []
    for (model, item), part in past.groupby(['model', 'item']):
        rows.append(dict(model=model, item=item, oof_ap=average_precision_score(part.spike_label, part.score),
                         threshold=c.threshold(part.spike_label, part.score)))
    rules = pd.DataFrame(rows)
    ranks = rules.groupby('model').oof_ap.mean().sort_values(ascending=False)
    winner = ranks[ranks.index.isin(CANDIDATES)].index[0]
    rules.to_csv(out / 'frozen_thresholds.csv', index=False)
    c.writejson(out / 'frozen_selection.json', dict(selected_new=winner, macro_oof_ap=ranks.to_dict()))
    test = predict(all_past, pd.read_csv(files[1], parse_dates=[DATE, 'future_date'], float_precision='round_trip'))
    if not test.groupby(['model', 'item']).size().eq(148).all() or not np.isfinite(test.score).all():
        raise ValueError('Invalid test coverage or score')
    summary = []
    for policy in rules.itertuples():
        part = test[test.model.eq(policy.model) & test.item.eq(policy.item)]
        values = c.metrics(part.spike_label, part.score, policy.threshold)
        summary.append(dict(model=policy.model, item=policy.item, oof_ap=policy.oof_ap, threshold=policy.threshold,
                            tp=values['alerts'] - values['false_alerts'], **values))
    details = pd.DataFrame(summary)
    macro = details.groupby('model').agg(oof_ap=('oof_ap', 'mean'), test_ap=('average_precision', 'mean'),
                tp=('tp', 'sum'), fp=('false_alerts', 'sum')).sort_values('oof_ap', ascending=False)
    paired = test[test.model.ne(BASE)].replace({'model': {BLEND: BASE}})
    ci = paired_test_ap(paired, winner).replace({'candidate': {BASE: BLEND}, 'reference': {BASE: BLEND}})
    ci.to_csv(out / 'paired_test_ap.csv', index=False)
    if hashes != {str(p): c.sha(p) for p in files}:
        raise ValueError('Archived scores changed')
    past.to_csv(out / 'past_scores.csv', index=False)
    test.to_csv(out / 'test_scores.csv', index=False)
    details.to_csv(out / 'per_crop_metrics.csv', index=False)
    macro.to_csv(out / 'macro_metrics.csv')
    report = ['# 지수평활 로지스틱과 TabPFN의 점수 결합', '',
              '각 품목에서 2024년 4분기를 초기 보정에만 사용하고, 2025년 4개 분기를 전진 검증했다. '
              '과거 두 모델의 점수 분포로 백분위를 구하고, 가중치 적합에도 그때까지 확정된 과거 정답만 사용했다. '
              '기존 방식도 같은 과거 비교 기간으로 재평가했다. [예측 결합 연구](https://www.sciencedirect.com/science/chapter/handbook/pii/S1574070605010049)', '',
              f'새 후보 중 **{LABELS[winner]}**가 과거 평균 AP 1위였다. 아래 경보 기준은 이번 과거 네 분기로 산출해서 기존 보고서의 5분기 기준과 다를 수 있다. '
              '시험은 같은 2026년 상반기 592개다.', '',
              '| 모델 | 과거 AP | 시험 AP | 탐지 | 오경보 |', '| --- | ---: | ---: | ---: | ---: |']
    for model, r in macro.iterrows():
        report.append(f'| {LABELS[model]} | {r.oof_ap:.4f} | {r.test_ap:.4f} | {int(r.tp)}/56 | {int(r.fp)} |')
    report += ['', '과거 순위, 원점별 예측 및 14관측 블록으로 계산한 AP 차이의 불확실성도 함께 저장했다.']
    (out / 'RESULTS_KO.md').write_text('\n'.join(report) + '\n', encoding='utf-8')
    print(macro.round(4).to_string())


if __name__ == '__main__':
    main()
