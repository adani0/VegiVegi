"""Compare models and warning rules for a +20% rise 5–9 calendar days ahead."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from threadpoolctl import threadpool_limits

import core as c
import weekly_variant_screen as screen
from alert_policy_audit_20261126 import calibrate, threshold as alert_threshold


SOURCE = c.ROOT / 'model_results/weekly_variant_screen_v01'
DATE, KEY = screen.DATE, screen.KEY
REFERENCE = ('base_hgb', 'f1')
POLICIES = {'f1': (None, 0), 'f1_pause2': (None, 2), 'keep_all': (1., 0),
            'keep_all_pause1': (1., 1), 'keep_all_pause2': (1., 2), 'keep_90_pause2': (.90, 2)}
LABELS = {'base_hgb': '기존 히스토그램 부스팅', 'base_logistic': '가격·달력 로지스틱',
          'base_ewma': '지수평활 로지스틱', 'base_catboost': 'CatBoost', 'base_ridge': '릿지 변화율 회귀',
          'base_tabpfn': 'TabPFN', 'base_combined': '지수평활 로지스틱 + TabPFN',
          'week_logistic': '전주 지표 로지스틱', 'week_ewma': '전주 지표 + 지수평활 로지스틱',
          'week_hgb': '전주 지표 히스토그램 부스팅', 'week_catboost': '전주 지표 CatBoost',
          'week_ridge': '전주 지표 릿지 회귀', 'season_hgb': '월 계절성 히스토그램 부스팅',
          'extra_trees': 'ExtraTrees', 'lightgbm': 'LightGBM', 'svm': 'RBF-SVM',
          'episode_weighted_hgb': '급등 구간 가중 히스토그램 부스팅'}
POLICY_NAMES = {'f1': '기존 일별 F1 기준', 'f1_pause2': 'F1 기준 + 두 거래 관측 쉬기',
                'keep_all': '과거 구간 탐지 100% 기준', 'keep_all_pause1': '구간 탐지 기준 + 한 거래 관측 쉬기',
                'keep_all_pause2': '구간 탐지 기준 + 두 거래 관측 쉬기',
                'keep_90_pause2': '과거 구간 탐지 90% 기준 + 두 거래 관측 쉬기'}


def load_crops(path):
    raw = pd.read_csv(path, parse_dates=[DATE]).sort_values(['item', DATE])
    out = {}
    for item, group in raw.groupby('item'):
        positions = pd.Series(np.arange(len(group)), index=group[DATE])
        _, features, targets = screen.prepare(group)
        panel = targets['window5_9'].copy()
        panel['observation_index'] = panel[DATE].map(positions)
        out[item] = panel, features
    return out


def episodes(rows):
    labels = rows.spike_label.to_numpy(dtype=bool)
    positions = rows.observation_index.to_numpy()
    folds = rows.fold.to_numpy()
    cuts = np.r_[True, (labels[1:] != labels[:-1]) | (np.diff(positions) != 1) | (folds[1:] != folds[:-1])]
    return np.where(labels, np.cumsum(cuts), -1)


def fitted_scores(train, valid, features, checkpoint):
    cols = features['original']
    scores = screen.w.fit(train, valid, cols, True, checkpoint).rename(columns={name: 'base_' + name for name in screen.w.MODEL})
    week = screen.w.fit(train, valid, features['week_existing'], False, None)
    for name in ['logistic', 'ewma', 'hgb', 'catboost', 'ridge']:
        scores['week_' + name] = week[name]
    scores['season_hgb'] = c.predict(train, valid, features['month2'], 'HistGradientBoosting')
    scores['extra_trees'] = c.predict(train, valid, cols, 'ExtraTrees')
    scores['lightgbm'] = c.predict(train, valid, cols, 'LightGBM')
    y = train.spike_label.astype(int)
    if y.nunique() < 2:
        scores['svm'] = y.mean()
        scores['episode_weighted_hgb'] = y.mean()
        return scores
    svm = make_pipeline(SimpleImputer(strategy='median', add_indicator=True), StandardScaler(),
                        SVC(C=1., gamma='scale', class_weight='balanced', random_state=c.SEED))
    scores['svm'] = svm.fit(train[cols], y).decision_function(valid[cols])
    run = episodes(train.assign(fold='train'))
    positive = y.eq(1).to_numpy()
    weights = np.ones(len(y))
    counts = np.bincount(run[positive])
    weights[positive] = 1 / np.sqrt(counts[run[positive]])
    for mask in [positive, ~positive]:
        weights[mask] *= len(y) / (2 * weights[mask].sum())
    tree = c.model('HistGradientBoosting').set_params(histgradientboostingclassifier__class_weight=None)
    tree.fit(train[cols], y, histgradientboostingclassifier__sample_weight=weights)
    scores['episode_weighted_hgb'] = tree.predict_proba(valid[cols])[:, 1]
    return scores


def model_run(crops, archive, test, checkpoint):
    records = []
    for start, end in ([(screen.w.public.TEST_START, None)] if test else screen.w.public.VALIDATION):
        fold = 'test' if test else start
        for item, (panel, features) in crops.items():
            train, valid = panel[panel.all_resolved.lt(start)], panel[panel[DATE].ge(start)]
            if end:
                valid = valid[valid.all_resolved.le(end)]
            if train.all_resolved.max() >= valid[DATE].min():
                raise ValueError('A training outcome was unavailable at forecast time')
            old = archive[archive.item.eq(item) & archive.fold.eq(fold)]
            pd.testing.assert_frame_equal(valid[KEY].reset_index(drop=True), old[KEY].reset_index(drop=True), check_dtype=False)
            result = fitted_scores(train, valid, features, checkpoint)
            if not np.allclose(result.base_hgb.to_numpy(), old.score.to_numpy(), rtol=1e-10, atol=1e-12):
                raise ValueError('The original score was not reproduced')
            result['base_hgb'] = old.score.to_numpy()
            result['observation_index'] = valid.observation_index.to_numpy()
            result['fold'] = fold
            result['max_resolved_training_date'] = train.all_resolved.max()
            records.append(result)
        print(f'Finished {fold}', flush=True)
    return pd.concat(records, ignore_index=True)


def notifications(rows, model, thresholds, pause):
    ok = rows[model].to_numpy()[None, :] >= np.atleast_1d(thresholds)[:, None]
    if pause:
        recently = np.full(len(ok), -10000)
        positions = rows.observation_index.to_numpy()
        folds = rows.fold.to_numpy()
        for i, value in enumerate(positions):
            if i == 0 or folds[i] != folds[i - 1]:
                recently.fill(-10000)
            ok[:, i] &= value - recently > pause
            recently[ok[:, i]] = value
    return ok


def covered(mask, runs):
    return set(runs[mask & (runs >= 0)])


def threshold(rows, model, policy, runs, reference_count):
    retention, pause = POLICIES[policy]
    if retention is None:
        return alert_threshold(calibrate(rows.assign(score=rows[model]), 'F1'))
    target = int(np.ceil(retention * reference_count))
    if target == 0 or not (runs >= 0).any():
        return np.inf
    candidates = np.r_[np.unique(rows[model].to_numpy())[::-1], np.inf]
    alerts = notifications(rows, model, candidates, pause)
    event_count = np.zeros(len(candidates), dtype=int)
    for episode in np.unique(runs[runs >= 0]):
        event_count += alerts[:, runs == episode].any(axis=1)
    eligible = np.flatnonzero(event_count >= target)
    if not len(eligible):
        eligible = np.flatnonzero(event_count == event_count.max())
    false = alerts[:, runs < 0].sum(axis=1)
    count = alerts.sum(axis=1)
    index = eligible[np.lexsort((-candidates[eligible], count[eligible], false[eligible]))[0]]
    return candidates[index]


def evaluate_calibrations(past, future=None):
    results, rules, predictions = [], [], []
    for item, history in past.groupby('item'):
        history = history.sort_values(DATE)
        folds = sorted(history.fold.unique())[1:] if future is None else ['test']
        for fold in folds:
            known = history[history.future_date.lt(fold)] if future is None else history
            valid = history[history.fold.eq(fold)] if future is None else future[future.item.eq(item)].sort_values(DATE)
            train_runs, eval_runs = episodes(known), episodes(valid)
            reference_cut = threshold(known, *REFERENCE, train_runs, 0)
            baseline_known = notifications(known, REFERENCE[0], reference_cut, 0)[0]
            baseline_alerts = notifications(valid, REFERENCE[0], reference_cut, 0)[0]
            base_runs = covered(baseline_alerts, eval_runs)
            ref_count = len(covered(baseline_known, train_runs))
            for model in LABELS:
                for policy, (_, pause) in POLICIES.items():
                    cut = threshold(known, model, policy, train_runs, ref_count)
                    alerts = notifications(valid, model, cut, pause)[0]
                    runs = covered(alerts, eval_runs)
                    rules.append(dict(item=item, fold=fold, model=model, policy=policy, threshold=cut,
                                      calibration_reference_runs=ref_count))
                    results.append(dict(item=item, fold=fold, model=model, policy=policy, n=len(valid),
                        positive_origins=int((eval_runs >= 0).sum()), runs=len(set(eval_runs) - {-1}),
                        detected_runs=len(runs), baseline_runs_kept=len(runs & base_runs), baseline_runs_lost=len(base_runs - runs),
                        new_runs_detected=len(runs - base_runs), tp=int((alerts & (eval_runs >= 0)).sum()),
                        fp=int((alerts & (eval_runs < 0)).sum())))
                    if future is not None:
                        predictions.append(valid[KEY + ['observation_index']].assign(model=model, policy=policy, score=valid[model],
                                positive_run=eval_runs, alert=alerts, reference_alert=baseline_alerts))
    return pd.DataFrame(results), pd.DataFrame(rules), pd.concat(predictions, ignore_index=True) if predictions else None


def summary(metrics):
    return metrics.groupby(['model', 'policy'], as_index=False)[['n', 'positive_origins', 'runs', 'detected_runs', 'baseline_runs_kept',
        'baseline_runs_lost', 'new_runs_detected', 'tp', 'fp']].sum()


def select(history):
    base = history[history.model.eq(REFERENCE[0]) & history.policy.eq(REFERENCE[1])].iloc[0]
    candidates = history[history.fp.lt(base.fp) & history.detected_runs.ge(base.detected_runs)]
    same = candidates[candidates.baseline_runs_lost.eq(0)]
    near = history[history.fp.lt(base.fp) & history.detected_runs.ge(.90 * base.detected_runs)]

    def top(rows):
        if rows.empty:
            return list(REFERENCE)
        row = rows.sort_values(['fp', 'detected_runs', 'baseline_runs_lost', 'model', 'policy'],
                               ascending=[True, False, True, True, True]).iloc[0]
        return [row.model, row.policy]

    return {'count_preserving': top(candidates), 'same_runs_preserving': top(same), 'retaining_90pct': top(near),
            'qualified_count': len(candidates), 'qualified_same_runs': len(same), 'qualified_retaining_90pct': len(near)}


def write_report(out, past, final, picks):
    table = final.set_index(['model', 'policy'])
    history = past.set_index(['model', 'policy'])
    ref = table.loc[REFERENCE]
    text = ['# 5~9일 사이 20% 급등 경보의 구간 탐지와 오경보', '',
            '예측 기준일 가격과 비교해 5~9달력일 사이 실제 거래가격이 한 번이라도 20% 이상 높아졌는지를 평가했다. '
            '같은 품목의 연속 양성 예측 기준일을 한 구간으로 묶고, 그중 한 번이라도 경보를 맞히면 구간 탐지로 셌다. '
            '오경보는 양성이 아닌 예측 기준일에 보낸 알림 수다.', '',
            '이전 aT 하반기 476개 표본과 결과 정의를 유지했다. 과거 다섯 분기 전진 검증에서 기존보다 총 구간 탐지가 줄지 않고 '
            '오경보가 적은 구성 중 오경보가 가장 적은 것을 먼저 선택했다. 기존에 잡은 구간을 모두 다시 잡는 조건과, '
            '총 구간 탐지의 90% 이상을 유지하는 조건도 별도로 검토했다.', '',
            '구간 탐지 기준은 과거에 기존 경보가 포착한 구간 수를 기준으로 한다. 경보 뒤 쉬는 규칙은 예측 시점까지의 알림만 보고 '
            '다음 한두 거래 관측일의 반복 출력을 제한한다.', '',
            '| 과거 선택 기준 | 방법 | 과거 구간 탐지 / 오경보 | 시험 구간 탐지 | 기존에 놓친 구간 추가 탐지 | 기존이 잡았으나 놓친 구간 | 시험 오경보 |',
            '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    for meaning, key in [('기존', REFERENCE), ('총 구간 수 유지', picks['count_preserving']),
                         ('같은 구간 유지', picks['same_runs_preserving']), ('총 90% 이상 유지', picks['retaining_90pct'])]:
        model, policy = key
        a, b = history.loc[(model, policy)], table.loc[(model, policy)]
        text.append(f'| {meaning} | {LABELS[model]} · {POLICY_NAMES[policy]} | {a.detected_runs:g} / {a.fp:g} | '
                    f'{b.detected_runs:g}/{ref.runs:g} | {b.new_runs_detected:g} | {b.baseline_runs_lost:g} | {b.fp:g} |')
    text += ['', f'과거 검증 통과 조합은 총 구간 수 유지 {picks["qualified_count"]}개, 같은 구간 유지 {picks["qualified_same_runs"]}개, '
             f'총 90% 이상 유지 {picks["qualified_retaining_90pct"]}개이다. 통과 조합이 없으면 해당 선택에서는 기존 방식을 적용했다.', '',
             '연속된 양성 기준일을 묶은 구간이므로 여러 경보가 하나의 시장 가격 움직임과 연결될 수 있다. 결과는 기존에 여러 차례 평가한 하반기 자료에 대한 후향 비교다.', '',
             '[모든 조합의 과거 결과](past_summary.csv) · [모든 조합의 시험 결과](test_summary.csv)']
    (out / 'RESULTS_KO.md').write_text('\n'.join(text) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--tabpfn', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    sources = [args.data, args.tabpfn, SOURCE / 'horizon_oof_predictions.csv', SOURCE / 'horizon_test_predictions.csv',
               SOURCE / 'frozen_selection.json']
    checks = {str(p): c.sha(p) for p in sources}
    previous = json.loads(sources[4].read_text(encoding='utf-8'))
    if previous['horizons_fixed_hgb_bundle'] != 'original':
        raise ValueError('The declared existing reference is no longer the archived calendar HGB')
    c.writejson(out / 'protocol.json', dict(inputs_sha256=checks, script_sha256=c.sha(Path(__file__)),
        horizon='any trading close on days 5 through 9 inclusive, >=20% above issue-date price', models=LABELS,
        policies=POLICIES, matching='Same issue dates and labels as the prior 476-origin experiment.',
        selection='Forward historic folds only. Minimize false alerts subject to no decrease in captured groups. Predeclared same-group and 90% sensitivities.'))
    crops = load_crops(args.data)
    with threadpool_limits(limits=2):
        archive_past = pd.read_csv(sources[2], parse_dates=[DATE, 'future_date'], float_precision='round_trip').query('target == "window5_9"')
        past = model_run(crops, archive_past, False, args.tabpfn)
        review, calibration, _ = evaluate_calibrations(past)
        frozen = summary(review)
        picks = select(frozen)
        c.writejson(out / 'frozen_selection.json', picks)
        past.to_csv(out / 'oof_scores.csv', index=False)
        review.to_csv(out / 'past_per_crop_quarter.csv', index=False)
        calibration.to_csv(out / 'past_calibration.csv', index=False)
        frozen.to_csv(out / 'past_summary.csv', index=False)
        archive_test = pd.read_csv(sources[3], parse_dates=[DATE, 'future_date'], float_precision='round_trip').query('target == "window5_9"')
        test = model_run(crops, archive_test, True, args.tabpfn)
    result, limits, notices = evaluate_calibrations(past, test)
    final = summary(result)
    old = final[final.model.eq(REFERENCE[0]) & final.policy.eq(REFERENCE[1])].iloc[0]
    if (old.n, old.positive_origins, old.runs, old.detected_runs, old.tp, old.fp) != (476, 137, 40, 34, 112, 148):
        raise ValueError('The baseline labels and alert counts did not reproduce')
    if checks != {str(p): c.sha(p) for p in sources} or not test.max_resolved_training_date.lt(test[DATE]).all():
        raise ValueError('Input or chronology verification failed')
    test.to_csv(out / 'test_scores.csv', index=False)
    final.to_csv(out / 'test_summary.csv', index=False)
    result.to_csv(out / 'test_per_crop.csv', index=False)
    limits.to_csv(out / 'test_frozen_thresholds.csv', index=False)
    notices.to_csv(out / 'test_alerts.csv', index=False)
    write_report(out, frozen, final, picks)
    print(f'Completed {len(final)} model/policy configurations on {old.n} forecast origins.', flush=True)


if __name__ == '__main__':
    main()
