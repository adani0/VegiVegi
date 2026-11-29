"""Test recent supply features, a fixed blend, and causal alert rules."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score, f1_score

import core as c
from post_qwen_model_screen import DATE, KEY, PRICE, SOURCE, evaluation_splits, load_inputs, match


ARCHIVED = c.ROOT / 'model_results/post_qwen_model_screen_v01/predictions.csv'
BASE = 'logistic_baseline'
TAB = 'tabpfn_combined_archived'
EWMA = 'ewma_price'
SUPPLY = 'ewma_price_supply'
BLEND = 'ewma_tabpfn_blend'
MODELS = (BASE, TAB, EWMA, SUPPLY, BLEND)
POLICIES = ('f1', 'confirm_2', 'cooldown_3', 'rolling_90', 'rolling_90_cooldown_3')
LABELS = {BASE: '가격·달력 로지스틱', TAB: 'TabPFN', EWMA: '가격 지수평활 로지스틱',
          SUPPLY: '가격·거래량 지수평활 로지스틱', BLEND: '가격 지수평활 + TabPFN 결합',
          'f1': '기존 F1 경보 기준', 'confirm_2': '두 관측 연속 기준 초과',
          'cooldown_3': '경보 뒤 두 관측 쉬기', 'rolling_90': '최근 56개 점수의 상위 10% 기준',
          'rolling_90_cooldown_3': '최근 점수 기준 + 경보 뒤 두 관측 쉬기'}


def score_panel(panel, groups, saved, test):
    outputs = []
    for item in c.ITEMS:
        crop = panel[panel.item.eq(item)].copy()
        price_cols = []
        for span in (7, 14, 28):
            name = f'ewma_price_{span}'
            crop[name] = crop[PRICE] / crop[PRICE].ewm(span=span, adjust=False).mean() - 1.
            price_cols.append(name)
        supply_cols = ['참여시장수', 'max_market_share', 'volume_hhi']
        volume = np.log1p(crop['거래물량_kg'])
        for span in (7, 28):
            name = f'ewma_supply_{span}'
            crop[name] = volume - volume.ewm(span=span, adjust=False).mean()
            supply_cols.append(name)
        columns = groups[item]['price_only'] + price_cols
        labeled_crop = crop[crop.spike_label.notna()]
        for fold, train, valid in evaluation_splits(labeled_crop):
            if (fold == 'test') != test:
                continue
            if train.future_date.max() >= valid[DATE].min():
                raise ValueError(f'Target dates overlap the {item} {fold} evaluation')
            part = valid[KEY + ['observation_index']].assign(fold=fold)
            for model in (BASE, TAB):
                scores = saved[(saved.model == model) & (saved.item == item) & (saved.fold == fold)]
                match(part, scores)
                part = part.merge(scores[KEY + ['score']].rename(columns={'score': model}), on=KEY, validate='one_to_one')
            part[EWMA] = c.predict(train, valid, columns, 'LogisticRegression')
            part[SUPPLY] = c.predict(train, valid, columns + supply_cols, 'LogisticRegression')
            part[BLEND] = expit((logit(part[EWMA].clip(1e-6, 1 - 1e-6)) + logit(part[TAB].clip(1e-6, 1 - 1e-6))) / 2)
            if not np.isfinite(part[list(MODELS)]).all().all():
                raise ValueError(f'Missing or infinite prediction in {item} {fold}')
            outputs.append(part)
    return pd.concat(outputs, ignore_index=True)


def alert_rule(part, past_scores, model, policy, threshold):
    current = part[model].to_numpy()
    indices = part.observation_index.to_numpy()
    if policy.startswith('rolling_90'):
        prev = past_scores[model].to_numpy()[-56:]
        cut = (pd.Series(np.r_[prev, current]).rolling(56, min_periods=28).quantile(.9)
               .shift(1).iloc[len(prev):].to_numpy())
    else:
        cut = np.full(len(part), threshold)
    eligible = current >= cut
    if policy == 'confirm_2':
        eligible &= np.r_[False, eligible[:-1] & (np.diff(indices) == 1)]
    if policy in ('cooldown_3', 'rolling_90_cooldown_3'):
        last = -np.inf
        for j in np.flatnonzero(eligible):
            if indices[j] - last < 3:
                eligible[j] = False
            else:
                last = indices[j]
    return eligible, cut


def measure(part, predicted):
    actual = part.spike_label.to_numpy().astype(bool)
    indices = part.observation_index.to_numpy()
    # Count each uninterrupted run of positive forecast origins once.
    runs = np.cumsum(np.r_[True, (actual[1:] != actual[:-1]) | (np.diff(indices) != 1)])
    return dict(n=len(part), tp=int((actual & predicted).sum()), fp=int((~actual & predicted).sum()),
                positives=int(actual.sum()), f1=f1_score(actual, predicted, zero_division=0),
                positive_runs=len(np.unique(runs[actual])), detected_runs=len(np.unique(runs[actual & predicted])))


def evaluate(scores, history):
    metrics, decisions = [], []
    for (item, fold), part in scores.groupby(['item', 'fold'], sort=False):
        part = part.sort_values(DATE)
        hist = history[(history.item == item) & (history.future_date < part[DATE].iloc[0])].sort_values(DATE)
        if len(hist) < 28:
            raise ValueError(f'Insufficient earlier scores for {item} {fold}')
        for model in MODELS:
            # Match the existing alert audit when the first calibration window has one class.
            threshold = c.threshold(hist.spike_label, hist[model]) if hist.spike_label.nunique() == 2 else np.inf
            for policy in POLICIES:
                predicted, cuts = alert_rule(part, hist, model, policy, threshold)
                metrics.append(dict(model=model, policy=policy, item=item, fold=fold, **measure(part, predicted)))
                decisions.append(part[KEY + ['observation_index']].assign(fold=fold, model=model, policy=policy,
                                  score=part[model], threshold=cuts, alert=predicted))
    return pd.DataFrame(metrics), pd.concat(decisions, ignore_index=True)


def aggregate(metrics, decisions):
    summary = metrics.groupby(['model', 'policy'], as_index=False).agg(n=('n', 'sum'), tp=('tp', 'sum'), fp=('fp', 'sum'),
        positives=('positives', 'sum'), positive_runs=('positive_runs', 'sum'), detected_runs=('detected_runs', 'sum'))
    point_f1 = []
    for (model, policy, item), part in decisions.groupby(['model', 'policy', 'item']):
        point_f1.append(dict(model=model, policy=policy, item=item, f1=f1_score(part.spike_label, part.alert, zero_division=0)))
    macro = pd.DataFrame(point_f1).groupby(['model', 'policy'], as_index=False).f1.mean()
    return summary.merge(macro, on=['model', 'policy'], validate='one_to_one')


def macro_ap(frame):
    return pd.DataFrame([dict(model=model, item=item, ap=average_precision_score(part.spike_label, part[model]))
                         for item, part in frame.groupby('item') for model in MODELS]).groupby('model').ap.mean()


def write_report(out, aps, past, test, selected):
    ref = test[(test.model == BASE) & (test.policy == 'f1')].iloc[0]
    tab = test[(test.model == TAB) & (test.policy == 'f1')].iloc[0]
    row = test[(test.model == selected[0]) & (test.policy == selected[1])].iloc[0]
    base_past = past[(past.model == BASE) & (past.policy == 'f1')].iloc[0]
    chosen_past = past[(past.model == selected[0]) & (past.policy == selected[1])].iloc[0]
    lines = ['# 지수평활 입력과 경보 방식 후속 비교', '',
             '전국 물량가중 가격이 정확히 7번째 거래 관측에서 20% 이상 상승했는지를 평가했다. 과거 5분기 AP를 계산했다. '
             '경보 방식은 2025년 4개 분기를 차례로 평가해, 매번 그 전에 확정된 정답과 점수만 사용했다. '
             '2026년 상반기 592표본은 여러 차례 확인한 후향적 시험 구간이다.', '',
             '| 예측 모형 | 과거 평균 AP | 시험 평균 AP |', '| --- | ---: | ---: |']
    for model, values in aps.iterrows():
        lines.append(f'| {LABELS[model]} | {values.oof_ap:.4f} | {values.test_ap:.4f} |')
    lines += ['', '가격 지수평활 후보에는 최근 7·14·28관측 지수이동평균 대비 현재 가격 편차를 넣었다. '
              '거래량 후보에는 최근 거래량의 편차와 시장 구성 변수를 추가했다. 결합 후보는 가격 지수평활 모형과 TabPFN의 로그 오즈를 같은 비중으로 평균했다.', '',
              f'과거 경보 선택 결과는 **{LABELS[selected[0]]} / {LABELS[selected[1]]}**이다. '
              f'과거 전진 검증에서 탐지 {int(base_past.tp)}→{int(chosen_past.tp)}건, 오경보 {int(base_past.fp)}→{int(chosen_past.fp)}건이었다. '
              f'과거에 정한 조건을 통과한 대안은 {int(past.eligible.sum())}개였다. '
              '기존 로지스틱 대비 오경보 25% 감소 및 탐지 75% 유지가 조건이다. 통과 대안 중 연속 급등 구간을 가장 많이 잡은 방법을 골랐다.', '',
              '| 2026년 시험 | 잡은 급등일 | 오경보 | 잡은 연속 급등 구간 |', '| --- | ---: | ---: | ---: |',
              f'| 기존 로지스틱 | {int(ref.tp)}/{int(ref.positives)} | {int(ref.fp)} | {int(ref.detected_runs)}/{int(ref.positive_runs)} |',
              f'| TabPFN · 기존 F1 기준 | {int(tab.tp)}/{int(tab.positives)} | {int(tab.fp)} | {int(tab.detected_runs)}/{int(tab.positive_runs)} |',
              f'| 과거 검증 선택법 | {int(row.tp)}/{int(row.positives)} | {int(row.fp)} | {int(row.detected_runs)}/{int(row.positive_runs)} |', '',
              '기존 경보 감사와 같이, 기준을 맞출 과거 표본에 정답이 한 종류뿐이면 F1을 사용하는 경보를 끈다. '
              '초기 양파 검증의 이 규칙을 정렬하는 과정에서 과거 기준선 오경보가 298건에서 기존 감사와 같은 291건으로 바로잡혔다. '
              '정답, 모델 점수, 시험 표본과 선택 조건은 그대로다.', '',
              '연속 급등 구간은 품목별로 양성 원점이 끊기지 않고 이어지는 기간이다. 그중 하루라도 맞히면 해당 구간을 탐지한 것으로 셌다. '
              '서로 독립인 가격 충격의 수로 해석할 수 없다. [시계열에서 구간 단위 평가를 다룬 Tatbul 등](https://proceedings.neurips.cc/paper/2018/hash/8f468c873a32bb0619eaeb2050ba45d1-Abstract.html)', '',
              '과거 및 시험의 전체 비교는 `past_policy_summary.csv`와 `test_policy_summary.csv`에 저장했다. '
              '품목별·분기별 결과와 원점별 경보도 함께 보존했다.']
    (out / 'RESULTS_KO.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    panel, groups = load_inputs()
    price_history = pd.read_csv(SOURCE / 'national_ifs.csv', parse_dates=[DATE, 'future_date']).sort_values(['item', DATE])
    sources = [ARCHIVED, SOURCE / 'national_ifs.csv', SOURCE / 'groups.json', Path(__file__)]
    hashes = {str(path): c.sha(path) for path in sources}
    c.writejson(out / 'protocol.json', dict(models=MODELS, policies=POLICIES, folds=c.FOLDS, source_sha256=hashes,
              alert_selection='FP <= 75% and TP >= 75% versus the baseline over four forward validation folds. Maximize detected positive runs, then macro F1, then minimize FP; tie by model and policy.',
              f1_threshold='Disable F1-based alerts when historical calibration contains only one label, as in the existing alert audit.',
              rolling='Compare today to the 90th percentile of the 56 most recent available scores strictly before today; at least 28 required. No cap on future alert volume.',
              blend='Equal-weight log-odds mean. Model AP is a separate comparison from policy selection.'))
    saved = pd.read_csv(ARCHIVED, parse_dates=[DATE, 'future_date'], float_precision='round_trip')
    past = score_panel(price_history, groups, saved[saved.fold.ne('test')], test=False)
    m, d = evaluate(past[past.fold.ne(c.FOLDS[0][0])], past)
    past_stats = aggregate(m, d)
    ref = past_stats[(past_stats.model == BASE) & (past_stats.policy == 'f1')].iloc[0]
    if (ref.tp, ref.fp) != (79, 291):
        raise ValueError('The prior forward-validation benchmark was not reproduced')
    past_stats['eligible'] = (past_stats.fp <= .75 * ref.fp) & (past_stats.tp >= .75 * ref.tp)
    passers = past_stats[past_stats.eligible].sort_values(['detected_runs', 'f1', 'fp', 'model', 'policy'],
                                                         ascending=[False, False, True, True, True])
    selected = (BASE, 'f1') if passers.empty else (passers.iloc[0].model, passers.iloc[0].policy)
    past.to_csv(out / 'oof_scores.csv', index=False)
    past_stats.to_csv(out / 'past_policy_summary.csv', index=False)
    m.to_csv(out / 'past_per_crop_quarter.csv', index=False)
    d.to_csv(out / 'past_alerts.csv', index=False)
    historical_ap = macro_ap(past)
    c.writejson(out / 'frozen_selection.json', dict(model=selected[0], policy=selected[1], historical_ap=historical_ap.to_dict(),
              oof_sha256=c.sha(out / 'oof_scores.csv')))
    test = score_panel(price_history, groups, saved[saved.fold.eq('test')], test=True)
    match(panel[panel[DATE].ge('2026-01-01')], test)
    mt, dt = evaluate(test, past)
    test_stats = aggregate(mt, dt)
    bt = test_stats[(test_stats.model == BASE) & (test_stats.policy == 'f1')].iloc[0]
    if (bt.n, bt.positives, bt.tp, bt.fp) != (592, 56, 31, 150):
        raise ValueError('The original 592-origin benchmark was not reproduced')
    aps = pd.concat([historical_ap.rename('oof_ap'), macro_ap(test).rename('test_ap')], axis=1)
    test.to_csv(out / 'test_scores.csv', index=False)
    aps.to_csv(out / 'model_ap.csv')
    test_stats.to_csv(out / 'test_policy_summary.csv', index=False)
    mt.to_csv(out / 'test_per_crop.csv', index=False)
    dt.to_csv(out / 'test_alerts.csv', index=False)
    if hashes != {str(path): c.sha(path) for path in sources}:
        raise ValueError('A source file changed during the experiment')
    write_report(out, aps, past_stats, test_stats, selected)
    print(f'Completed {len(test)} test origins, {len(test_stats)} model/policy combinations. Selected {selected}.')


if __name__ == '__main__':
    main()
