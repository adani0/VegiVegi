"""Test two-stage warning scores and overlapping-target suppression for TabPFN."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logsumexp
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import core as c
import window_episode_alerts as ep
import window_tabpfn_policy_search as prior
from post_qwen_model_screen import DATE, KEY, PRICE
from weekly_variant_screen import prepare


ARCHIVE = c.ROOT / 'model_results/window_episode_alerts_v01'
EXTRA = c.ROOT / 'model_results/window_tabpfn_feature_models_v01'
WINDOW = (5, 9)
STATIC = ['base_tabpfn', 'week_catboost', 'base_hgb', 'week_ewma', 'week_ridge', 'extra_trees',
          'tab_full_week', 'tab_relative_week', 'tab_calendar4', 'cat_relative_week']
TEMPORAL = ['tab_delta', 'tab_change_since_two', 'tab_prior_mean3', 'cat_delta', 'tab_minus_cat',
            'week_price_change', 'previous_week_price_change', 'week_price_vs_mean', 'week_price_volatility',
            'month_sin', 'month_cos']
GATES = {'stack_static': '여러 모델 점수를 학습한 보조 모델', 'stack_temporal': '최근 위험과 가격 흐름을 반영한 보조 모델',
         'stack_tree': '트리 기반 보조 모델', 'stack_episode': '급등 구간별 적중을 학습한 보조 모델'}
FRACTIONS = {'keep_all': 1., 'keep_95': .95, 'keep_90': .90}
OVERLAPS = [(days, price_margin, confirm) for days in (2, 3) for price_margin in (.03, .05)
            for confirm in (False, True)]
REFERENCE = ('TabPFN', 'original')


def indicators(scores, raw):
    prices = []
    for item, frame in raw.groupby('item'):
        f, _, _ = prepare(frame)
        names = ['week_price_change', 'previous_week_price_change', 'week_price_vs_mean', 'week_price_volatility',
                 'month_sin', 'month_cos']
        prices.append(f[['item', DATE, PRICE, *names]])
    data = scores.merge(pd.concat(prices), on=['item', DATE], validate='one_to_one').sort_values(['item', DATE])
    if len(data) != len(scores):
        raise ValueError('A score was not aligned with observed prices')
    for item in c.ITEMS:
        data['crop_' + item] = data.item.eq(item).astype(int)
    per = data.groupby(['item', 'fold'], sort=False)
    data['tab_delta'] = per.base_tabpfn.diff()
    data['tab_change_since_two'] = per.base_tabpfn.diff(2)
    data['tab_prior_mean3'] = per.base_tabpfn.transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
    data['cat_delta'] = per.week_catboost.diff()
    data['tab_minus_cat'] = data.base_tabpfn - data.week_catboost
    return data


@threadpool_limits.wrap(limits=2)
def precalculated(raw, test):
    enriched = []
    for fold in (['test'] if test is not None else sorted(raw.fold.unique())[1:]):
        past = raw if test is not None else raw[raw.future_date.lt(fold)]
        valid = (test if test is not None else raw[raw.fold.eq(fold)]).copy()
        ref, cat, confidence = [], [], []
        for item, current in valid.groupby('item'):
            earlier = past[past.item.eq(item)].sort_values(DATE)
            now = current.sort_values(DATE)
            if earlier.future_date.max() >= now[DATE].min():
                raise ValueError('The earlier score or label crosses the fold boundary')
            ref.append(pd.Series(prior.original_alerts(earlier, now, prior.TAB), index=now.index))
            cat.append(pd.Series(prior.original_alerts(earlier, now, prior.CAT), index=now.index))
            confidence.append(pd.Series(now.week_catboost.ge(earlier.week_catboost.quantile(.8)).to_numpy(), index=now.index))
        valid['tab_alarm'], valid['cat_alarm'], valid['cat_confident'] = pd.concat(ref), pd.concat(cat), pd.concat(confidence)
        predict_scores(past, valid)
        enriched.append(valid)
        print(f'Finished secondary predictions for {fold}', flush=True)
    return pd.concat(enriched, ignore_index=True)


def episode_learner(x, z, history):
    x = np.column_stack((np.ones(len(x)), x))
    z = np.column_stack((np.ones(len(z)), z))
    positives = []
    for _, group in history.groupby('item', sort=False):
        loc = history.index.get_indexer(group.index)
        groups = ep.episodes(group)
        positives.extend(loc[groups == i] for i in np.unique(groups[groups >= 0]))
    negative = history.spike_label.eq(0).to_numpy()
    if not positives or not negative.any():
        return np.full(len(z), history.spike_label.mean())
    regularizer = np.r_[0., np.full(x.shape[1] - 1, .07)]

    def loss(beta):
        eta = x @ beta
        neg = eta[negative]
        objective = .5 * np.logaddexp(0, neg).mean() + .5 * (regularizer * beta ** 2).sum()
        grad = .5 * (expit(neg) @ x[negative]) / len(neg) + regularizer * beta
        scale = .5 / len(positives)
        for members in positives:
            logits = 3. * eta[members]
            normalization = logsumexp(logits)
            severity = (normalization - np.log(len(members))) / 3.
            objective += scale * np.logaddexp(0, -severity)
            grad -= scale * expit(-severity) * (np.exp(logits - normalization) @ x[members])
        return objective, grad

    fit = minimize(loss, np.zeros(x.shape[1]), jac=True, method='L-BFGS-B')
    if not fit.success:
        raise RuntimeError(f'The episode-based fit did not converge: {fit.message}')
    return expit(z @ fit.x)


def predict_scores(train, valid):
    crop_flags = [f'crop_{item}' for item in c.ITEMS]
    columns = {'stack_static': STATIC + crop_flags,
               **{name: STATIC + TEMPORAL + crop_flags for name in GATES if name != 'stack_static'}}
    for name, cols in columns.items():
        processor = make_pipeline(SimpleImputer(strategy='median', add_indicator=True), StandardScaler())
        x, z = processor.fit_transform(train[cols]), processor.transform(valid[cols])
        y = train.spike_label.to_numpy(int)
        if name == 'stack_episode':
            valid[name] = episode_learner(x, z, train)
        elif name == 'stack_tree':
            model = HistGradientBoostingClassifier(max_iter=110, max_leaf_nodes=7, min_samples_leaf=25,
                                                    l2_regularization=8., random_state=c.SEED)
            valid[name] = model.fit(x, y).predict_proba(z)[:, 1]
        else:
            valid[name] = LogisticRegression(C=.1, max_iter=2000).fit(x, y).predict_proba(z)[:, 1]
    if not np.isfinite(valid[list(GATES)]).all().all():
        raise ValueError('Invalid prediction from the second-stage model')


def overlap_alerts(part, min_days, price_change, corroborate):
    alerts = np.zeros(len(part), dtype=bool)
    prices, times = part[PRICE].to_numpy(), part[DATE].to_numpy(dtype='datetime64[D]')
    risk = part.base_tabpfn.to_numpy()
    evidence = part.cat_confident.to_numpy()
    last = None
    for idx in np.flatnonzero(part.tab_alarm.to_numpy()):
        overlapping = last is not None and 5 - (times[idx] - times[last]).astype(int) >= min_days
        if (overlapping and abs(prices[idx] / prices[last] - 1) < price_change
                and risk[idx] <= risk[last] and not (corroborate and evidence[idx])):
            continue
        alerts[idx], last = True, idx
    return alerts


def gate_threshold(earlier, name, fraction):
    runs = ep.episodes(earlier)
    ref = earlier.tab_alarm.to_numpy()
    target = int(np.ceil(fraction * len(ep.covered(ref, runs))))
    if not target:
        return np.inf
    scores = earlier[name].to_numpy()
    limits = np.unique(scores[ref])[::-1]
    emit = ref[None, :] & (scores[None, :] >= limits[:, None])
    eligible = sum(emit[:, runs == g].any(axis=1) for g in ep.covered(ref, runs)) >= target
    return float(limits[np.flatnonzero(eligible)[0]])


def evaluate(past, test=None):
    metrics, notices, thresholds = [], [], []
    for item, full in past.groupby('item'):
        full = full.sort_values(DATE)
        folds = ['test'] if test is not None else sorted(full.fold.unique())[1:]
        for fold in folds:
            cal = full if test is not None else full[full.future_date.lt(fold)]
            now = (test[test.item.eq(item)] if test is not None else full[full.fold.eq(fold)]).sort_values(DATE)
            original = now.tab_alarm.to_numpy()
            info = [('TabPFN', 'original', original), ('CatBoost', 'original', now.cat_alarm.to_numpy()),
                    ('previous_repeat', 'fixed', prior.suppress_repeats(now, original, 2, .75))]
            for model in GATES:
                for policy, fraction in FRACTIONS.items():
                    cut = gate_threshold(cal, model, fraction)
                    thresholds.append(dict(item=item, fold=fold, model=model, policy=policy, threshold=cut))
                    info.append((model, policy, original & now[model].ge(cut).to_numpy()))
            for overlap, pct, cross in OVERLAPS:
                name = f'overlap_{overlap}_{pct:.2f}_{int(cross)}'
                info.append((name, 'fixed', overlap_alerts(now, overlap, pct, cross)))
            runs = ep.episodes(now)
            originally_found = ep.covered(original, runs)
            for model, policy, alert in info:
                detection = ep.covered(alert, runs)
                metrics.append(dict(item=item, fold=fold, model=model, policy=policy, n=len(now),
                    detected=len(detection), runs=len(set(runs) - {-1}), lost_tab=len(originally_found - detection),
                    tp=int((alert & (runs >= 0)).sum()), fp=int((alert & (runs < 0)).sum())))
                if test is not None:
                    notices.append(now[KEY].assign(positive_run=runs, model=model, policy=policy, alert=alert, tab_alert=original))
    return pd.DataFrame(metrics), pd.DataFrame(thresholds), pd.concat(notices, ignore_index=True) if notices else None


def paired_totals(data):
    return data.groupby(['model', 'policy'], as_index=False)[['n', 'detected', 'runs', 'lost_tab', 'tp', 'fp']].sum()


def selection(data):
    base = data[data.model.eq('TabPFN')].iloc[0]
    plausible = data[data.fp.lt(base.fp) & data.model.ne('CatBoost')]
    choices = {}
    for criterion, condition in [('same', plausible.lost_tab.eq(0)), ('count95', plausible.detected.ge(.95 * base.detected)),
                                 ('count90', plausible.detected.ge(.90 * base.detected))]:
        p = plausible[condition].sort_values(['fp', 'detected', 'model', 'policy'], ascending=[True, False, True, True])
        choices[criterion] = dict(pair=list(REFERENCE) if p.empty else p.iloc[0][['model', 'policy']].tolist(), eligible=len(p))
    return choices


def report(out, historical, test, picks):
    p, t = [table.set_index(['model', 'policy']) for table in (historical, test)]
    lines = ['# 기존 TabPFN 알림의 추가 오경보 감소 방법', '',
             '예측일보다 20% 이상 높은 거래가격이 5~9달력일 사이에 한 번이라도 있는지를 같은 476개 기준일에서 평가했다. '
             '기존 TabPFN에 새로운 경보를 더하지 않고, 어떤 알림을 건너뛸지 비교했다. CatBoost는 이전 규칙으로 재현해 비교했다.', '',
             '과거 첫 분기는 예측 점수 학습, 둘째 분기는 경보 기준 준비에 사용했다. 나머지 네 분기에서 선택하고, 하반기 전체에 적용했다. '
             '기간 시작 전에 결과가 확정된 표본으로만 보조 모델과 경보 기준을 정했다.', '',
             '| 선택 | 방법 | 과거 탐지 / 오경보 | 시험 탐지 / 오경보 | 시험에서 사라진 기존 구간 |',
             '| --- | --- | ---: | ---: | ---: |']
    for name, key in [('기존 TabPFN', REFERENCE), ('기존 CatBoost', ('CatBoost', 'original')),
                     ('이전 반복 경보 후보', ('previous_repeat', 'fixed')),
                     ('같은 구간 유지', tuple(picks['same']['pair'])), ('과거 탐지 95% 유지', tuple(picks['count95']['pair'])),
                     ('과거 탐지 90% 유지', tuple(picks['count90']['pair']))]:
        a, b = p.loc[key], t.loc[key]
        display = GATES.get(key[0], key[0])
        if key[0].startswith('overlap_'):
            _, overlap, pct, cat = key[0].split('_')
            display = f'예측 구간 {overlap}일 이상 겹침 · 기준가격 변화 {float(pct):.0%} 미만'
            if cat == '1':
                display += ' · CatBoost 고위험 경보 유지'
        if key[0] == 'previous_repeat':
            display = '직전보다 위험이 낮아진 반복 알림 줄이기'
        lines.append(f'| {name} | {display} | {a.detected:g} / {a.fp:g} | {b.detected:g}/40 / {b.fp:g} | {b.lost_tab:g} |')
    lines += ['', '보조 모델은 여러 예측 점수와 그동안의 변화를 보고 기존 경보를 거를지를 학습했다. '
              '구간 단위 모형은 연속 양성일 중 높은 위험 점수가 한 번은 나오도록 학습 점수를 구성했다. '
              '두 목표의 아이디어를 현재 연구에 맞춰 적용했다. [Wolpert의 예측 결합 연구](https://doi.org/10.1016/S0893-6080(05)80023-1) · '
              '[Dietterich 등 다중 사례 학습](https://doi.org/10.1016/S0004-3702(96)00034-3)', '',
              '예측 구간 중복 규칙은 지난 알림이 포함한 5~9일 날짜와 새 알림이 포함할 날짜를 대조했다. '
              '기준가격이나 위험이 바뀌면 별도 알림으로 보냈다. [Wang과 Chen의 반복 경보 연구](https://doi.org/10.1016/j.compchemeng.2014.03.018)', '',
              '하반기 시험은 이미 분석에 사용한 자료다. 과거에 고른 조합과 하반기에서만 좋아 보인 결과를 구분한다.', '',
              '[과거 전체 비교](past_summary.csv) · [시험 전체 비교](test_summary.csv)']
    (out / 'RESULTS_KO.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    inputs = [args.data, ARCHIVE / 'oof_scores.csv', ARCHIVE / 'test_scores.csv', EXTRA / 'oof_scores.csv', EXTRA / 'test_scores.csv']
    hashes = {str(path): c.sha(path) for path in inputs}
    c.writejson(out / 'protocol.json', dict(source_sha256=hashes, script_sha256=c.sha(Path(__file__)), horizon=WINDOW,
        level=.20, gate_features={'static': STATIC, 'temporal': TEMPORAL}, gates=GATES, overlap=OVERLAPS, gate_policies=FRACTIONS,
        selection='TabPFN alerts only for candidates. Freeze on earlier forward-score quarters before accessing test scores.'))
    raw = pd.read_csv(args.data, parse_dates=[DATE])
    archived = indicators(prior.score_frame(inputs[1], inputs[3]), raw).reset_index(drop=True)
    calibration = precalculated(archived, None)
    metrics, frozen_thresholds, _ = evaluate(calibration)
    history = paired_totals(metrics)
    picks = selection(history)
    c.writejson(out / 'frozen_selection.json', picks)
    history.to_csv(out / 'past_summary.csv', index=False)
    metrics.to_csv(out / 'past_per_crop_quarter.csv', index=False)
    frozen_thresholds.to_csv(out / 'past_thresholds.csv', index=False)
    calibration[KEY + ['fold', 'tab_alarm', *GATES]].to_csv(out / 'oof_gate_scores.csv', index=False)
    holdout = indicators(prior.score_frame(inputs[2], inputs[4]), raw).reset_index(drop=True)
    test_scores = precalculated(archived, holdout)
    scores, thresholds, alerts = evaluate(calibration, test_scores)
    test = paired_totals(scores)
    ref, cat = (test[test.model.eq(name)].iloc[0] for name in ('TabPFN', 'CatBoost'))
    if (ref.n, ref.runs, ref.detected, ref.fp, cat.detected, cat.fp) != (476, 40, 36, 92, 34, 92):
        raise ValueError('The original counts did not reproduce')
    source = alerts[alerts.model.ne('CatBoost')]
    if (source.alert & ~source.tab_alert).any() or hashes != {str(path): c.sha(path) for path in inputs}:
        raise ValueError('An alert was added or archived inputs changed')
    test.to_csv(out / 'test_summary.csv', index=False)
    scores.to_csv(out / 'test_per_crop.csv', index=False)
    thresholds.to_csv(out / 'test_thresholds.csv', index=False)
    alerts.to_csv(out / 'test_alerts.csv', index=False)
    report(out, history, test, picks)
    print(pd.DataFrame(picks).to_string(), flush=True)
    print(f'Completed {len(test)} conditions on {ref.n} origins.', flush=True)


if __name__ == '__main__':
    main()
