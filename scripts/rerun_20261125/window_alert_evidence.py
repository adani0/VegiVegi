"""Compare causal risk persistence and direct forecasts of the window's maximum rise."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

import core as c
import window_episode_alerts as window
from window_horizon_confirmation import HORIZONS, WINDOW, cutoff, join_for_phase
from window_selective_warnings import paired_totals
from weekly_variant_screen import w


DATE = window.DATE
TEST_START = w.public.TEST_START
CONTROLS = {'original': '기존 TabPFN', 'repeat': '기존 반복 알림 억제'}
EVIDENCE = {
    'current': 'TabPFN 점수 기준 상향',
    'smooth': '최근 TabPFN 위험의 지수평활',
    'persist': '두 번 연속 높게 나온 위험 점수',
    'q80': '5~9일 최고 상승률의 80분위 예측',
    'q90': '5~9일 최고 상승률의 90분위 예측',
    'rise10': '5~9일 최고 상승률이 10% 이상일 가능성',
    'rise15': '5~9일 최고 상승률이 15% 이상일 가능성',
    'joint_q90': 'TabPFN과 90분위 예측의 과거 백분위 중 낮은 값',
}
VETO_PAIRS = {
    'veto_price_and_persistence': ('q90', 'persist'),
    'veto_price_and_smoothed_risk': ('q80', 'smooth'),
    'veto_rise_and_persistence': ('rise10', 'persist'),
    'veto_rise_and_smoothed_risk': ('rise15', 'smooth'),
}
VETO_LABELS = {
    'veto_price_and_persistence': '최고 상승률 90분위와 연속 위험이 함께 낮을 때만 억제',
    'veto_price_and_smoothed_risk': '최고 상승률 80분위와 평활 위험이 함께 낮을 때만 억제',
    'veto_rise_and_persistence': '10% 이상 상승 가능성과 연속 위험이 함께 낮을 때만 억제',
    'veto_rise_and_smoothed_risk': '15% 이상 상승 가능성과 평활 위험이 함께 낮을 때만 억제',
}
BASES = ('tab_alarm', 'repeat_alarm')
KEEPS = (1., .95)
PREDICTORS = ('q80', 'q90', 'rise10', 'rise15')


def evidence(raw, origins):
    by_crop = window.load_crops(raw)
    blocks = []
    for (item, fold), group in origins.groupby(['item', 'fold'], sort=True):
        panel, features = by_crop[item]
        expected_rows = len(group)
        group = group.sort_values(DATE).merge(panel[window.KEY + ['future_return']], on=window.KEY,
                                               validate='one_to_one')
        if len(group) != expected_rows:
            raise ValueError('The observed target differs from the locked comparison panel')
        first = group[DATE].min()
        train = panel[panel.future_date.lt(first)]
        valid = group[[DATE]].merge(panel, on=DATE, validate='one_to_one')
        cols = features['month2'] + ['price_vs_prior_median7', 'prior_median7_vs_prior_median14',
                                     'week_price_volatility', 'week_volume_change']
        x, z = train[cols], valid[cols]
        settings = dict(max_iter=100, max_leaf_nodes=7, min_samples_leaf=25, l2_regularization=3., random_state=c.SEED)
        for quantile in (.8, .9):
            model = HistGradientBoostingRegressor(loss='quantile', quantile=quantile, **settings)
            group[f'q{int(quantile * 100)}'] = model.fit(x, train.future_return).predict(z)
        for rise in (.1, .15):
            target = train.future_return.ge(rise)
            model = HistGradientBoostingClassifier(**settings)
            group[f'rise{int(rise * 100)}'] = (model.fit(x, target).predict_proba(z)[:, 1]
                                                if target.nunique() == 2 else float(target.mean()))
        risk = group.base_tabpfn
        group['current'] = risk
        group['smooth'] = risk.ewm(halflife=2, adjust=False).mean()
        contiguous = group.observation_index.diff().eq(1)
        group['persist'] = np.minimum(risk, risk.shift().where(contiguous, risk))
        group['evidence_training_end'] = train.future_date.max()
        blocks.append(group)
    data = pd.concat(blocks, ignore_index=True)
    if not data.evidence_training_end.lt(data[DATE]).all():
        raise ValueError('An outcome was used before it was known')
    if not np.isfinite(data[list(PREDICTORS)]).all().all():
        raise ValueError('Missing evidence score')
    return data


def scaled_joint(known, valid):
    def historical_rank(data, column):
        sample = np.sort(known[column].to_numpy())
        return (1 + np.searchsorted(sample, data[column], side='right')) / (len(sample) + 1)

    for group in (known, valid):
        group['joint_q90'] = np.minimum(historical_rank(group, 'current'), historical_rank(group, 'q90'))


def audit(model, policy, item, fold, valid, alert, original, runs):
    if (alert & ~original).any():
        raise ValueError('A filter added an alert to the locked baseline')
    hit = window.covered(alert, runs)
    original_hit = window.covered(original, runs)
    return dict(model=model, policy=policy, item=item, fold=fold, n=len(valid), detected=len(hit),
                runs=len(set(runs) - {-1}), lost_tab=len(original_hit - hit),
                tp=int((alert & (runs >= 0)).sum()), fp=int((alert & (runs < 0)).sum()))


def evaluate(past, test=None, selections=()):
    records, notices, thresholds = [], [], []
    for item, item_history in past.groupby('item'):
        history = item_history.sort_values(DATE)
        folds = sorted(history.fold.unique())[1:] if test is None else ['test']
        for fold in folds:
            start = fold if test is None else TEST_START
            known = history[history.future_date.lt(start)].copy()
            current = (history[history.fold.eq(fold)] if test is None else test[test.item.eq(item)]).sort_values(DATE).copy()
            scaled_joint(known, current)
            has_captured_episode = (known.tab_alarm & known.spike_label.eq(1)).any()
            original = current.tab_alarm.to_numpy(dtype=bool)
            runs = window.episodes(current)
            masks = [(model, 'fixed', current[column].to_numpy(dtype=bool))
                     for model, column in zip(CONTROLS, BASES, strict=True)]
            decisions = {}
            for name in EVIDENCE:
                for base in BASES:
                    for keep in KEEPS:
                        policy = f'{base}_{keep:g}'
                        limit = cutoff(known, name, base, keep) if has_captured_episode else -np.inf
                        alert = current[base].to_numpy(dtype=bool) & current[name].ge(limit).to_numpy()
                        thresholds.append(dict(item=item, fold=fold, model=name, policy=policy,
                                               threshold=limit, last_calibration_date=known.future_date.max()))
                        decisions[name, policy] = alert
                        masks.append((name, policy, alert))
            for name, (first, second) in VETO_PAIRS.items():
                for base in BASES:
                    for keep in KEEPS:
                        policy = f'{base}_{keep:g}'
                        masks.append((name, policy, decisions[first, policy] | decisions[second, policy]))
            for name, policy, alert in masks:
                records.append(audit(name, policy, item, fold, current, alert, original, runs))
                if test is not None and (name, policy) in selections:
                    notices.append(current[window.KEY].assign(model=name, policy=policy, positive_run=runs,
                                                              alert=alert, tab_alert=original))
    return pd.DataFrame(records), pd.DataFrame(thresholds), pd.concat(notices) if notices else None


def freeze(past):
    ref = past[past.model.eq('original')].iloc[0]
    picks = {}
    for rule, keep in [('same', 1.), ('keep95', .95)]:
        qualified = past[past.detected.ge(keep * ref.detected)]
        winner = qualified.sort_values(['fp', 'lost_tab', 'model', 'policy']).iloc[0]
        picks[rule] = [winner.model, winner.policy]
    return picks


def timing(flags):
    rows = []
    positives = flags[flags.positive_run.ge(0) & flags.tab_alert]
    for (model, policy, item, run), part in positives.groupby(['model', 'policy', 'item', 'positive_run']):
        first = part[DATE].min()
        candidate = part.loc[part.alert, DATE].min()
        rows.append(dict(model=model, policy=policy, item=item, run=run, original_first_alert=first,
                         candidate_first_alert=candidate, later_by_days=(candidate - first).days))
    return pd.DataFrame(rows)


@threadpool_limits.wrap(limits=2)
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    prev = c.ROOT / 'model_results/window_selective_warnings_v02'
    inputs = [args.data, *(WINDOW / f'{phase}_scores.csv' for phase in ('oof', 'test')),
              *(HORIZONS / f'horizon_{phase}_predictions.csv' for phase in ('oof', 'test')),
              prev / 'oof_gate_scores.csv', prev / 'test_alerts.csv']
    hashes = {str(path): c.sha(path) for path in inputs}
    c.writejson(out / 'protocol.json', dict(inputs=hashes, code=c.sha(Path(__file__)), fixed_window=(5, 9),
        target=.20, candidates=EVIDENCE, veto_pairs=VETO_PAIRS, bases=BASES, retention=KEEPS,
        selection='History only. Minimize OOF false notices subject to all or at least 95% of the original episodes.'))
    past = evidence(args.data, join_for_phase(prev, False))
    history, old_cutoffs, _ = evaluate(past)
    earlier = paired_totals(history)
    picks = freeze(earlier)
    c.writejson(out / 'frozen_selection.json', picks)
    history.to_csv(out / 'past_per_crop_quarter.csv', index=False)
    earlier.to_csv(out / 'past_summary.csv', index=False)
    old_cutoffs.to_csv(out / 'past_thresholds.csv', index=False)

    future = evidence(args.data, join_for_phase(prev, True))
    logged = {*(tuple(key) for key in picks.values()), *((name, 'fixed') for name in CONTROLS)}
    test, test_cutoffs, flags = evaluate(past, future, logged)
    final = paired_totals(test)
    index = final.set_index(['model', 'policy'])
    observed = index.loc[('original', 'fixed'), ['n', 'runs', 'detected', 'fp']].tolist()
    repeat = index.loc[('repeat', 'fixed'), ['detected', 'fp']].tolist()
    if observed != [476, 40, 36, 92] or repeat != [36, 78] or not final.n.eq(476).all():
        raise ValueError('The locked results do not match the original sample and baselines')
    if hashes != {str(path): c.sha(path) for path in inputs}:
        raise ValueError('An input changed while this experiment was running')
    test.to_csv(out / 'test_per_crop.csv', index=False)
    final.to_csv(out / 'test_summary.csv', index=False)
    test_cutoffs.to_csv(out / 'test_thresholds.csv', index=False)
    flags.to_csv(out / 'test_selected_alerts.csv', index=False)
    timing(flags).to_csv(out / 'test_selected_episode_timing.csv', index=False)
    report = ['# 5~9일 급등 경보의 가격 근거 및 위험 지속성 확인', '',
              '같은 476개 예측일에서 5~9달력일 사이의 20% 급등을 평가했다. 네 과거 검증 분기에서 후보를 고정했다. '
              '양성일을 묶은 급등 구간의 탐지 여부와 음성일에 보낸 경보 수를 계산했다. 시험은 이전에 확인한 2026년 하반기 자료다.', '',
              '| 선택 | 방법 | 과거 탐지 / 오경보 | 시험 탐지 / 오경보 |', '| --- | --- | ---: | ---: |']
    names = CONTROLS | EVIDENCE | VETO_LABELS
    for meaning, (model, policy) in [('기준', ('original', 'fixed')), ('이전 방식', ('repeat', 'fixed')),
                                     ('같은 구간 유지', picks['same']), ('과거 95% 유지', picks['keep95'])]:
        a, b = earlier.set_index(['model', 'policy']).loc[(model, policy)], index.loc[(model, policy)]
        report.append(f'| {meaning} | {names[model]} ({policy}) | {a.detected} / {a.fp} | {b.detected}/40 / {b.fp} |')
    report += ['', '최고 상승률의 분위와 10%·15% 초과 점수는 경보에 사용할 보조 근거였다. 평가 대상은 계속 20% 급등이다. '
               '지수평활과 두 거래 관측의 위험은 예측일까지 나온 점수만 이용했다. 경보 최초 시점이 얼마나 밀렸는지도 기록했다.', '',
               '[과거 전체 결과](past_summary.csv) · [시험 전체 결과](test_summary.csv) · '
               '[선택한 방식의 첫 경보 날짜](test_selected_episode_timing.csv)', '',
               '[Koenker와 Bassett의 분위회귀](https://doi.org/10.2307/1913643) · '
               '[Roberts의 지수 가중 이동평균](https://www.stat.cmu.edu/technometrics/59-69/VOL-01-03/v0103239.pdf)']
    (out / 'RESULTS_KO.md').write_text('\n'.join(report) + '\n', encoding='utf-8')
    print('\n'.join(report), flush=True)


if __name__ == '__main__':
    main()
