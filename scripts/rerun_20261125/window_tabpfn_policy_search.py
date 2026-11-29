"""TabPFN-centred alert decisions with the previous TabPFN and CatBoost as locked references."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit

import core as c
import window_episode_alerts as old
from alert_policy_audit_20261126 import calibrate, threshold as alert_threshold
from calibrated_blend_followup import positive_stack


SOURCE = c.ROOT / 'model_results/window_episode_alerts_v01'
DATE, KEY = old.DATE, old.KEY
TAB, CAT = 'base_tabpfn', 'week_catboost'
RTAB, RCAT = 'TabPFN_reference', 'CatBoost_reference'
RULES = {
    'f1_pause1': ('f1', 1, 0), 'count_pause1': ('count', 1, 0), 'count_pause2': ('count', 2, 0),
    'count_rescue2': ('count', 2, .95), 'exact_pause1': ('exact', 1, 0),
    'exact_rescue2': ('exact', 2, .95), 'coverage95_pause2': ('coverage95', 2, 0),
    'fp80_pause1': ('budget', 1, 0), 'fp80_pause2': ('budget', 2, 0),
    'count_deadband': ('count', 0, .95), 'exact_deadband': ('exact', 0, .95),
    'count_confirm2': ('count', 1, .95), 'blocked_fp80_pause1': ('block_budget', 1, 0),
}
STATES = {'count_deadband': 'deadband', 'exact_deadband': 'deadband', 'count_confirm2': 'confirm'}
FILTERS = {f'TabPFN_decline_{days}_{int(100*ratio)}': (days, ratio)
           for days in (2, 3) for ratio in (.60, .75, .90, 1.0)}
REFERENCES = {RTAB: TAB, RCAT: CAT}
NAMES = {TAB: '기존 TabPFN', CAT: '전주 지표 CatBoost', 'tab_full_week': '전주 지표 TabPFN',
         'tab_relative_week': '상대 가격·전주 지표 TabPFN', 'tab_calendar4': '내부 예측 4개를 평균한 TabPFN',
         'cat_relative_week': '상대 가격·전주 지표 CatBoost',
         'equal': 'TabPFN·CatBoost 동일 비중', 'rank_mean': 'TabPFN·CatBoost 백분위 평균',
         'rank_min': '두 모델이 함께 높게 본 점수', 'stack': '과거 검증으로 가중한 TabPFN·CatBoost',
         'tab_portfolio': 'TabPFN 변형 4종 평균', 'portfolio_cat': 'TabPFN 평균 + CatBoost',
         RTAB: '기존 TabPFN', RCAT: '기존 전주 CatBoost'}
RULE_NAMES = {'fixed': '기존 경보', 'f1_pause1': 'F1 · 한 거래일 쉬기', 'count_pause1': '탐지 수 · 한 거래일 쉬기',
              'count_pause2': '탐지 수 · 두 거래일 쉬기', 'count_rescue2': '탐지 수 · 높은 점수 재경보',
              'exact_pause1': '같은 구간 · 한 거래일 쉬기', 'exact_rescue2': '같은 구간 · 높은 점수 재경보',
              'coverage95_pause2': '탐지 95% · 두 거래일 쉬기', 'fp80_pause1': '과거 오경보 제한 · 한 거래일 쉬기',
              'fp80_pause2': '과거 오경보 제한 · 두 거래일 쉬기', 'count_deadband': '탐지 수 · 경보 해제 기준 분리',
              'exact_deadband': '같은 구간 · 경보 해제 기준 분리', 'count_confirm2': '두 거래일 연속 확인 · 고위험 즉시 경보',
              'blocked_fp80_pause1': '분기별 오경보 제한', 'filter': '위험 점수가 떨어진 반복 경보 줄이기'}


def score_frame(path, extra):
    data = pd.read_csv(path, parse_dates=[DATE, 'future_date'], float_precision='round_trip')
    if extra is not None:
        ext = pd.read_csv(extra, parse_dates=[DATE, 'future_date'], float_precision='round_trip')
        data = data.merge(ext, on=KEY + ['fold'], validate='one_to_one')
        if len(data) != len(ext):
            raise ValueError('Unmatched new scores')
    return data


def combine(known, valid):
    names = [TAB, CAT]
    combinations = ['equal', 'rank_mean', 'rank_min', 'stack']
    if 'tab_full_week' in known:
        names += ['tab_full_week', 'tab_relative_week', 'tab_calendar4', 'cat_relative_week']
        combinations += ['tab_portfolio', 'portfolio_cat']
    x, z = known.copy(), valid.copy()
    tx, tz = [], []
    for model in (TAB, CAT):
        sample = np.sort(x[model].to_numpy())

        def percentile(values):
            lo = np.searchsorted(sample, values, 'left')
            hi = np.searchsorted(sample, values, 'right')
            return (1 + (lo + hi) / 2) / (len(sample) + 2)

        tx.append(percentile(x[model]))
        tz.append(percentile(z[model]))
    lx = logit(x[[TAB, CAT]].to_numpy().clip(1e-6, 1 - 1e-6))
    lz = logit(z[[TAB, CAT]].to_numpy().clip(1e-6, 1 - 1e-6))
    for part, ranks, logits in [(x, np.array(tx), lx), (z, np.array(tz), lz)]:
        part['equal'] = part[[TAB, CAT]].mean(axis=1)
        part['rank_mean'] = ranks.mean(axis=0)
        part['rank_min'] = ranks.min(axis=0)
        part['stack'] = positive_stack(lx, logits, x.spike_label) if x.spike_label.nunique() == 2 else part['equal']
        if 'tab_full_week' in part:
            part['tab_portfolio'] = part[[TAB, 'tab_full_week', 'tab_relative_week', 'tab_calendar4']].mean(axis=1)
            part['portfolio_cat'] = expit(logit(part[['tab_portfolio', CAT]].to_numpy().clip(1e-6, 1 - 1e-6)).mean(axis=1))
    return x, z, names + combinations


def original_alerts(cal, part, model):
    runs = old.episodes(cal)
    hgb_cut = old.threshold(cal, *old.REFERENCE, runs, 0)
    hgb_runs = old.covered(old.notifications(cal, 'base_hgb', hgb_cut, 0)[0], runs)
    cut = old.threshold(cal, model, 'keep_all_pause1', runs, len(hgb_runs))
    return old.notifications(part, model, cut, 1)[0]


def mask(frame, name, cuts, pause, override, state='pause'):
    risk = frame[name].to_numpy()
    cut = np.atleast_1d(cuts)
    keep = risk[None, :] >= cut[:, None]
    position, block = frame.observation_index.to_numpy(), frame.fold.to_numpy()
    if state == 'deadband':
        active = np.zeros(len(keep), dtype=bool)
        last = np.full(len(keep), -10000)
        for idx, value in enumerate(position):
            if idx == 0 or block[idx] != block[idx - 1]:
                active.fill(False)
                last.fill(-10000)
            active &= risk[idx] >= .75 * cut
            keep[:, idx] &= ~active | ((risk[idx] >= override) & (value - last > 2))
            last[keep[:, idx]] = value
            active |= keep[:, idx]
        return keep
    if state == 'confirm':
        consecutive = np.r_[False, (np.diff(position) == 1) & (block[1:] == block[:-1])]
        earlier = np.column_stack((np.zeros(len(keep), dtype=bool), keep[:, :-1]))
        keep &= (earlier & consecutive) | (risk >= override)
    if pause:
        last = np.full(len(keep), -10000)
        for idx, value in enumerate(position):
            if idx == 0 or block[idx] != block[idx - 1]:
                last.fill(-10000)
            if risk[idx] < override:
                keep[:, idx] &= value - last > pause
            last[keep[:, idx]] = value
    return keep


def tuned_threshold(history, name, policy, groups, reference):
    loss, pause, high = RULES[policy]
    override = np.quantile(history[name], high) if high else np.inf
    if loss == 'f1':
        cut = alert_threshold(calibrate(history.assign(score=history[name]), 'F1'))
        return cut, override
    if not (groups >= 0).any():
        return np.inf, override
    limits = np.r_[np.unique(history[name]), np.inf]
    alerts = mask(history, name, limits, pause, override, STATES.get(policy, 'pause'))
    group_names = np.unique(groups[groups >= 0])
    found = np.column_stack([alerts[:, groups == key].any(axis=1) for key in group_names])
    count = found.sum(axis=1)
    overlap = found[:, np.isin(group_names, list(old.covered(reference, groups)))].sum(axis=1)
    false = alerts[:, groups < 0].sum(axis=1)
    notifications = alerts.sum(axis=1)
    target = len(old.covered(reference, groups))
    if loss in ('budget', 'block_budget'):
        feasible = false <= .8 * (reference & (groups < 0)).sum()
        if loss == 'block_budget':
            for fold in history.fold.unique():
                negative = history.fold.eq(fold).to_numpy() & (groups < 0)
                feasible &= alerts[:, negative].sum(axis=1) <= .8 * (reference & negative).sum()
        eligible = np.flatnonzero(feasible)
        k = eligible[np.lexsort((-limits[eligible], false[eligible], -overlap[eligible], -count[eligible]))[0]]
    else:
        criterion = overlap if loss == 'exact' else count
        minimum = int(np.ceil(target * (.95 if loss == 'coverage95' else 1.)))
        eligible = np.flatnonzero(criterion >= minimum)
        if not len(eligible):
            eligible = np.flatnonzero(criterion == criterion.max())
        k = eligible[np.lexsort((-limits[eligible], notifications[eligible], -overlap[eligible], false[eligible]))[0]]
    return float(limits[k]), float(override)


def suppress_repeats(frame, reference, length, ratio):
    risk = frame[TAB].to_numpy()
    positions = frame.observation_index.to_numpy()
    alerts = np.zeros(len(frame), dtype=bool)
    last, previous = -10000, 0.
    for idx in np.flatnonzero(reference):
        if positions[idx] - last <= length and risk[idx] < previous * ratio:
            continue
        alerts[idx], last, previous = True, positions[idx], risk[idx]
    return alerts


def evaluate(past, test=None):
    rows, notices, parameters = [], [], []
    for item, history in past.groupby('item'):
        history = history.sort_values(DATE)
        for fold in (['test'] if test is not None else sorted(history.fold.unique())[1:]):
            cal = history if test is not None else history[history.future_date.lt(fold)]
            valid = history[history.fold.eq(fold)] if test is None else test[test.item.eq(item)].sort_values(DATE)
            tab_known = original_alerts(cal, cal, TAB)
            tab = original_alerts(cal, valid, TAB)
            cat = original_alerts(cal, valid, CAT)
            train_runs, groups = old.episodes(cal), old.episodes(valid)
            tab_runs = old.covered(tab, groups)
            pairs = [(RTAB, 'fixed', tab), (RCAT, 'fixed', cat)]
            x, z, models = combine(cal, valid)
            for model in models:
                for policy, (_, pause, _) in RULES.items():
                    cut, high = tuned_threshold(x, model, policy, train_runs, tab_known)
                    pairs.append((model, policy, mask(z, model, cut, pause, high, STATES.get(policy, 'pause'))[0]))
                    parameters.append(dict(item=item, fold=fold, model=model, policy=policy, threshold=cut, override=high))
            for key, (length, ratio) in FILTERS.items():
                pairs.append((key, 'filter', suppress_repeats(valid, tab, length, ratio)))
            for model, policy, alerts in pairs:
                hit = old.covered(alerts, groups)
                rows.append(dict(item=item, fold=fold, model=model, policy=policy,
                    detected=len(hit), runs=len(set(groups) - {-1}), lost_tab=len(tab_runs - hit),
                    new_vs_tab=len(hit - tab_runs), tp=int((alerts & (groups >= 0)).sum()), fp=int((alerts & (groups < 0)).sum()), n=len(valid)))
                if test is not None:
                    notices.append(valid[KEY].assign(positive_run=groups, model=model, policy=policy, alert=alerts, tab_alert=tab))
    return pd.DataFrame(rows), pd.DataFrame(parameters), pd.concat(notices, ignore_index=True) if notices else None


def summary(table):
    return table.groupby(['model', 'policy'], as_index=False)[['detected', 'runs', 'lost_tab', 'new_vs_tab', 'tp', 'fp', 'n']].sum()


def select(history):
    ref = history[history.model.eq(RTAB)].iloc[0]
    options = history[history.fp.lt(ref.fp)]
    tab_focus = options[~options.model.isin([CAT, 'cat_relative_week', RCAT])]
    result = {}
    tab_only = tab_focus[tab_focus.model.isin([TAB, 'tab_full_week', 'tab_relative_week', 'tab_calendar4',
                                             'tab_portfolio', *FILTERS])]
    cat_only = options[options.model.isin([CAT, 'cat_relative_week', RCAT])]
    for key, scope, keep, fallback in [
            ('count', tab_focus, tab_focus.detected.ge(ref.detected), RTAB),
            ('same', tab_focus, tab_focus.lost_tab.eq(0), RTAB),
            ('count95', tab_focus, tab_focus.detected.ge(.95 * ref.detected), RTAB),
            ('tab_only_count', tab_only, tab_only.detected.ge(ref.detected), RTAB),
            ('cat_count', cat_only, cat_only.detected.ge(ref.detected), RCAT),
            ('cat_count95', cat_only, cat_only.detected.ge(.95 * ref.detected), RCAT)]:
        feasible = scope[keep].sort_values(['fp', 'detected', 'lost_tab', 'model', 'policy'],
                                          ascending=[True, False, True, True, True])
        pair = [fallback, 'fixed'] if feasible.empty else feasible.iloc[0][['model', 'policy']].tolist()
        result[key] = dict(pair=pair, eligible=len(feasible))
    return result


def report(out, past, case, picks, has_extra):
    h = past.set_index(['model', 'policy'])
    t = case.set_index(['model', 'policy'])
    lines = ['# TabPFN과 CatBoost의 5~9일 급등 경보', '',
             '예측 기준일보다 20% 이상 높은 가격이 5~9달력일 안에 한 번이라도 관측되는 사건을 사용했다. '
             '이전과 같은 476개 예측 기준일과 40개 연속 양성 구간이다. 2026년 하반기는 이미 확인한 시험 기간이다.', '',
             '| 구분 | 모델과 경보 | 과거 탐지 / 오경보 | 시험 탐지 / 오경보 | 기존 TabPFN이 잡았으나 놓친 구간 |',
             '| --- | --- | ---: | ---: | ---: |']
    for heading, pair in [('기존 TabPFN', (RTAB, 'fixed')), ('기존 CatBoost', (RCAT, 'fixed')),
                          ('같은 총 수 유지', tuple(picks['count']['pair'])), ('같은 구간 유지', tuple(picks['same']['pair'])),
                          ('총 95% 이상 유지', tuple(picks['count95']['pair'])),
                          ('TabPFN만 쓰고 탐지 수 유지', tuple(picks['tab_only_count']['pair'])),
                          ('CatBoost만 쓰고 탐지 수 유지', tuple(picks['cat_count']['pair'])),
                          ('CatBoost만 쓰고 탐지 수 95% 유지', tuple(picks['cat_count95']['pair']))]:
        a, b = h.loc[pair], t.loc[pair]
        name = NAMES.get(pair[0], '기존 TabPFN')
        rule = RULE_NAMES[pair[1]]
        if pair[0] in FILTERS:
            days, ratio = FILTERS[pair[0]]
            rule += f' · {days}거래일 이내, 직전 점수의 {ratio:.0%} 미만'
        lines.append(f'| {heading} | {name} · {rule} | {a.detected} / {a.fp} | '
                     f'{b.detected} / {b.fp} | {b.lost_tab} |')
    lines += ['', '새 조합은 과거 다섯 분기에서 기존 TabPFN보다 오경보가 적은 조건만 비교했다. 해당 탐지 목표를 충족한 조합이 없으면 비교군의 기존 방식으로 돌아갔다. '
              '총 탐지 수와 기존에 맞힌 개별 구간의 유지는 각각 계산했다.', '',
              '## 적용한 연구 아이디어', '',
              ('- 입력과 전처리를 달리한 TabPFN의 예측을 평균했다. ' if has_extra else '- 기존 TabPFN 점수를 사용했다. ') +
              'CatBoost와의 고정 결합 및 과거 가중 결합을 비교했다. '
              '[Hollmann 등 TabPFN 원논문](https://www.nature.com/articles/s41586-024-08328-6)',
              '- 연속 양성 기준일의 탐지 수를 최적화하고, 반복 경보를 막되 점수가 충분히 높으면 다시 경보하는 방식도 적용했다. '
              '구간 단위 평가의 아이디어를 적용한 것으로, 논문과 다른 평가지표와 표적을 사용했다. [Tatbul 등 구간 평가](https://proceedings.neurips.cc/paper_files/paper/2018/hash/8f468c873a32bb0619eaeb2050ba45d1-Abstract.html)',
              '- 두 모델이 모두 높게 보는 날만 높은 순위를 부여하는 점수와, 과거 오경보의 80% 이내에서 구간 탐지를 최대화하는 규칙을 비교했다. '
              '중첩된 시계열 자료에서 미래 위험이 보장된다고 가정하지 않았다. [El-Yaniv·Wiener의 선택적 분류](https://jmlr.org/papers/v11/el-yaniv10a.html) · '
              '[Tong 등의 오경보 제약](https://doi.org/10.1126/sciadv.aao1659)',
              '- 경보를 시작하는 점수와 끝내는 점수를 다르게 두는 방법, 연속 두 관측에서 기준을 확인하는 방법을 적용했다. '
              '점수가 과거 상위 5%일 때는 즉시 다시 경보할 수 있게 했다. [경보 해제 기준과 지연 연구](https://www.sciencedirect.com/science/article/pii/S0959152411001296)', '',
              '[전체 과거 비교](past_summary.csv) · [전체 시험 비교](test_summary.csv)']
    (out / 'RESULTS_KO.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--extra', type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    extra_past = args.extra / 'oof_scores.csv' if args.extra else None
    extra_test = args.extra / 'test_scores.csv' if args.extra else None
    files = [SOURCE / 'oof_scores.csv', SOURCE / 'test_scores.csv'] + ([extra_past, extra_test] if args.extra else [])
    hashes = {str(path): c.sha(path) for path in files}
    c.writejson(args.out / 'protocol.json', dict(input_sha256=hashes, script_sha256=c.sha(Path(__file__)),
        target='any close +20% on calendar days 5–9', rules=RULES, filters=FILTERS, state_rules=STATES,
        selection='TabPFN-centered candidates; preserve historic count or the same groups, minimize historical false alerts.'))
    past = score_frame(files[0], extra_past)
    a, params, _ = evaluate(past)
    prior = summary(a)
    frozen = select(prior)
    c.writejson(args.out / 'frozen_selection.json', frozen)
    prior.to_csv(args.out / 'past_summary.csv', index=False)
    a.to_csv(args.out / 'past_per_crop_quarter.csv', index=False)
    params.to_csv(args.out / 'past_thresholds.csv', index=False)
    final = score_frame(files[1], extra_test)
    b, params, alerts = evaluate(past, final)
    trial = summary(b)
    tab, cat = (trial[trial.model.eq(name)].iloc[0] for name in (RTAB, RCAT))
    if (tab.n, tab.detected, tab.fp, cat.detected, cat.fp) != (476, 36, 92, 34, 92):
        raise ValueError('Prior TabPFN or CatBoost results did not reproduce')
    if hashes != {str(path): c.sha(path) for path in files}:
        raise ValueError('A source changed during evaluation')
    b.to_csv(args.out / 'test_per_crop.csv', index=False)
    trial.to_csv(args.out / 'test_summary.csv', index=False)
    params.to_csv(args.out / 'test_thresholds.csv', index=False)
    alerts.to_csv(args.out / 'test_alerts.csv', index=False)
    report(args.out, prior, trial, frozen, args.extra is not None)
    print(pd.DataFrame(frozen).to_string(), flush=True)
    print(f'Evaluated {len(trial)} model/rule configurations.', flush=True)


if __name__ == '__main__':
    main()
