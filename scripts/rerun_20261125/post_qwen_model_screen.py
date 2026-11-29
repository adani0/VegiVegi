"""Compare a predeclared set of additional event models on the archived national panel."""

import argparse
import hashlib
import json
from pathlib import Path

import core as c
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from scipy.special import ndtr
from threadpoolctl import threadpool_limits


SOURCE = c.ROOT / 'model_results/rerun_20261125_v01'
EXAMPLES = c.ROOT / 'model_results/qwen_levy_grpo_data_v01/examples.json'
DATE = '경매일자'
PRICE = '가격_원kg'
KEY = ['item', DATE, 'future_date', 'spike_label']
RELATIVE = ['price_return_1', 'price_return_3', 'price_return_7', 'price_return_14', 'price_vs_mean_7',
            'seasonal_deviation', 'dow_sin', 'dow_cos', 'year_sin', 'year_cos', 'holiday',
            'day_after_holiday', 'day_before_holiday']
ANALOG = ['price_return_1', 'price_return_3', 'price_return_7', 'price_return_14', 'price_vs_mean_7',
          'seasonal_deviation', 'year_sin', 'year_cos']
CUTS = np.array([-.1, 0., .1, .2, .3])
SPECS = {
    'logistic_baseline': ('logistic', 'price_only'),
    'tabpfn_combined_archived': ('archive', 'combined'),
    'episode_logistic': ('episode', 'price_only'),
    'ordinal_price_calendar': ('ordinal', 'price_only'),
    'ordinal_relative': ('ordinal', 'relative'),
    'seasonal_analog': ('analog', 'analog'),
    'scaled_return_distribution': ('distribution', 'relative'),
}
LABELS = {
    'logistic_baseline': '가격·달력 로지스틱', 'tabpfn_combined_archived': 'TabPFN 통합 입력',
    'episode_logistic': '연속 급등 구간 가중 로지스틱', 'ordinal_price_calendar': '다중 기준 순서형 · 가격과 달력',
    'ordinal_relative': '다중 기준 순서형 · 상대 변화', 'seasonal_analog': '계절·가격 흐름 유사 사례',
    'scaled_return_distribution': '변동성으로 표준화한 가격 변화 분포',
}


def load_inputs():
    panel = pd.read_csv(SOURCE / 'national_ifs.csv', parse_dates=[DATE, 'future_date']).sort_values(['item', DATE])
    groups = json.loads((SOURCE / 'groups.json').read_text(encoding='utf-8'))
    tasks = pd.DataFrame(json.loads(EXAMPLES.read_text(encoding='utf-8')))
    for col in [DATE, 'future_date']:
        tasks[col] = pd.to_datetime(tasks['date' if col == DATE else 'target_date'])
    tasks = tasks.rename(columns={'actual': 'spike_label'})
    usable = panel[panel.spike_label.notna()]
    evaluation = usable[usable[DATE].ge('2026-01-01')]
    qwen_test = tasks[tasks.split.eq('test')]
    match(evaluation, qwen_test)
    if evaluation.groupby('item').size().to_dict() != dict.fromkeys(c.ITEMS, 148):
        raise ValueError('Expected 148 test origins per crop')
    if not set(RELATIVE + ANALOG + ['price_std_7', 'observation_index']) <= set(panel):
        raise ValueError('Required input features are missing')
    return usable, groups


def match(expected, observed):
    pd.testing.assert_frame_equal(expected[KEY].sort_values(KEY).reset_index(drop=True),
                                  observed[KEY].sort_values(KEY).reset_index(drop=True), check_dtype=False)


def lookup_tabpfn(groups, panel):
    hashes = {}
    for item in c.ITEMS:
        crop = panel[panel.item.eq(item)]
        cols = [x for x in groups[item]['combined'] if x.startswith('ifs_')]
        hashes[item] = hashlib.sha256(crop[cols].to_numpy(dtype=float).tobytes()).hexdigest()
    matches = {}
    for file in sorted((SOURCE / 'experiments_v2').glob('*/metrics.json')):
        meta = json.loads(file.read_text(encoding='utf-8'))
        if (meta.get('model'), meta.get('tag'), meta.get('variant'), meta.get('h'), meta.get('tau'), meta.get('scope')) != (
                'TabPFN', 'combined', 0, 7, .2, 'national'):
            continue
        if meta.get('ifs_input_sha256') == hashes[meta['item']]:
            if meta['item'] in matches:
                raise ValueError(f'Ambiguous final-input TabPFN artifact for {meta["item"]}')
            matches[meta['item']] = file.parent
    if set(matches) != set(c.ITEMS):
        raise ValueError(f'Final-input TabPFN archived run missing for {set(c.ITEMS) - set(matches)}')
    return matches


def returns(frame):
    return frame.future_price.to_numpy() / frame[PRICE].to_numpy() - 1.


def fit_score(method, train, valid, cols):
    y = train.spike_label.to_numpy(dtype=int)
    if len(np.unique(y)) < 2:
        return np.full(len(valid), y.mean())
    if method == 'logistic':
        return c.predict(train, valid, cols, 'LogisticRegression')
    normalize = make_pipeline(SimpleImputer(strategy='median', add_indicator=True), StandardScaler())
    x = normalize.fit_transform(train[cols])
    z = normalize.transform(valid[cols])
    if method == 'episode':
        groups = np.cumsum(np.r_[True, (y[1:] != y[:-1]) | (np.diff(train.observation_index) != 1)])
        weights = np.where(y == 1, 1 / np.sqrt(np.bincount(groups)[groups]), 1.)
        for value in (0, 1):
            mask = y == value
            weights[mask] *= len(y) / (2 * weights[mask].sum())
        return LogisticRegression(C=1., max_iter=2000).fit(x, y, sample_weight=weights).predict_proba(z)[:, 1]
    if method == 'ordinal':
        outcome = (returns(train)[:, None] >= CUTS).astype(int)
        outcome[:, 3] = y
        stacked = np.column_stack((np.repeat(x, len(CUTS), axis=0), np.tile(np.eye(len(CUTS)), (len(x), 1))))
        target = np.column_stack((z, np.tile(np.eye(len(CUTS))[3], (len(z), 1))))
        weights = np.full(outcome.size, 1 / len(CUTS))
        return LogisticRegression(C=.2, max_iter=2000).fit(stacked, outcome.ravel(), sample_weight=weights).predict_proba(target)[:, 1]
    if method == 'analog':
        distance = ((z[:, None, :] - x[None, :, :]) ** 2).sum(axis=2)
        k = min(30, len(train))
        indices = np.argsort(distance, axis=1, kind='stable')[:, :k]
        nearest = np.take_along_axis(distance, indices, axis=1)
        weights = np.exp(-nearest / np.maximum(nearest[:, [-1]], 1e-12))
        return ((weights * y[indices]).sum(axis=1) + 3 * y.mean()) / (weights.sum(axis=1) + 3)
    if method == 'distribution':
        def scale(frame):
            return np.nan_to_num(np.clip(frame.price_std_7.to_numpy() / frame[PRICE].to_numpy(), .025, .5), nan=.05)

        normalized = returns(train) / scale(train)
        model = Ridge(alpha=20.).fit(x, normalized)
        residual = normalized - model.predict(x)
        sigma = max(float(residual.std()), .1)
        return ndtr((model.predict(z) - .2 / scale(valid)) / sigma)
    raise ValueError(method)


def evaluation_splits(crop):
    for fold, train, valid in c.slices(crop):
        yield fold, train, valid
    yield 'test', crop[crop.future_date.le('2025-12-31')], crop[crop[DATE].ge('2026-01-01')]


def archived_scores(folder, item, fold, valid):
    file = folder / ('test.csv' if fold == 'test' else 'oof.csv')
    stored = pd.read_csv(file, parse_dates=[DATE, 'future_date'])
    if fold != 'test':
        stored = stored[stored.fold_start.astype(str).str[:10].eq(fold)]
    stored['item'] = item
    match(valid, stored)
    return valid[KEY].merge(stored[KEY + ['score']], on=KEY, validate='one_to_one').score.to_numpy()


def run_candidate(model, panel, groups, archive, phase):
    method, bundle = SPECS[model]
    outputs = []
    for item in c.ITEMS:
        cols = {'relative': RELATIVE, 'analog': ANALOG, **groups[item]}[bundle]
        crop = panel[panel.item.eq(item)]
        for fold, train, valid in evaluation_splits(crop):
            if (fold == 'test') != (phase == 'test'):
                continue
            if train.future_date.max() >= valid[DATE].min():
                raise ValueError(f'Training labels overlap {item}, {fold}')
            score = (archived_scores(archive[item], item, fold, valid) if method == 'archive'
                     else fit_score(method, train, valid, cols))
            if not np.isfinite(score).all() or ((score < 0) | (score > 1)).any():
                raise ValueError(f'Invalid scores for {model}, {item}, {fold}')
            outputs.append(valid[KEY].assign(model=model, fold=fold, score=score, train_n=len(train),
                                             train_max_target=train.future_date.max()))
    return pd.concat(outputs, ignore_index=True)


def past_ranking(predictions):
    rows = [dict(model=model, item=item, oof_ap=average_precision_score(part.spike_label, part.score))
            for (model, item), part in predictions.groupby(['model', 'item'])]
    return (pd.DataFrame(rows).groupby('model', as_index=False).oof_ap.mean()
            .sort_values(['oof_ap', 'model'], ascending=[False, True]))


def metrics(predictions):
    reports = []
    for (model, item), part in predictions.groupby(['model', 'item']):
        oof = part[part.fold.ne('test')]
        test = part[part.fold.eq('test')]
        threshold = c.threshold(oof.spike_label, oof.score)
        reports.append(dict(model=model, item=item, oof_n=len(oof), oof_ap=average_precision_score(oof.spike_label, oof.score),
                            threshold=threshold, **c.metrics(test.spike_label, test.score, threshold)))
    return pd.DataFrame(reports)


def selection_stability(predictions):
    oof = predictions[predictions.fold.ne('test')]
    rows = []
    for fold in sorted(oof.fold.unique())[2:]:
        before = oof[oof.future_date.lt(fold)]
        recent = oof[oof.fold.eq(fold)]

        def macro_ap(frame):
            values = [dict(model=model, ap=average_precision_score(part.spike_label, part.score))
                      for (model, _), part in frame.groupby(['model', 'item']) if part.spike_label.sum()]
            return pd.DataFrame(values).groupby('model').ap.mean().sort_values(ascending=False, kind='stable')

        winner = macro_ap(before).index[0]
        next_ap = macro_ap(recent)
        rows.append(dict(fold=fold, selected=winner, selected_ap=next_ap[winner],
                         baseline_ap=next_ap['logistic_baseline'], eligible_items=int(recent.groupby('item').spike_label.sum().gt(0).sum())))
    return pd.DataFrame(rows)


def qwen_comparison(path, predictions, selected):
    qwen = pd.read_csv(path, encoding='utf-8-sig').rename(columns={'date': DATE, 'actual': 'spike_label'})
    qwen[DATE] = pd.to_datetime(qwen[DATE])
    qwen = qwen[qwen.split.eq('test')]
    test = predictions[predictions.fold.eq('test')]
    keys = ['item', DATE, 'spike_label']
    names = list(dict.fromkeys(['logistic_baseline', 'tabpfn_combined_archived', selected]))
    for model in names:
        subset = test[test.model.eq(model)]
        qwen = qwen.merge(subset[keys + ['score']].rename(columns={'score': model}), on=keys, validate='one_to_one')
    if len(qwen) != 592:
        raise ValueError('Qwen and numerical models did not match all 592 origins')
    names += ['base', 'teacher_grpo', 'format_grpo', 'outcome_grpo']
    common = qwen.dropna(subset=names)
    rows = [dict(model=model, item=item, common_n=len(part), positives=int(part.spike_label.sum()),
                 ap=average_precision_score(part.spike_label, part[model]) if part.spike_label.sum() else np.nan)
            for item, part in common.groupby('item') for model in names]
    return pd.DataFrame(rows, columns=['model', 'item', 'common_n', 'positives', 'ap'])


def paired_test_ap(predictions, winner):
    test = predictions[predictions.fold.eq('test')]
    names = list(dict.fromkeys(['logistic_baseline', 'tabpfn_combined_archived', winner]))
    columns = ['candidate', 'reference', 'macro_delta', 'lo', 'hi', 'retained_draws']
    pairs = [('tabpfn_combined_archived', 'logistic_baseline')]
    if winner not in names[:2]:
        pairs.extend((winner, reference) for reference in names[:2])
    frame = test[test.model.isin(names)].pivot(index=[DATE, 'item', 'spike_label'], columns='model', values='score').reset_index()
    dates = pd.Index(frame[DATE].unique()).sort_values()
    matrices = [frame[frame.item.eq(item)].set_index(DATE).reindex(dates) for item in c.ITEMS]
    rng = np.random.default_rng(c.SEED)
    starts = rng.integers(len(dates), size=(1000, (len(dates) + 13) // 14))
    blocks = ((starts[:, :, None] + np.arange(14)) % len(dates)).reshape(1000, -1)[:, :len(dates)]
    labels = [part.spike_label.to_numpy() for part in matrices]
    scores = {name: [part[name].to_numpy() for part in matrices] for name in names}

    def crop_sample(sample, y):
        return sample[np.isfinite(y[sample])]

    def ap(name, sample):
        return np.mean([average_precision_score(y[indices], s[indices])
                        for y, s, indices in zip(labels, scores[name], sample, strict=True)])

    samples = []
    for sample in blocks:
        present = [crop_sample(sample, y) for y in labels]
        if all(y[indices].any() for y, indices in zip(labels, present, strict=True)):
            samples.append(present)
    all_rows = [crop_sample(np.arange(len(dates)), y) for y in labels]
    rows = []
    for left, right in pairs:
        diff = [ap(left, sample) - ap(right, sample) for sample in samples]
        lo, hi = np.quantile(diff, [.025, .975]) if diff else (np.nan, np.nan)
        rows.append((left, right, ap(left, all_rows) - ap(right, all_rows), lo, hi, len(samples)))
    return pd.DataFrame(rows, columns=columns)


def report(out, result, summary, winner, qwen):
    lines = ['# Qwen 후속 급등 예측 비교', '',
             '같은 7번째 거래 관측일 +20% 급등을 예측했다. 네 품목의 과거 5분기 AP를 동일 비중으로 평균해 후보를 한 개 선택했다. '
             '2026년 상반기 592개 품목·일은 이미 사용한 후향적 시험 기간이다.', '',
             f'**과거 검증에서 선택된 후보는 {LABELS[winner]}이다.**', '',
             '| 모델 | 과거 AP | 시험 AP | 시험 F1 | 경보 | 오경보 |', '| --- | ---: | ---: | ---: | ---: | ---: |']
    for r in summary.itertuples():
        lines.append(f'| {LABELS[r.model]} | {r.oof_ap:.4f} | {r.average_precision:.4f} | {r.f1:.4f} | {r.alerts} | {r.false_alerts} |')
    lines += ['', '경보 기준은 각 모형과 품목의 과거 F1이 최대인 값이다. TabPFN은 동일 원점을 검증한 기존 예측이다.', '',
              '| 품목 | 선택 후보 시험 AP | 로지스틱 시험 AP | 선택 후보 오경보 | 선택 후보 탐지율 |',
              '| --- | ---: | ---: | ---: | ---: |']
    for item in c.ITEMS:
        row = result[(result.model == winner) & (result.item == item)].iloc[0]
        base = result[(result.model == 'logistic_baseline') & (result.item == item)].iloc[0]
        lines.append(f'| {item} | {row.average_precision:.4f} | {base.average_precision:.4f} | {row.false_alerts} | {row.recall:.1%} |')
    if qwen is not None and not qwen.empty:
        lines += ['', 'Qwen 네 조건에서 모두 확률을 읽을 수 있었던 시험 원점에 한해 수치 모형도 다시 평가했다. '
                       '공통 원점 수, 급등 건수 및 품목별 AP는 `qwen_common_test.csv`에 기록했다.']
    elif qwen is not None:
        lines += ['', 'Qwen 네 조건에서 동시에 확률을 읽을 수 있는 시험 원점이 없었다.']
    else:
        lines += ['', '완료된 Qwen 합본을 읽을 수 없어 Qwen과의 공통 원점 표는 생성하지 못했다.']
    lines += ['', '이전 분기만으로 후보를 골랐을 때 다음 분기에서 성능이 유지되는지는 `selection_stability.csv`에 기록했다. '
              '시험 AP 차이와 불확실성은 전체 품목 거래일의 합집합에서 같은 14관측일 블록을 재표집한 `paired_test_ap.csv`에 기록했다. '
              '각 품목은 해당 블록 안에서 실제로 관측된 날짜만 사용했다.', '',
              '순서형 후보는 여러 기준을 넘었는지 학습하는 방법을 참고했다. 같은 품목 안에서는 기준마다 절편을 두고 입력 변수의 계수를 공유했다. '
              '[Frank와 Hall의 순서형 분류 논문](https://ml.cms.waikato.ac.nz/publications/2001/ordinal_tech_report.pdf) · '
              '[TabPFN 원논문](https://www.nature.com/articles/s41586-024-08328-6)']
    (out / 'RESULTS_KO.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def summarize(out, predictions, winner, qwen_predictions):
    result = metrics(predictions)
    summary = (result.groupby('model').agg(oof_ap=('oof_ap', 'mean'), average_precision=('average_precision', 'mean'),
                                          f1=('f1', 'mean'), alerts=('alerts', 'sum'), false_alerts=('false_alerts', 'sum'))
               .reset_index().sort_values(['oof_ap', 'model'], ascending=[False, True]))
    if summary.iloc[0].model != winner:
        raise ValueError('The combined report must use the frozen historical selection')
    result.to_csv(out / 'per_crop_metrics.csv', index=False, encoding='utf-8-sig')
    summary.to_csv(out / 'macro_metrics.csv', index=False, encoding='utf-8-sig')
    selection_stability(predictions).to_csv(out / 'selection_stability.csv', index=False, encoding='utf-8-sig')
    paired_test_ap(predictions, winner).to_csv(out / 'paired_test_ap.csv', index=False, encoding='utf-8-sig')
    qwen = qwen_comparison(qwen_predictions, predictions, winner) if qwen_predictions.exists() else None
    if qwen is not None:
        qwen.to_csv(out / 'qwen_common_test.csv', index=False, encoding='utf-8-sig')
    report(out, result, summary, winner, qwen)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--qwen-predictions', type=Path, required=True)
    parser.add_argument('--check-inputs', action='store_true')
    parser.add_argument('--report-existing', action='store_true')
    args = parser.parse_args()
    if args.report_existing:
        frozen = json.loads((args.out / 'frozen_selection.json').read_text(encoding='utf-8'))
        oof_file = args.out / 'oof_predictions.csv'
        if c.sha(oof_file) != frozen['oof_predictions_sha256']:
            raise ValueError('Saved OOF predictions do not match the frozen selection')
        full_file = args.out / 'predictions.csv'
        predictions = pd.read_csv(full_file, parse_dates=[DATE, 'future_date'], float_precision='round_trip')
        oof = pd.read_csv(oof_file, parse_dates=[DATE, 'future_date'], float_precision='round_trip')
        pd.testing.assert_frame_equal(predictions[predictions.fold.ne('test')].reset_index(drop=True), oof)
        summarize(args.out, predictions, frozen['model'], args.qwen_predictions)
        c.writejson(args.out / 'report_inputs.json', dict(predictions_sha256=c.sha(full_file),
            script_sha256=c.sha(Path(__file__)),
            qwen_predictions_sha256=c.sha(args.qwen_predictions) if args.qwen_predictions.is_file() else None))
        return
    panel, groups = load_inputs()
    raw_panel = pd.read_csv(SOURCE / 'national_ifs.csv')
    archive = lookup_tabpfn(groups, raw_panel)
    for item, folder in archive.items():
        for fold, _, valid in evaluation_splits(panel[panel.item.eq(item)]):
            archived_scores(folder, item, fold, valid)
    if args.check_inputs:
        print('Matched 592 national test origins to Qwen and five past folds plus test to each TabPFN artifact.')
        return
    args.out.mkdir(parents=True, exist_ok=True)
    c.writejson(args.out / 'protocol.json', dict(models=SPECS, source_sha256={p.name: c.sha(p) for p in [
        SOURCE / 'national_ifs.csv', SOURCE / 'groups.json', EXAMPLES, Path(__file__)]},
        folds=c.FOLDS, cutoff='2025-12-31 inclusive for final training target dates',
        selection='largest macro AP across historical OOF predictions, then alphabetical model id',
        paired_ap='same circular blocks of 14 trading dates from the union calendar, retaining observed origins in each crop; 1000 draws; draws lacking positives for any crop omitted',
        qwen_test_comparison='paired descriptive common probability coverage; excluded from overall historical model selection',
        tabpfn_artifacts={item: str(path.relative_to(c.ROOT)) for item, path in archive.items()}))
    with threadpool_limits(limits=2):
        past_runs = []
        for model in SPECS:
            past_runs.append(run_candidate(model, panel, groups, archive, 'oof'))
            print(f'Completed historical folds: {model}', flush=True)
        past = pd.concat(past_runs, ignore_index=True)
        ranking = past_ranking(past)
        winner = ranking.iloc[0].model
        past.to_csv(args.out / 'oof_predictions.csv', index=False, encoding='utf-8-sig')
        ranking.to_csv(args.out / 'frozen_oof_ranking.csv', index=False, encoding='utf-8-sig')
        c.writejson(args.out / 'frozen_selection.json', dict(model=winner, macro_oof_ap=ranking.iloc[0].oof_ap,
                                                             oof_predictions_sha256=c.sha(args.out / 'oof_predictions.csv')))
        print(f'Frozen historical selection: {winner}', flush=True)
        test_runs = []
        for model in SPECS:
            test_runs.append(run_candidate(model, panel, groups, archive, 'test'))
            print(f'Completed full test: {model}', flush=True)
    predictions = pd.concat([past, *test_runs], ignore_index=True)
    predictions.to_csv(args.out / 'predictions.csv', index=False, encoding='utf-8-sig')
    summarize(args.out, predictions, winner, args.qwen_predictions)


if __name__ == '__main__':
    main()
