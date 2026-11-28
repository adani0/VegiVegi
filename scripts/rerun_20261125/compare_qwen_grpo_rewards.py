"""Compare full GRPO reward conditions on the same chronological held-out origins."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss

from llm_event_forecasting_20261128 import digest
from qwen_levy_grpo import soft_nce


KEYS = ['task_id', 'item', 'date', 'split', 'actual', 'teacher']
SIZES = {'validation': 276, 'test': 592}
MODELS = ('base', 'teacher_grpo', 'format_grpo', 'outcome_grpo', 'price_calendar')
TRAIN_FIELDS = ('group_size', 'accumulate', 'rank', 'layers', 'learning_rate', 'beta', 'max_prompt',
                'max_completion', 'micro_batch', 'train_examples', 'dtype', 'device')
LABELS = {
    'base': '학습 전 Qwen', 'teacher_grpo': '기준 확률 + 형식 GRPO',
    'format_grpo': '형식만 GRPO', 'outcome_grpo': '실제 정답 + 형식 GRPO',
    'price_calendar': '가격·달력 기준 확률',
}


def read_run(path, name):
    evaluation = json.loads((path / 'eval_manifest.json').read_text(encoding='utf-8'))
    file = path / 'eval_predictions.jsonl'
    if evaluation['status'] != 'complete' or digest(file) != evaluation['predictions_sha256']:
        raise ValueError(f'Incomplete or modified evaluation: {path}')
    rows = pd.read_json(file, lines=True, convert_dates=False)
    if (set(rows.model) != {'base', 'grpo'} or rows.duplicated(['model', 'task_id']).any()
            or any(subset.groupby('split').size().to_dict() != SIZES for _, subset in rows.groupby('model'))):
        raise ValueError(f'Expected full validation and test coverage: {path}')
    train = json.loads((path / 'train_manifest.json').read_text(encoding='utf-8'))
    if train['status'] != 'trained' or len(train['selected']) != 512 or len(set(train['selected'])) != 512:
        raise ValueError(f'Expected exactly 512 distinct training origins: {path}')
    base = rows[rows.model.eq('base')][KEYS + ['p', 'format_ok']].sort_values('task_id').reset_index(drop=True)
    adapted = rows[rows.model.eq('grpo')][KEYS + ['p', 'format_ok']].rename(
        columns={'p': name, 'format_ok': name + '_format'})
    return base, adapted, train, evaluation['signature']


def measures(group):
    common = group[list(MODELS)].notna().all(axis=1)
    actual = group.loc[common, 'actual']
    rows = []
    for name in MODELS:
        score = group[name]
        probability = score[common]
        energy = [-5. if pd.isna(p) else soft_nce(p, q) for p, q in zip(score, group.teacher, strict=True)]
        rows.append(dict(model=name, origins=len(group), valid=int(score.notna().sum()),
                         format_ok=int(group[name + '_format'].sum()) if name != 'price_calendar' else None,
                         matched=int(common.sum()), matched_positives=int(actual.sum()), nce=np.mean(energy),
                         brier=brier_score_loss(actual, probability) if len(actual) else None,
                         log_loss=log_loss(actual, probability, labels=[0, 1]) if len(actual) else None,
                         ap=average_precision_score(actual, probability) if actual.sum() else None))
    return pd.DataFrame(rows)


def paired_test(data):
    test = data[data.split.eq('test')].copy()
    common = test[list(MODELS)].notna().all(axis=1)
    comparison = []
    rng = np.random.default_rng(20261128)
    for alternative, reference in [('teacher_grpo', 'base'), ('teacher_grpo', 'format_grpo'),
                                   ('teacher_grpo', 'outcome_grpo'), ('teacher_grpo', 'price_calendar')]:
        for metric in ('nce', 'brier'):
            section = test.copy() if metric == 'nce' else test[common].copy()
            if section.empty:
                continue
            if metric == 'nce':
                scores = [[-5. if pd.isna(p) else soft_nce(p, q) for p, q in zip(section[m], section.teacher, strict=True)]
                          for m in (alternative, reference)]
                section['delta'] = np.subtract(*scores)
            else:
                section['delta'] = (section[alternative] - section.actual) ** 2 - (section[reference] - section.actual) ** 2
            dates = sorted(test.date.unique())
            days = section.groupby('date').delta.agg(['sum', 'size']).reindex(dates, fill_value=0)
            n = len(days)
            starts = rng.integers(n, size=(2000, (n + 13) // 14))
            samples = ((starts[:, :, None] + np.arange(14)) % n).reshape(2000, -1)[:, :n]
            denominator = days['size'].to_numpy()[samples].sum(axis=1)
            valid = denominator > 0
            draws = days['sum'].to_numpy()[samples].sum(axis=1)[valid] / denominator[valid]
            if len(draws):
                lo, hi = np.quantile(draws, [.025, .975])
                comparison.append(dict(metric=metric, alternative=alternative, reference=reference,
                                       origins=len(section), delta=section.delta.mean(), lo=lo, hi=hi,
                                       block_trading_dates=14, resamples=len(draws)))
    return pd.DataFrame(comparison)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--teacher', type=Path, required=True)
    parser.add_argument('--format', type=Path, required=True)
    parser.add_argument('--outcome', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    base, teacher, main_run, signature = read_run(args.teacher, 'teacher_grpo')
    combined = base.rename(columns={'p': 'base', 'format_ok': 'base_format'}).merge(teacher, on=KEYS, validate='one_to_one')
    updates = {'teacher_grpo': main_run['updates']}
    for objective, folder in [('format', args.format), ('outcome', args.outcome)]:
        name = objective + '_grpo'
        control, candidate, run, procedure = read_run(folder, name)
        if (run['args']['reward_objective'] != objective or run['selected'] != main_run['selected']
                or run['examples_sha256'] != main_run['examples_sha256'] or run['seed'] != main_run['seed']
                or any(run['args'].get(field) != main_run['args'].get(field) for field in TRAIN_FIELDS)
                or procedure != signature or not control.equals(base)):
            raise ValueError(f'Unmatched training, evaluation or untrained predictions: {objective}')
        combined = combined.merge(candidate, on=KEYS, validate='one_to_one')
        updates[name] = run['updates']
    if len(combined) != sum(SIZES.values()):
        raise ValueError('Comparison lost held-out origins')
    args.out.mkdir(parents=True, exist_ok=True)
    combined['price_calendar'] = combined['teacher']
    metrics = []
    for split, part in combined.groupby('split'):
        metrics.append(measures(part).assign(split=split, item='ALL'))
        for item, crop in part.groupby('item'):
            metrics.append(measures(crop).assign(split=split, item=item))
    result = pd.concat(metrics, ignore_index=True)
    result.to_csv(args.out / 'condition_metrics.csv', index=False, encoding='utf-8-sig')
    combined.to_csv(args.out / 'condition_predictions.csv', index=False, encoding='utf-8-sig')
    paired_test(combined).to_csv(args.out / 'paired_test.csv', index=False, encoding='utf-8-sig')
    report = ['# Qwen GRPO 보상 비교', '',
              '세 학습 조건에 같은 512개 과거 원점과 원점당 16개 응답을 사용했다. 2025년 4분기 검증은 276일, 2026년 상반기 후향적 시험은 592일이다. 시험 결과로 비교 조건을 고르지 않았다.', '',
              '음의 교차엔트로피는 과거 자료로 보정한 기준 확률을 표적으로 전체 원점에서 계산했다. 확률이 없는 응답에는 −5를 적용했다. AP와 Brier 오차는 모든 조건에서 유효한 확률을 출력한 공통 원점에서 실제 급등 정답으로 계산했다.', '']
    for split, label in [('validation', '2025년 4분기 검증'), ('test', '2026년 상반기 시험')]:
        report += [f'## {label}', '', '| 조건 | 유효 응답 | 공통 원점 | NCE ↑ | AP ↑ | Brier ↓ |',
                   '| --- | ---: | ---: | ---: | ---: | ---: |']
        for r in result[(result.split == split) & (result.item == 'ALL')].itertuples():
            formatted = ' | '.join('—' if pd.isna(value) else f'{value:.4f}' for value in (r.nce, r.ap, r.brier))
            report.append(f'| {LABELS[r.model]} | {r.valid}/{r.origins} | {r.matched} | {formatted} |')
        report.append('')
    report += ['학습 가중치 갱신 횟수는 ' + ', '.join(f'{LABELS[name]} {count}회' for name, count in updates.items()) + '다.', '',
               '`condition_metrics.csv`는 품목별 지표를, `paired_test.csv`는 같은 날짜를 함께 재표집한 14거래 관측일 블록 부트스트랩 차이를 기록한다.']
    (args.out / 'RESULTS_KO.md').write_text('\n'.join(report) + '\n', encoding='utf-8')
    print(result[(result.split == 'test') & (result.item == 'ALL')].round(4).to_string(index=False))


if __name__ == '__main__':
    main()
