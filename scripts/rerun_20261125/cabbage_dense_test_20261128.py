"""Extend an LLM commodity test to every archived origin."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from llm_event_forecasting_20261128 import ITEMS, ROOT, SOURCE, digest, dump, load_tasks, make_prompt


def prepare(out, item='배추'):
    sys.path.insert(0, str(ROOT / 'scripts'))
    from repair_crop_reports import retrieve
    from prepare_llm import find_experiment

    panel_path = SOURCE / 'national_ifs.csv'
    tasks_path = SOURCE / 'llm_tasks.json'
    evidence_path = ROOT / 'data/current_session/krei/evidence_pages.jsonl'
    archived = load_tasks(tasks_path, panel_path)
    commodity = [task for task in archived if task['item'] == item]
    sample = {task['date']: task for task in commodity if task['role'] == 'test'}
    tasks = [task for task in commodity if task['role'] == 'validation']
    evidence = pd.read_json(evidence_path, lines=True, convert_dates=['available_date'])
    panel = pd.read_csv(panel_path)
    panel = panel[panel.item == item].set_index('경매일자').sort_index()
    weather_cols = [name for name in panel if name.startswith(('origin_', 'ifs_'))]
    test_path = find_experiment(item, 'combined', 'LogisticRegression') / 'test.csv'
    test = pd.read_csv(test_path)
    if len(test) != 148 or test['경매일자'].duplicated().any():
        raise ValueError(f'Expected all 148 test origins with distinct dates for {item}')
    sources = [panel_path, tasks_path, evidence_path, test_path]
    for record in test.to_dict('records'):
        date = record['경매일자']
        current = panel.loc[date]
        history = panel.loc[:date].tail(14)
        task = dict(task_id=f'{item}_test_{date}', role='test', item=item, date=date,
                    target_date=record['future_date'], actual=int(record['spike_label']),
                    numerical_probability=float(record['score']),
                    history_price=history['가격_원kg'].round(2).tolist(),
                    history_volume=history['거래물량_kg'].round(0).tolist(),
                    weather={name: None if pd.isna(current[name]) else round(float(current[name]), 4) for name in weather_cols},
                    forecast_run_utc=date + 'T00:00', forecast_model='ecmwf_ifs',
                    **retrieve(evidence, item, date))
        if date in sample:
            old = sample.pop(date)
            if make_prompt(old, 'retrieval') != make_prompt(task, 'retrieval') or not np.isclose(old['numerical_probability'], task['numerical_probability']):
                raise ValueError(f'Reconstructed task differs from the archived sample: {date}')
        tasks.append(task)
    if sample:
        raise ValueError('Some original tasks are absent in the full test file')
    out.mkdir(parents=True, exist_ok=False)
    dump(out / 'tasks.json', tasks)
    dump(out / 'protocol.json', {
        'validation': 'Keep original 53 sparsely sampled OOF origins and their labels',
        'test': f'All 148 archived test origins for {item}',
        'modes': ['numerical', 'retrieval'],
        'alarm_rules': {'F1': 1, 'F0.5': 0.5},
        'threshold_selection': 'Maximize validation F-beta. Break ties at the highest score cutoff.',
        'test_status': 'Retrospective follow-up motivated by earlier test results',
        'sources': {str(p.relative_to(ROOT)): digest(p) for p in sources},
        'coverage': sorted([list(key) + [n] for key, n in Counter((t['role'], t['evidence_status'], t['actual']) for t in tasks).items()]),
    })
    print('Prepared', len(tasks), 'tasks')


def fit_rules(validation):
    rules = {}
    for name, val in validation.groupby('mode'):
        if val.actual.nunique() != 2:
            raise ValueError('Threshold fitting requires both classes in validation')
        prec, rec, cuts = precision_recall_curve(val.actual, val.score)
        rules[name] = {}
        for label, beta in [('F1', 1), ('F0.5', .5)]:
            pval, rval = prec[:-1], rec[:-1]
            denom = beta**2 * pval + rval
            score = np.divide((1 + beta**2) * pval * rval, denom, out=np.zeros(len(cuts)), where=denom > 0)
            rules[name][label] = float(cuts[np.isclose(score, score.max())][-1])
    return rules


def freeze(run):
    prior = ROOT / 'model_results/llm_event_forecasting_20261128_cabbage/predictions.csv'
    rows = pd.read_csv(prior)
    validation = rows[rows.role.eq('validation') & rows['mode'].isin(('numerical', 'retrieval'))]
    with (run / 'prior_validation_thresholds.json').open('x', encoding='utf-8') as stream:
        json.dump(fit_rules(validation), stream, indent=2)


def compare(run):
    p = pd.read_csv(run / 'predictions.csv')
    expected = {'numerical', 'retrieval'}
    if set(p['mode']) != expected:
        raise ValueError(f'Expected modes {expected}')
    valid_ids = p.pivot(index='task_id', columns='mode', values='score').dropna().index
    p = p[p.task_id.isin(valid_ids)]
    rules = json.loads((run / 'prior_validation_thresholds.json').read_text(encoding='utf-8'))
    if rules != fit_rules(p[p.role.eq('validation')]):
        raise ValueError('Repeat validation did not reproduce the frozen alarm thresholds')
    dump(run / 'alarm_thresholds.json', rules)
    results = []
    for name, cutoffs in rules.items():
        test = p[(p.role == 'test') & (p['mode'] == name)]
        positives = int(test.actual.sum())
        for rule, threshold in cutoffs.items():
            alert = test.score >= threshold
            tp = int(test.actual[alert].sum())
            n_alert = int(alert.sum())
            results.append(dict(mode=name, rule=rule, threshold=threshold, test_n=len(test), positives=positives,
                                tp=tp, fp=n_alert-tp, alerts=n_alert, precision=tp/n_alert if n_alert else 0.,
                                recall=tp/positives if positives else None,
                                f1=2*tp/(n_alert+positives) if n_alert+positives else None))
    table = pd.DataFrame(results)
    table.to_csv(run / 'alarm_rules.csv', index=False)
    print(table.to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['prepare', 'freeze', 'compare'])
    parser.add_argument('directory', type=Path)
    parser.add_argument('--item', choices=ITEMS, default='배추', help='Commodity for prepare')
    args = parser.parse_args()
    if args.stage == 'prepare':
        prepare(args.directory, args.item)
    else:
        {'freeze': freeze, 'compare': compare}[args.stage](args.directory)
