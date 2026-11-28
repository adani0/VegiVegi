"""Rebuild the four-crop event panel and time-audited LLM inputs from archived sources."""
import argparse
from collections import Counter
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from llm_event_forecasting_20261128 import ITEMS, ROOT, SOURCE, digest, dump, load_tasks, make_prompt
from prepare_llm import find_experiment


CONTROL = ROOT / 'model_results/m2_eda_validation_20261126_v01/runs/LogisticRegression/separate/price_calendar'
ORIGIN = '경매일자'
PRICE = '가격_원kg'
VOLUME = '거래물량_kg'
EVENTS = [f'{kind}_{pct}' for kind in ('endpoint', 'within') for pct in (10, 15, 20)]


def add_targets(panel):
    prices = panel.groupby('item')[PRICE]
    future = [prices.shift(-i) for i in range(1, 8)]
    windows = {'endpoint': future[-1], 'within': pd.concat(future, axis=1).max(axis=1, skipna=False)}
    for name, p in windows.items():
        returns = p / panel[PRICE] - 1
        panel[f'return_{name}_7'] = returns
        for pct in (10, 15, 20):
            panel[f'{name}_{pct}'] = returns.ge(pct / 100).where(returns.notna()).astype('Int64')
    expected = pd.to_numeric(panel.spike_label).astype('Int64')
    if not panel.endpoint_20.equals(expected):
        raise ValueError('Rebuilt 7-observation +20% labels disagree with the original panel')


def rebuild(out):
    sys.path.insert(0, str(ROOT / 'scripts'))
    from repair_crop_reports import retrieve

    panel_file, tasks_file = SOURCE / 'national_ifs.csv', SOURCE / 'llm_tasks.json'
    prices_file = SOURCE / 'national_prices.csv'
    evidence_file = ROOT / 'data/current_session/krei/evidence_pages.jsonl'
    evidence = pd.read_json(evidence_file, lines=True, convert_dates=['available_date'])
    panel = pd.read_csv(panel_file).sort_values(['item', ORIGIN]).reset_index(drop=True)
    check_prices = pd.read_csv(prices_file).rename(columns={'품목명': 'item'})
    aligned = panel.merge(check_prices[['item', ORIGIN, PRICE, VOLUME]], on=['item', ORIGIN], validate='one_to_one')
    if len(aligned) != len(panel) or not all(np.allclose(aligned[f'{c}_x'], aligned[f'{c}_y']) for c in (PRICE, VOLUME)):
        raise ValueError('National prices or volumes disagree with the original aggregate')
    if set(panel.item) != set(ITEMS):
        raise ValueError('Wrong commodity set')
    add_targets(panel)
    past_tasks = {(t['item'], t['role'], t['date']): t for t in load_tasks(tasks_file, panel_file)}
    sources = {panel_file, tasks_file, prices_file, evidence_file, Path(__file__)}
    tasks, scores, evidence_rows = [], [], []
    weather = [c for c in panel if c.startswith(('origin_', 'ifs_'))]
    for item in ITEMS:
        history = panel[panel.item.eq(item)].set_index(ORIGIN)
        num_folder = find_experiment(item, 'combined', 'LogisticRegression')
        for role, name in [('validation', 'oof.csv'), ('test', 'test.csv')]:
            num_file, control_file = num_folder / name, CONTROL / name
            sources.update((num_file, control_file))
            numerical = pd.read_csv(num_file, float_precision='round_trip')
            control = pd.read_csv(control_file, float_precision='round_trip')
            key = ['item', ORIGIN, 'future_date', 'spike_label']
            comparator = control[control.item.eq(item)][key + ['score']].rename(columns={'score': 'price_calendar_score'})
            joined = numerical.merge(comparator, on=key, validate='one_to_one')
            if len(joined) != len(numerical) or len(joined) != len(comparator):
                raise ValueError(f'Numerical baselines do not share dates and targets: {item} {role}')
            if role == 'validation' and (pd.to_datetime(joined.train_max_target) >= pd.to_datetime(joined.fold_start)).any():
                raise ValueError(f'OOF data cross the fold boundary for {item}')
            for original in joined.to_dict('records'):
                date = original[ORIGIN]
                record = history.loc[date]
                hist = history.loc[:date].tail(14)
                if int(record.endpoint_20) != int(original['spike_label']) or record.future_date != original['future_date']:
                    raise ValueError(f'Incorrect forecast label or date: {item} {date}')
                key = (item, role, date)
                old = past_tasks.pop(key, None)
                task = dict(task_id=old['task_id'] if old else f'{item}_{role}_{date}', role=role,
                            item=item, date=date, target_date=record.future_date, actual=int(record.endpoint_20),
                            history_price=hist[PRICE].round(2).tolist(), history_volume=hist[VOLUME].round(0).tolist(),
                            numerical_probability=float(original['score']),
                            weather={name: None if pd.isna(record[name]) else round(float(record[name]), 4) for name in weather},
                            forecast_model='ecmwf_ifs', forecast_run_utc=date+'T00:00',
                            **retrieve(evidence, item, date))
                if old:
                    if make_prompt(old, 'retrieval') != make_prompt(task, 'retrieval') or not np.isclose(old['numerical_probability'], task['numerical_probability']):
                        raise ValueError(f'Archived and rebuilt inputs disagree: {key}')
                tasks.append(task)
                labels = {name: int(record[name]) for name in EVENTS}
                scores.append(dict(task_id=task['task_id'], item=item, role=role, date=date,
                                   target_date=task['target_date'], fold_start=original.get('fold_start'),
                                   price_calendar_score=original['price_calendar_score'],
                                   combined_logistic_score=task['numerical_probability'], selected_original_llm=bool(old),
                                   **labels))
                evidence_rows.append({k: task[k] for k in ('task_id', 'item', 'role', 'date', 'report_document',
                                                          'report_available_date', 'report_url', 'report_age_days',
                                                          'report_pages', 'evidence_status')})
    if past_tasks:
        raise ValueError('Rebuilt data omit archived LLM tasks')
    out.mkdir(parents=True, exist_ok=False)
    panel.to_csv(out / 'daily_panel.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(scores).to_csv(out / 'evaluation_origins.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(evidence_rows).to_csv(out / 'report_index.csv', index=False, encoding='utf-8-sig')
    dump(out / 'llm_tasks.json', tasks)
    assert len(load_tasks(out / 'llm_tasks.json', panel_file)) == len(tasks)
    summary = pd.DataFrame(scores).groupby(['item', 'role'], as_index=False).agg(
        origins=('date', 'size'), original_llm=('selected_original_llm', 'sum'), **{e: (e,'sum') for e in EVENTS})
    summary.to_csv(out / 'event_counts.csv', index=False, encoding='utf-8-sig')
    coverage = Counter((t['item'], t['role'], t['evidence_status']) for t in tasks)
    dump(out / 'manifest.json', dict(status='complete', daily_rows=len(panel), tasks=len(tasks),
         date_min=panel[ORIGIN].min(), date_max=panel[ORIGIN].max(), original_llm_tasks_matched=300,
         labels='h=7 at endpoint or any of observations 1–7; 10/15/20%; require 7 follow-up observations',
         historical_extension='2015–2023 raw data not present; no inferred records added',
         report_coverage=[list(k)+[v] for k,v in sorted(coverage.items())],
         hashes={str(p.relative_to(ROOT)): digest(p) for p in sorted(sources)}))
    print(summary.to_string(index=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    rebuild(parser.parse_args().directory)
