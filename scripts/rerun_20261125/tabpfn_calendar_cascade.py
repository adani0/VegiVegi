"""Compare TabPFN-3 with the existing cabbage alert cascade on identical dates."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'model_results/calendar7_tabpfn_v3_cascade_v01'
FOLDS = pd.date_range('2021-01-01', '2026-10-01', freq='QS')
CROP = '배추'
TABPFN = 'TabPFN-3'
CHECKPOINT_SHA = 'd0d865d54dfbc524f5703104be90620182dca7e5fb2c16de72e9959ea18f3988'
SEED = 20261203


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def digest(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def prepare():
    from evaluate_calendar_cascade import DATE, KEYS, OUT as BASE, TARGET, model_inputs

    rows, _, fields = model_inputs(CROP)
    source = BASE / f'{CROP}_scores.csv.gz'
    matching = KEYS + ['target_date', 'resolved_at', 'target_price_source', 'spike_label', 'run_id']
    reference = pd.read_csv(source, parse_dates=[DATE, 'target_date', 'resolved_at'])
    use = rows.loc[rows[DATE].ge(FOLDS[0])]
    pd.testing.assert_frame_equal(use[matching].reset_index(drop=True), reference[matching])
    np.testing.assert_allclose(use[TARGET], reference[TARGET], atol=1e-8, rtol=0)
    assert rows[DATE].is_unique and rows[DATE].is_monotonic_increasing
    assert len(set(fields)) == len(fields) and set(fields).isdisjoint(matching)

    OUT.mkdir(exist_ok=False)
    panel = OUT / 'design.csv.gz'
    rows[[DATE, 'resolved_at', 'spike_label', *fields]].to_csv(panel, index=False)
    write_json(OUT / 'protocol.json', {
        'item': CROP,
        'outcome': 'Exact calendar day +7 price at least 120% of origin price',
        'features': fields,
        'origin_column': DATE,
        'design_sha256': digest(panel),
        'archive_sha256': digest(source),
        'fit': 'Same columns and historical rows as LightGBM. Use only outcomes resolved before each quarter.',
        'checkpoint': 'Prior-Labs/tabpfn_3/tabpfn-v3-classifier-v3_default.ckpt',
        'checkpoint_sha256': CHECKPOINT_SHA,
        'calibration': 'Previous-year observed outcomes resolved before January 1. FNO screens at 20% of negative days and final alerts are limited to 10% of all past negative days.',
        'test': '2022–2026 observed target prices only, with original episode IDs and FNO scores.',
    })
    print(f'{len(rows)} prepared examples, {len(fields)} inputs, {len(reference)} matched score dates', flush=True)


def infer(checkpoint, device):
    from importlib.metadata import version

    from tabpfn import TabPFNClassifier
    import torch

    if checkpoint.name != 'tabpfn-v3-classifier-v3_default.ckpt' or digest(checkpoint) != CHECKPOINT_SHA:
        raise ValueError('The official TabPFN-3 default classifier checkpoint is required')
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable')
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    protocol = json.loads((OUT / 'protocol.json').read_text(encoding='utf-8'))
    date = protocol['origin_column']
    fields = protocol['features']
    panel_path = OUT / 'design.csv.gz'
    assert digest(panel_path) == protocol['design_sha256']
    panel = pd.read_csv(panel_path, parse_dates=[date, 'resolved_at'], float_precision='round_trip')
    config = {
        'tabpfn': version('tabpfn'), 'torch': str(torch.__version__), 'device': device,
        'seed': SEED, 'n_estimators': 4, 'fit_mode': 'fit_preprocessors',
        'checkpoint_sha256': CHECKPOINT_SHA,
    }
    config_path = OUT / 'inference_config.json'
    if config_path.exists() and json.loads(config_path.read_text(encoding='utf-8')) != config:
        raise ValueError('The saved inference configuration differs from this run')
    write_json(config_path, config)

    fold_path = OUT / 'folds'
    fold_path.mkdir(exist_ok=True)
    for fold in FOLDS:
        path = fold_path / f'{fold:%Y-%m-%d}.csv'
        training = panel.loc[panel.resolved_at.lt(fold)]
        query = panel.loc[panel[date].ge(fold) & panel[date].lt(fold + pd.DateOffset(months=3))]
        assert training.resolved_at.max() < query[date].min()
        if path.exists():
            previous = pd.read_csv(path, parse_dates=[date])
            pd.testing.assert_series_equal(previous[date], query[date].reset_index(drop=True))
            assert np.isfinite(previous[f'{TABPFN}_score']).all()
            continue
        start = time.monotonic()
        model = TabPFNClassifier(model_path=checkpoint, device=device, n_estimators=config['n_estimators'],
                                  random_state=SEED, fit_mode=config['fit_mode'])
        model.fit(training[fields], training.spike_label)
        assert list(model.classes_) == [0, 1]
        scores = model.predict_proba(query[fields])[:, 1]
        assert np.isfinite(scores).all() and ((0 <= scores) & (scores <= 1)).all()
        scored = query[[date]].assign(fold=fold, last_trained_target=training.resolved_at.max(),
                                      n_train=len(training), **{f'{TABPFN}_score': scores})
        tmp = path.with_suffix('.tmp')
        scored.to_csv(tmp, index=False)
        tmp.replace(path)
        print(f'{fold.date()} {len(training)} past rows, {len(query)} scored rows, {time.monotonic()-start:.1f}s', flush=True)
        del model


def evaluate():
    from sklearn.metrics import average_precision_score

    from compare_calendar_cascade_pairs import ORIGINAL, calibrated_alerts, metrics
    from evaluate_calendar_cascade import DATE, OUT as BASE

    models = ['FNO', 'LightGBM', TABPFN]
    pairs = [('FNO', 'LightGBM'), ('FNO', TABPFN)]
    recent = [pd.read_csv(OUT / f'folds/{fold:%Y-%m-%d}.csv',
                          parse_dates=[DATE, 'fold', 'last_trained_target']) for fold in FOLDS]
    scored = pd.concat(recent, ignore_index=True)
    reference = pd.read_csv(BASE / f'{CROP}_scores.csv.gz', parse_dates=[DATE, 'target_date', 'resolved_at'],
                            float_precision='round_trip')
    original_fits = pd.read_csv(BASE / f'{CROP}_fit_audit.csv', parse_dates=['fold', 'train_last_outcome'])
    audits = scored[['fold', 'n_train', 'last_trained_target']].drop_duplicates().reset_index(drop=True)
    pd.testing.assert_frame_equal(audits.rename(columns={'last_trained_target': 'train_last_outcome'}),
                                  original_fits[['fold', 'n_train', 'train_last_outcome']])
    pd.testing.assert_series_equal(scored[DATE], reference[DATE])
    assert scored.last_trained_target.lt(scored.fold).all() and scored.fold.le(scored[DATE]).all()
    measured = reference.merge(scored, on=DATE, validate='one_to_one')
    measured = measured.loc[measured.target_price_source.eq('observed')].copy()

    tests = []
    flags = []
    cuts = []
    for year in range(2022, 2027):
        past = measured.loc[measured[DATE].dt.year.eq(year - 1) & measured.resolved_at.lt(pd.Timestamp(year, 1, 1))]
        test = measured.loc[measured[DATE].dt.year.eq(year)]
        alerts, thresholds = calibrated_alerts(past, test, models=models, pairs=pairs)
        tests.append(test)
        flags.append(alerts)
        cuts.extend(dict(year=year, last_past_target=past.resolved_at.max(), **cut) for cut in thresholds)
    output = pd.concat(tests)
    alerts = pd.concat(flags)
    archived_evaluation = pd.read_csv(BASE / f'{CROP}_evaluation.csv.gz', parse_dates=[DATE])
    np.testing.assert_array_equal(output[DATE], archived_evaluation[DATE])
    np.testing.assert_array_equal(alerts[ORIGINAL], archived_evaluation.alert_two_stage)

    records = []
    for year, test in [('all', output), *output.groupby(output[DATE].dt.year)]:
        for row in metrics(test, alerts.loc[test.index]):
            if row['model'] in models:
                row['ap'] = average_precision_score(test.spike_label, test[f"{row['model']}_score"])
            records.append(dict(year=year, item=CROP, **row))
    results = pd.DataFrame(records)
    results.to_csv(OUT / 'metrics.csv', index=False)
    pd.DataFrame(cuts).to_csv(OUT / 'thresholds.csv', index=False)
    audits.to_csv(OUT / 'fit_audit.csv', index=False)
    pd.concat([output, alerts.add_prefix('alert_')], axis=1).to_csv(OUT / 'evaluation_predictions.csv.gz', index=False)
    columns = ['model', 'n', 'actual_episodes', 'episodes', 'tp', 'fp', 'ap',
               'kept_original', 'lost_original', 'gained_original']
    print(results.loc[results.year.eq('all'), columns].round(4).to_string(index=False), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='stage', required=True)
    commands.add_parser('prepare')
    inference = commands.add_parser('infer')
    inference.add_argument('--checkpoint', required=True, type=Path)
    inference.add_argument('--device', default='cuda', choices=['cuda', 'cpu'])
    commands.add_parser('evaluate')
    args = parser.parse_args()
    if args.stage == 'infer':
        infer(args.checkpoint, args.device)
    elif args.stage == 'prepare':
        prepare()
    else:
        evaluate()
