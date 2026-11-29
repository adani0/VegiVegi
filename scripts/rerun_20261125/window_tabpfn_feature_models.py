"""Fit matched weekly TabPFN configurations and CatBoost on the 5–9 day target."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits

import core as c
import window_episode_alerts as prior
import weekly_variant_screen as w
from post_qwen_model_screen import KEY, DATE


SOURCE = c.ROOT / 'model_results/window_episode_alerts_v01'
DEFINITIONS = {'tab_full_week': ('week_existing', 2), 'tab_relative_week': ('relative', 2),
               'tab_calendar4': ('original', 4), 'cat_relative_week': ('relative', None)}


def columns(definitions):
    relative = [x for x in definitions['week_existing'] if x != 'log_price' and
                not x.startswith(('price_lag_', 'price_mean_', 'price_std_'))]
    return {**definitions, 'relative': relative + ['volatility28', 'ewma7', 'ewma14', 'ewma28']}


def phase(crops, cache, checkpoint, test):
    from tabpfn import TabPFNClassifier
    import torch

    torch.set_num_threads(2)
    plans = [(w.w.public.TEST_START, None)] if test else w.w.public.VALIDATION
    parts = []
    for start, end in plans:
        fold = 'test' if test else start
        for item, (panel, features) in crops.items():
            train = panel[panel.all_resolved.lt(start)]
            valid = panel[panel[DATE].ge(start)]
            if end:
                valid = valid[valid.all_resolved.le(end)]
            if train.all_resolved.max() >= valid[DATE].min():
                raise ValueError('Label availability overlaps prediction')
            cached = cache[cache.item.eq(item) & cache.fold.eq(fold)]
            pd.testing.assert_frame_equal(cached[KEY].reset_index(drop=True), valid[KEY].reset_index(drop=True), check_dtype=False)
            out = valid[KEY].assign(fold=fold)
            cols = columns(features)
            y = train.spike_label.astype(int)
            for model, (bundle, ensemble) in DEFINITIONS.items():
                names = cols[bundle]
                if ensemble is None:
                    out[model] = c.predict(train, valid, names, 'CatBoost')
                    continue
                if y.nunique() < 2:
                    out[model] = y.mean()
                    continue
                clf = make_pipeline(SimpleImputer(strategy='median'), TabPFNClassifier(n_estimators=ensemble,
                                    model_path=checkpoint, device='cpu', n_jobs=2, random_state=c.SEED,
                                    fit_mode='fit_preprocessors'))
                out[model] = clf.fit(train[names], y).predict_proba(valid[names])[:, 1]
            if not np.isfinite(out[list(DEFINITIONS)]).all().all():
                raise ValueError('Nonfinite probability')
            parts.append(out)
        print(f'Finished matched models in {fold}', flush=True)
    return pd.concat(parts, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', required=True, type=Path)
    parser.add_argument('--tabpfn', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    files = [args.data, args.tabpfn, SOURCE / 'oof_scores.csv', SOURCE / 'test_scores.csv']
    hashes = {str(p): c.sha(p) for p in files}
    c.writejson(args.out / 'protocol.json', dict(data_sha256=hashes, script_sha256=c.sha(Path(__file__)),
                                              model_definitions=DEFINITIONS, input_cutoff='All training outcomes known before validation.'))
    crops = prior.load_crops(args.data)
    c.writejson(args.out / 'features.json', {item: columns(features) for item, (_, features) in crops.items()})
    with threadpool_limits(limits=2):
        for phase_name, file, test in [('oof', files[2], False), ('test', files[3], True)]:
            archived = pd.read_csv(file, parse_dates=[DATE, 'future_date'], float_precision='round_trip')
            result = phase(crops, archived, args.tabpfn, test)
            result.to_csv(args.out / f'{phase_name}_scores.csv', index=False)
    if hashes != {str(p): c.sha(p) for p in files}:
        raise ValueError('Source artifacts changed')


if __name__ == '__main__':
    main()
