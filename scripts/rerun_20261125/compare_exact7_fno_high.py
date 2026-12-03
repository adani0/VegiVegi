"""Compare FNO forecasts of exact-day log prices relative to today or the past high."""
import argparse
from dataclasses import asdict
from itertools import islice, repeat
from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits
from torch.nn import functional as F

from compare_exact7_tail_models import MARKET, QUANTILES, dataset as lightgbm_dataset, quantile_tail
from evaluate_window_external_fno_qwen import model_cuts, paired_ranges
from window_external_cohort import DATE, KEYS, PRICE, ROOT, TEST_START, VOLUME, add_endpoint
from window_external_fno import EPOCHS, SEEDS, previous


ARM = previous.Arm(modes=6)
WINDOW = previous.WINDOW
LOG_TARGET = np.log(1.20)
FAMILIES = ('laplace', 'quantile')
TARGETS = ('current', 'high')
ARMS = tuple(f'{family}_{target}' for family in FAMILIES for target in TARGETS)
REFERENCES = ('fno_price', 'tail_return', 'tail_high')
SCORES = (*ARMS, *REFERENCES)
SOURCE = ROOT/'data/at_market_rebuilt_exact7_v01/full_panel/national_exact7_with_market_features.csv'
ARCHIVE = ROOT/'model_results/exact7_tail_models_v01'


def dataset(path, market=False):
    raw = pd.read_csv(path, usecols=[*KEYS, PRICE, VOLUME], parse_dates=[DATE],
                      float_precision='round_trip').sort_values(KEYS)
    if raw.duplicated(KEYS).any() or not raw[[PRICE,VOLUME]].gt(0).all().all():
        raise ValueError('Expected unique, positive national price and volume by item and date')
    rows, sequence = previous.ref.sample(raw)
    rows = add_endpoint(rows, raw, 7)
    rows['resolved_at'] = rows[DATE] + pd.Timedelta(days=7)
    high_blocks = []
    for _, group in raw.groupby('item'):
        high = group[PRICE].shift().rolling(WINDOW, min_periods=WINDOW).max()
        high_blocks.append(group[KEYS].assign(prior_high=high))
    highs = pd.concat(high_blocks)
    # Derive the high only from earlier transactions and supply its distance to both arms.
    highs = raw.merge(highs, on=KEYS, validate='one_to_one')
    highs['gap'] = np.log(highs[PRICE]/highs.prior_high)
    rows = rows.merge(highs[KEYS+['prior_high', 'gap']], on=KEYS, validate='one_to_one')
    if not np.array_equal(rows.feature_index, np.arange(len(sequence))):
        raise ValueError('Price rows and FNO windows are no longer aligned')
    added_fields = ['gap']
    if market:
        # Use the exact columns supplied to LightGBM, including its renamed fields.
        market_rows = lightgbm_dataset(path)[KEYS+list(MARKET)]
        if not highs[KEYS].reset_index(drop=True).equals(
                market_rows.sort_values(KEYS)[KEYS].reset_index(drop=True)):
            raise ValueError('LightGBM market fields do not cover the same national trading days')
        highs = highs.merge(market_rows, on=KEYS, validate='one_to_one')
        added_fields.extend(MARKET)
    added = np.empty((*sequence.shape[:2], len(added_fields)), dtype=np.float32)
    for item, group in rows.groupby('item'):
        hist = highs[highs.item.eq(item)].set_index(DATE)
        indices = hist.index.get_indexer(group[DATE])
        if (indices < WINDOW-1).any():
            raise ValueError('Incomplete FNO observation window')
        lags = indices[:, None] + np.arange(1-WINDOW, 1)
        added[group.feature_index] = hist[added_fields].to_numpy()[lags]
    features = np.concatenate([sequence.astype('float32'), added], axis=-1)
    rows['current_value'] = np.log(rows.endpoint_price/rows.origin_price)
    rows['high_value'] = np.log(rows.endpoint_price/rows.prior_high)
    rows['current_cut'] = LOG_TARGET
    rows['high_cut'] = np.log(1.20*rows.origin_price/rows.prior_high)
    complete = rows[['current_value','high_value']].notna().all(axis=1)
    sample = rows.loc[complete]
    np.testing.assert_allclose(sample.current_value-sample.current_cut,
                               sample.high_value-sample.high_cut, atol=1e-13)
    if not sample.current_value.ge(sample.current_cut).eq(sample.endpoint_spike).all():
        raise ValueError('The forecasts must preserve the exact-day binary target')
    return rows, features


def normalized(features, train_ids, test_ids):
    x = features[train_ids]
    mean = np.nanmean(x, axis=(0,1))
    scale = np.maximum(np.nanstd(x, axis=(0,1)), 1e-6)
    if not np.isfinite(mean).all():
        raise ValueError('An entire training input is missing')
    return [torch.from_numpy(np.nan_to_num(((part-mean)/scale).clip(-8,8)))
            for part in (x, features[test_ids])]


def fit(train, test, outcome, threshold, family, *, updates=None, return_quantiles=False):
    if return_quantiles and family != 'quantile':
        raise ValueError('Quantile output requires the quantile model')
    quantile_predictions = []
    unit = max(float(outcome.std()), .05)
    y = torch.as_tensor(outcome/unit, dtype=torch.float32)
    alphas = torch.as_tensor(QUANTILES, dtype=torch.float32)
    predictions = []
    steps = EPOCHS*ceil(len(y)/128) if updates is None else updates
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = previous.Operator(train.shape[-1], ARM,
                                  outputs=len(QUANTILES) if family == 'quantile' else 2)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.002, weight_decay=.01)
        batches = (batch for _ in repeat(None) for batch in torch.randperm(len(y)).split(128))
        for batch in islice(batches,steps):
            outputs = model(train[batch])
            if family == 'quantile':
                error = y[batch, None] - outputs
                loss = torch.maximum(alphas*error, (alphas-1)*error).mean()
            else:
                location, raw_width = outputs.unbind(dim=1)
                width = F.softplus(raw_width)+.05
                loss = (width.log()+(y[batch]-location).abs()/width).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.)
            optimizer.step()
        with torch.inference_mode():
            outputs = model.eval()(test)
            if family == 'quantile':
                risk, quantiles = quantile_tail(outputs.numpy()*unit, threshold)
                if return_quantiles:
                    quantile_predictions.append(quantiles)
            else:
                location, raw_width = outputs.unbind(dim=1)
                width = (F.softplus(raw_width).numpy()+.05)*unit
                risk = previous.ref.tail((threshold-location.numpy()*unit)/width)
            predictions.append(risk)
    mean_risk = np.mean(predictions, axis=0)
    if return_quantiles:
        return mean_risk, np.mean(quantile_predictions, axis=0)
    return mean_risk


def forecast(rows, features, issued, cutoff):
    known = rows.loc[rows.current_value.notna() & rows.prior_high.notna() & rows.resolved_at.lt(cutoff)]
    query_fields = ['resolved_at','origin_price','endpoint_price','endpoint_spike','prior_high',
                    'current_cut','high_cut','feature_index']
    query = (issued[KEYS+['spike_label','resolved_at']].rename(columns={'resolved_at':'archived_outcome_date'})
             .merge(rows[KEYS+query_fields], on=KEYS, validate='one_to_one'))
    if (len(query) != len(issued) or not query[KEYS].equals(issued[KEYS].reset_index(drop=True))
            or not query.resolved_at.eq(query.archived_outcome_date).all()
            or not query.endpoint_spike.eq(query.spike_label).all()
            or query.prior_high.isna().any() or query.endpoint_price.isna().any()
            or known.resolved_at.max() >= query[DATE].min()):
        raise ValueError('Forecast origin, exact-day outcome, support or chronology changed')
    train, test = normalized(features, known.feature_index, query.feature_index)
    predictions = issued.assign(prior_high=query.prior_high.to_numpy(), required_from_high=query.high_cut.to_numpy())
    print(f'{cutoff.date()} | {len(known)} training rows | {len(query)} forecasts', flush=True)
    for family in FAMILIES:
        for target in TARGETS:
            name = f'{family}_{target}'
            predictions[name] = fit(train, test, known[f'{target}_value'].to_numpy(),
                                    query[f'{target}_cut'].to_numpy(), family)
            if not np.isfinite(predictions[name]).all():
                raise ValueError(f'Nonfinite FNO scores for {name}')
            print(f'{cutoff.date()} | {name} finished', flush=True)
    return predictions, dict(cutoff=cutoff, train_n=len(known), forecast_n=len(query),
                             last_training_outcome=known.resolved_at.max())


def evaluate(rows, cuts, split):
    summaries, firsts = [], []
    for name, by_item in cuts.items():
        alert = rows[name].ge(rows.item.map(by_item))
        rows['alert_'+name] = alert
        for item, sample in [('ALL', rows), *rows.groupby('item')]:
            positive = sample.spike_label.eq(1)
            sent = alert.loc[sample.index]
            tp, fp = int((positive & sent).sum()), int((~positive & sent).sum())
            confirmed = sample.loc[positive & sent]
            count = tp+fp
            entry = dict(split=split, model=name, item=item, n=len(sample), positives=int(positive.sum()),
                         ap=average_precision_score(positive, sample[name]), alerts=count, tp=tp, fp=fp,
                         precision=tp/count if count else np.nan, false_alert_share=fp/count if count else np.nan,
                         recall=tp/int(positive.sum()))
            if split == 'test':
                first = confirmed.groupby(['item','run_id'])[DATE].min()
                entry['episodes_detected'] = len(first)
                if item == 'ALL':
                    firsts.append(first.rename('first_alert').reset_index().assign(model=name))
            summaries.append(entry)
    return pd.DataFrame(summaries), firsts


@threadpool_limits.wrap(limits=2)
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=SOURCE)
    parser.add_argument('--archive', type=Path, default=ARCHIVE)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--market', action='store_true', help='append the eight LightGBM market signals')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.threads)
    rows, features = dataset(args.data, market=args.market)
    fields = KEYS+['fold','spike_label','resolved_at','run_id',*REFERENCES]
    past_path, test_path = (args.archive/f'{split}_predictions.csv' for split in ('past','test'))
    read = lambda path: pd.read_csv(path, usecols=fields, parse_dates=[DATE,'resolved_at'],
                                   float_precision='round_trip')
    known = read(past_path)
    expected_folds = {'2025-10-01','2026-01-01','2026-04-01'}
    if ((len(known), int(known.spike_label.sum())) != (811,72) or set(known.fold) != expected_folds
            or not known.resolved_at.lt(TEST_START).all()):
        raise ValueError('Past calibration cohort changed')
    history = []
    training = []
    for fold, group in known.groupby('fold'):
        preds, evidence = forecast(rows, features, group, pd.Timestamp(fold))
        history.append(preds)
        training.append(evidence)
    past = pd.concat(history, ignore_index=True)
    cuts = model_cuts(past, SCORES)
    past_metrics, _ = evaluate(past, cuts, 'past')
    if (past_metrics.fp / (past_metrics.n-past_metrics.positives)).gt(.10+1e-12).any():
        raise ValueError('Fitted thresholds exceed the historical 10% false-positive limit')
    past.to_csv(args.out/'past_predictions.csv', index=False, encoding='utf-8-sig')
    previous.c.writejson(args.out/'protocol_before_test.json', dict(
        endpoint_days=7, required_return=.20, baseline_targets=TARGETS, distributions=FAMILIES,
        quantiles=QUANTILES.tolist(), shared_high_input=True, input_observations=WINDOW, arm=asdict(ARM),
        market_signals=list(MARKET) if args.market else [], market_history_at_each_observation=args.market,
        missing_inputs='filled with training mean after standardization',
        epochs=EPOCHS, seeds=SEEDS, train_target_date_rule='strictly before fold start',
        past_fpr_limit_by_item=.10, thresholds=cuts, training=training,
        data_sha=previous.c.sha(args.data), historical_cohort_sha=previous.c.sha(past_path),
        script_sha=previous.c.sha(Path(__file__))))
    print('Historical thresholds saved. Starting matched test forecasts.', flush=True)
    issued = read(test_path)
    episodes = issued.loc[issued.spike_label.eq(1), ['item','run_id']].drop_duplicates()
    if (len(issued), int(issued.spike_label.sum()), len(episodes)) != (464,68,33):
        raise ValueError('The common test cohort changed')
    test, evidence = forecast(rows, features, issued, TEST_START)
    test_metrics, firsts = evaluate(test, cuts, 'test')
    metrics = pd.concat([past_metrics, test_metrics], ignore_index=True)
    comparisons = []
    for family in FAMILIES:
        for split, frame in [('past', past), ('test',test)]:
            change, low, high = paired_ranges(frame, f'{family}_current', f'{family}_high',
                                              np.random.default_rng(61))
            comparisons.append(dict(family=family, split=split, delta_ap=change, lower=low, upper=high))
    for filename, frame in [('model_metrics', metrics), ('test_predictions',test),
                            ('test_first_alerts',pd.concat(firsts, ignore_index=True)),
                            ('paired_ap',pd.DataFrame(comparisons)),
                            ('fit_cutoffs',pd.DataFrame([*training,evidence]))]:
        frame.to_csv(args.out/f'{filename}.csv', index=False, encoding='utf-8-sig')
    print(metrics.loc[metrics.item.eq('ALL')].to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
