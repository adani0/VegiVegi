"""Fit NeuralProphet directly on observed 20% spikes over exactly seven calendar days."""

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import time
import warnings

import numpy as np
import pandas as pd
from scipy.special import expit
import torch
from neuralprophet import NeuralProphet, set_log_level, set_random_seed
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

from evaluate_price_diffs_neuralprophet import (
    BATCH_SIZE, CROPS, CUTOFF, DATA, DATE, DIFFS, KEYS, LEARNING_RATE,
    ORIGINAL, REFERENCE, ROOT, SEED, eligible_rows,
)


OUTPUT = ROOT / "model_results/four_crop_exact7_direct_spike_2026_v01/neuralprophet"
VALIDATION_CUTOFF = pd.Timestamp("2025-01-01")
EPOCHS = 30
SCORE = "score_neuralprophet"
LABEL = "spike_label"


def predict_spikes(train, test, fields):
    set_random_seed(SEED)
    model = NeuralProphet(
        growth="off",
        yearly_seasonality=6,
        weekly_seasonality=3,
        daily_seasonality=False,
        future_regressors_model="shared_neural_nets",
        future_regressors_d_hidden=16,
        future_regressors_num_hidden_layers=2,
        n_lags=0,
        n_forecasts=1,
        normalize="off",
        loss_func=torch.nn.BCEWithLogitsLoss,
        newer_samples_weight=1.0,
        learning_rate=LEARNING_RATE,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        collect_metrics=False,
        impute_missing=False,
        accelerator="cpu",
        trainer_config={"enable_model_summary": False, "enable_progress_bar": False, "logger": False},
    )
    for field in fields:
        model.add_future_regressor(field, normalize="standardize")
    assert list(model.config_regressors.regressors) == fields and model.max_lags == 0
    assert isinstance(model.config_train.loss_func, torch.nn.BCEWithLogitsLoss)
    assert model.config_normalization.normalize == "off"
    assert model.config_train.quantiles == [0.5]

    history = train[[DATE, LABEL, *fields]].rename(columns={DATE: "ds", LABEL: "y"})
    history["y"] = history.y.astype(float)
    # The calendar index denotes the issue date. No target lags are supplied to prediction.
    query = test[[DATE, *fields]].rename(columns={DATE: "ds"}).assign(y=0.0)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=FutureWarning, module=r"neuralprophet\.")
        warnings.filterwarnings("ignore", message=r"You called .* but have no logger configured\.")
        warnings.filterwarnings("ignore", message=r"Trying to infer the .* from an ambiguous collection\.")
        model.fit(history, freq="D", minimal=True, progress=None, checkpointing=False, num_workers=0)
        forecast = model.predict(query, decompose=False, auto_extend=False).set_index("ds")
        probe = model.predict(query.assign(y=1.0), decompose=False, auto_extend=False).set_index("ds")
    assert len(forecast) == len(query) and forecast.index.is_unique
    pd.testing.assert_index_equal(forecast.index, probe.index)
    np.testing.assert_allclose(forecast.yhat1, probe.yhat1, atol=1e-7, rtol=0)
    logits = forecast.yhat1.reindex(query.ds).to_numpy(dtype=np.float64)
    assert np.isfinite(logits).all()
    return expit(logits)


def load_locked_splits():
    columns = [*KEYS, LABEL, "origin_price", "actual_price"]
    options = {"usecols": columns, "parse_dates": [DATE, "resolved_at"], "float_precision": "round_trip"}
    rolling = pd.read_csv(REFERENCE.parent / "rolling_predictions.csv", **options)
    validation = rolling.loc[rolling[DATE].ge(VALIDATION_CUTOFF) & rolling.resolved_at.lt(CUTOFF)]
    test = pd.read_csv(REFERENCE, **options)
    assert len(test) == 1099
    return [
        ("validation", VALIDATION_CUTOFF, validation.sort_values(KEYS, ignore_index=True)),
        ("test", CUTOFF, test.sort_values(KEYS, ignore_index=True)),
    ]


@threadpool_limits.wrap(limits=2)
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()
    set_log_level("ERROR")
    torch.set_num_threads(2)
    weather = json.loads(ORIGINAL.read_text(encoding="utf-8"))["weather_columns_for_common_point_forecast"]
    fields = ["log_origin_price", *weather, *DIFFS]
    data = eligible_rows(DATA, weather)
    data[LABEL] = data.actual_price.ge(1.2 * data.origin_price).astype(np.int8)
    by_key = data.set_index(KEYS)
    args.out.mkdir(parents=True, exist_ok=False)

    fits = []
    for split, cutoff, lock in load_locked_splits():
        test = by_key.loc[pd.MultiIndex.from_frame(lock[KEYS])].reset_index()
        pd.testing.assert_frame_equal(test[KEYS], lock[KEYS])
        for name in ("origin_price", "actual_price"):
            np.testing.assert_allclose(test[name], lock[name], atol=1e-9, rtol=0)
        np.testing.assert_array_equal(test[LABEL], lock[LABEL])

        parts = []
        for crop in CROPS:
            start = time.perf_counter()
            train = data.loc[data.item.eq(crop) & data.resolved_at.lt(cutoff)]
            query = test.loc[test.item.eq(crop)]
            assert train.resolved_at.max() < cutoff <= query[DATE].min()
            assert train[LABEL].nunique() == 2
            scores = predict_spikes(train, query, fields)
            parts.append(query[[*KEYS, LABEL]].assign(**{SCORE: scores}))
            fits.append({
                "split": split, "item": crop, "cutoff": cutoff.date().isoformat(),
                "train_n": len(train), "train_positive_n": int(train[LABEL].sum()),
                "last_train_target": train.resolved_at.max().date().isoformat(),
                "scored_n": len(query), "scored_positive_n": int(query[LABEL].sum()),
                "seconds": time.perf_counter() - start,
            })
            print(f"{split} {crop}: train={len(train)} score={len(query)} seconds={fits[-1]['seconds']:.1f}",
                  flush=True)
        result = pd.concat(parts).sort_values(KEYS, ignore_index=True)
        pd.testing.assert_frame_equal(result[KEYS], lock[KEYS])
        result.to_csv(args.out / f"{split}_scores.csv", index=False, encoding="utf-8-sig")
        ap = average_precision_score(result[LABEL], result[SCORE])
        auc = roc_auc_score(result[LABEL], result[SCORE])
        print(f"{split}: n={len(result)} events={result[LABEL].sum()} AP={ap:.6f} ROC-AUC={auc:.6f}", flush=True)

    protocol = {
        "source": str(DATA.relative_to(ROOT)),
        "source_sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(),
        "versions": {name: version(name) for name in ("neuralprophet", "torch", "pandas", "numpy")},
        "target": "1 if observed exact-day-7 price is at least 1.2 times issue price, else 0",
        "score": "sigmoid of a logit trained on binary outcomes with unweighted BCEWithLogitsLoss",
        "architecture": "same as NeuralProphet point-price comparator: trend off, yearly Fourier order 6, "
                        "weekly Fourier order 3, two shared 16-wide regressor-network layers, no target lags",
        "scope": "one independent model per crop for each split, trained only on resolved outcomes before cutoff",
        "target_normalization": "off, retaining binary labels",
        "regressor_normalization": "training-only standardization",
        "predictor_fields": fields,
        "epochs": EPOCHS, "seed": SEED, "batch_size": BATCH_SIZE, "learning_rate": LEARNING_RATE,
        "fits": fits,
    }
    (args.out / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2) + "\n",
                                            encoding="utf-8")


if __name__ == "__main__":
    main()
