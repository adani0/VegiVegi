"""Trace Chronos-2's calendar-day forecast distribution into fixed fv2 alerts."""
from __future__ import annotations

from itertools import product
from hashlib import file_digest
import json

import numpy as np
import pandas as pd
from scipy.special import ndtr
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch
from chronos import Chronos2Pipeline

import evaluate_fv2_next_distribution_rank as shared
from evaluate_fv2_next_distribution_rank import DATA, DATE, FOLDS, KEYS, PRICE, ROOT, VOLUME, WEATHER

OUT = ROOT / "model_results/fv2_next_chronos2"
CHECKPOINT = ROOT / "tmp/fv2_chronos2_midnight_checkpoint"
WEIGHTS = "ddcda3c7508bf2528087723e98a20707cc04b7f370ae275a9fd88078ddba4f42"
QUANTILES = np.r_[.01, .05, .10, .20, .30, .40, .50, .60, .70, .80, .90, .95, .99]
ARMS = ("filled_price", "missing_observations", "weather_volume", "calendar_future", "exact7_return")
METHODS = ("median", "empirical_quantiles", "gaussian_tail", "supervised")


def train_quantiles(mode, panel, raw, model):
    target_length = 128
    q_path = OUT / f"quantiles_{mode}.npz"
    existing = {p.name for p in OUT.iterdir()}
    if q_path.name in existing:
        data = np.load(q_path)
        assert len(data["quantiles"]) == len(panel)
        np.testing.assert_array_equal(data["keys"], panel[DATE].dt.strftime("%Y-%m-%d") + "|" + panel.item)
        return data["quantiles"]
    all_outputs = []
    for crop, origins in panel.groupby("item", sort=False):
        source = raw.loc[raw.item.eq(crop)].set_index(DATE).sort_index()
        dates = pd.date_range(source.index.min() - pd.Timedelta(days=target_length), source.index.max())
        quote = np.log(source[PRICE]).reindex(dates)
        filled = quote.ffill()
        values = quote if mode == "missing_observations" else filled
        if mode == "exact7_return":
            values = filled - filled.shift(7)
        vol = np.log1p(source[VOLUME].clip(lower=0)).reindex(dates)
        covs = source[WEATHER].reindex(dates).ffill()
        end = dates.get_indexer(origins[DATE])
        assert np.all(end >= target_length - 1)
        for start in range(0, len(origins), 96):
            chunk = end[start:start+96]
            idx = chunk[:, None] + np.arange(1-target_length, 1)
            target = values.to_numpy()[idx].astype(np.float32)
            during = covs.to_numpy()[idx].astype(np.float32)
            recent_vol = vol.to_numpy()[idx].astype(np.float32)
            batch = []
            for i, coordinate in enumerate(idx):
                task = {"target": target[i]}
                if mode in ("weather_volume", "calendar_future"):
                    time = 2 * np.pi * dates[coordinate].day_of_week.to_numpy() / 7.
                    after = 2 * np.pi * dates[coordinate[-1] + np.arange(1, 8)].day_of_week.to_numpy() / 7.
                    task["past_covariates"] = {"temp": during[i, :, 0], "rain": during[i, :, 1],
                                               "log_volume": recent_vol[i]}
                    if mode == "calendar_future":
                        task["past_covariates"].update(dow_sin=np.sin(time), dow_cos=np.cos(time))
                        task["future_covariates"] = {"dow_sin": np.sin(after), "dow_cos": np.cos(after)}
                batch.append(task)
            with torch.inference_mode():
                quantile_output, _ = model.predict_quantiles(batch, prediction_length=7, batch_size=256,
                                                              quantile_levels=QUANTILES.tolist())
            result = torch.stack(list(quantile_output)).detach().cpu().float().numpy().reshape(
                len(batch), 7, len(QUANTILES))[:, 6, :]
            assert np.isfinite(result).all()
            all_outputs.append(result)
        print(f"{mode}: finished {crop} ({len(origins)} windows)", flush=True)
    forecasts = np.concatenate(all_outputs)
    assert forecasts.shape == (len(panel), len(QUANTILES))
    dates = (panel[DATE].dt.strftime("%Y-%m-%d") + "|" + panel.item).to_numpy(dtype=str)
    np.savez_compressed(q_path, quantiles=forecasts, keys=dates)
    return forecasts


def build_scores(method, rows, test, matrix):
    yq = matrix[rows.matrix_id.to_numpy()]
    zq = matrix[test.matrix_id.to_numpy()]
    target = np.log1p(.20)
    mid = len(QUANTILES) // 2
    if method == "median":
        return zq[:, mid]
    if method == "empirical_quantiles":
        return np.array([1 - np.interp(target, row, QUANTILES, left=0., right=1.) for row in zq])
    if method == "gaussian_tail":
        scale = np.maximum((zq[:, 10] - zq[:, 2]) / 2.563, 1e-4)
        return ndtr((zq[:, mid] - target) / scale)
    current = pd.get_dummies(pd.concat([rows.item, test.item]), dtype=float).to_numpy()
    size = len(rows)
    width = (10, 2)
    x = np.column_stack([yq, yq[:, width[0]] - yq[:, width[1]], current[:size]])
    z = np.column_stack([zq, zq[:, width[0]] - zq[:, width[1]], current[size:]])
    predictor = make_pipeline(StandardScaler(), LogisticRegression(C=.4, max_iter=500))
    return predictor.fit(x, rows.spike_label).predict_proba(z)[:, 1]


def fit(panel, query, method, matrix, cutoff):
    history = panel.loc[panel.resolved_at.lt(cutoff)]
    assert history.resolved_at.max() < cutoff <= query[DATE].min()
    p = build_scores(method, history, query, matrix)
    assert np.isfinite(p).all()
    return query[KEYS + ["spike_label", "run_id"]].assign(score=p)


def main():
    OUT.mkdir(exist_ok=True)
    shared.OUT = OUT
    torch.set_num_threads(2)
    with (CHECKPOINT / "model.safetensors").open("rb") as stream:
        assert file_digest(stream, "sha256").hexdigest() == WEIGHTS
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    raw = pd.read_csv(DATA / manifest["panel"], usecols=["item", DATE, PRICE, VOLUME, *WEATHER], parse_dates=[DATE])
    panel, _, digest = shared.input_panel()
    panel = panel.sort_values(["item", DATE], ignore_index=True).assign(matrix_id=lambda f: f.index)
    valid = shared.held("validation", panel)
    protocol = {"target": "7 calendar days and >=20%, frozen fv2 cohort", "data_sha256": digest,
                "checkpoint": "amazon/chronos-2", "weights_sha256": WEIGHTS,
                "cutoff": "2025 full validation negatives for matched operational comparison",
                "causality": "each context ends on issue date; only future day-of-week is supplied",
                "selection": "2025 quarterly AP, partial AUC and fixed-count TP",
                "precursor": "historical weights remain frozen; supervised arm adapts only a logistic head",
                "contexts": ARMS, "methods": METHODS, "quantile_levels": QUANTILES.tolist()}
    (OUT / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Chronos2Pipeline.from_pretrained(CHECKPOINT, device_map=device, local_files_only=True)
    matrices, records = {}, []
    for mode in ARMS:
        q = np.sort(train_quantiles(mode, panel, raw, model), axis=1)
        if mode != "exact7_return":
            q = q - np.log(panel.origin_price.to_numpy())[:, None]
        matrices[mode] = q
        for method in METHODS:
            frames = []
            for a, b in zip(FOLDS[:-1], FOLDS[1:], strict=True):
                subset = valid.loc[valid[DATE].ge(a) & valid[DATE].lt(b)]
                frames.append(fit(panel, subset, method, q, a))
            info, _ = shared.screen(frames)
            records.append({"candidate": mode + "__" + method, "context": mode, "method": method, **info})
            pd.DataFrame(records).to_csv(OUT / "screen_2025.csv", index=False)
            print(f"{mode} {method}: AP {info['quarter_mean_ap']:.4f}", flush=True)
    table = pd.DataFrame(records)
    choices = {"filled_price__median", "filled_price__empirical_quantiles"}
    for _, group in table.groupby("context"):
        choices.add(group.sort_values(["quarter_mean_ap", "candidate"], ascending=[False, True]).iloc[0].candidate)
    for key in ("quarter_mean_pauc_010", "quarter_budget_tp"):
        choices.add(table.sort_values([key, "candidate"], ascending=[False, True]).iloc[0].candidate)
    (OUT / "selection_2025.json").write_text(json.dumps(sorted(choices), indent=2), encoding="utf-8")
    test = shared.held("test", panel)
    results, thresholds = [], {}
    for name in sorted(choices):
        mode, method = name.split("__")
        v = fit(panel, valid, method, matrices[mode], FOLDS[0])
        t = fit(panel, test, method, matrices[mode], FOLDS[-1])
        items, thresholds[name] = shared.evaluate(name, v, t)
        results.extend(items)
    pd.DataFrame(results).to_csv(OUT / "test_metrics.csv", index=False, encoding="utf-8-sig")
    (OUT / "thresholds_2025.json").write_text(json.dumps(thresholds, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

