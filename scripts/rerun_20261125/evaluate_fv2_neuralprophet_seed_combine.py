"""Test seed averaging on archived NeuralProphet forecasts without test-based selection."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from scipy.special import expit, logit

import evaluate_fv2_next_distribution_rank as shared
from evaluate_fv2_next_distribution_rank import DATE, FOLDS, KEYS, ROOT

SOURCE = ROOT / "model_results/four_crop_exact7_neuralprophet_seeds_v01"
OUT = ROOT / "model_results/fv2_next_neuralprophet_seed_combine"
KEY = KEYS + ["spike_label", "run_id"]
SEEDS = range(20261204, 20261209)
SPECS = tuple((scope, function) for scope in ("base", "both", "joint")
              for function in ("mean", "median", "trimmed", "logit_mean", "conservative", "rank_mean"))


def load(split):
    index = None
    tensors = {}
    for arm in ("base", "both"):
        columns = []
        for seed in SEEDS:
            source = SOURCE / str(seed) / "direct/neuralprophet/long" / arm / f"{split}_raw.csv"
            score = pd.read_csv(source, parse_dates=KEYS[1:]).sort_values(KEYS, ignore_index=True)
            if index is None:
                index = score[KEY]
            else:
                pd.testing.assert_frame_equal(score[KEY], index)
            columns.append(score.score.to_numpy(float))
        tensors[arm] = np.column_stack(columns)
    tensors["joint"] = np.column_stack([tensors["base"], tensors["both"]])
    return index, tensors


def combine(method, v, x, past_index, query_index):
    if method == "mean":
        return x.mean(axis=1)
    if method == "median":
        return np.median(x, axis=1)
    if method == "trimmed":
        return np.sort(x, axis=1)[:, 1:-1].mean(axis=1)
    if method == "logit_mean":
        return expit(logit(x.clip(.0001, .9999)).mean(axis=1))
    if method == "conservative":
        return x.mean(axis=1) - .50 * x.std(axis=1)
    assert method == "rank_mean"
    rank = np.empty_like(x)
    for crop in query_index.item.unique():
        before = past_index.item.eq(crop).to_numpy()
        now = query_index.item.eq(crop).to_numpy()
        for k in range(x.shape[1]):
            ref = np.sort(v[before, k])
            rank[now, k] = (np.searchsorted(ref, x[now, k], side="right") + .5) / (len(ref) + 1)
    return rank.mean(axis=1)


def main():
    OUT.mkdir(exist_ok=True)
    shared.OUT = OUT
    v_idx, v = load("validation")
    assert len(v_idx) == 1191 and v_idx.spike_label.sum() == 133
    protocol = {"models": "fv2 direct NeuralProphet, 5 seeds, long base/both",
                "training": "stored forecast scores already fit to 2024 for 2025 and 2025 for 2026",
                "selection": "2025 quarters 2-4 independently; ECDF uses only earlier 2025 scores",
                "threshold": "negative 2025 scores by crop; compare fixed 116 separately",
                "candidates": SPECS}
    (OUT / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    reports = []
    for scope, method in SPECS:
        result = []
        for a, b in zip(FOLDS[1:-1], FOLDS[2:], strict=True):
            known = v_idx.resolved_at.lt(a).to_numpy()
            sample = (v_idx[DATE].ge(a) & v_idx[DATE].lt(b)).to_numpy()
            scores = combine(method, v[scope][known], v[scope][sample],
                             v_idx.loc[known], v_idx.loc[sample])
            frame = v_idx.loc[sample].assign(score=scores)
            results = shared.summarize(frame, shared.budget(frame, max(1, round(.10 * len(frame) / 4))))
            result.append(results)
        reports.append({"candidate": f"{method}__{scope}",
                        "quarter_mean_ap": np.mean([row["ap"] for row in result]),
                        "quarter_mean_pauc_010": np.mean([row["pauc_010"] for row in result]),
                        "quarter_budget_tp": sum(row["tp"] for row in result)})
    summary = pd.DataFrame(reports)
    summary.to_csv(OUT / "screen_2025.csv", index=False)
    selection = {"mean__both", "mean__base"}
    for metric in ("quarter_mean_ap", "quarter_mean_pauc_010", "quarter_budget_tp"):
        pick = summary.sort_values([metric, "candidate"], ascending=[False, True]).iloc[0]
        selection.add(pick.candidate)
    (OUT / "selection_2025.json").write_text(json.dumps(sorted(selection), indent=2), encoding="utf-8")
    t_idx, t = load("test")
    assert len(t_idx) == 1099 and t_idx.spike_label.sum() == 126
    metrics, cutoffs = [], {}
    for candidate in sorted(selection):
        method, scope = candidate.split("__")
        calibration = v_idx.assign(score=combine(method, v[scope], v[scope], v_idx, v_idx))
        test = t_idx.assign(score=combine(method, v[scope], t[scope], v_idx, t_idx))
        records, cutoffs[candidate] = shared.evaluate(candidate, calibration, test)
        metrics.extend(records)
    for arm in ("base", "both"):
        for i, seed in enumerate(SEEDS):
            name = f"seed_{seed}__{arm}"
            records, cutoffs[name] = shared.evaluate(name, v_idx.assign(score=v[arm][:, i]),
                                                     t_idx.assign(score=t[arm][:, i]))
            metrics.extend(records)
    pd.DataFrame(metrics).to_csv(OUT / "test_metrics.csv", index=False, encoding="utf-8-sig")
    (OUT / "thresholds_2025.json").write_text(json.dumps(cutoffs, ensure_ascii=False, indent=2),
                                             encoding="utf-8")


if __name__ == "__main__":
    main()

