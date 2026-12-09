"""Compute paired 28-calendar-day bootstrap contrasts for fv2 follow-up candidates."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "model_results"
OUT = RESULTS / "fv2_next_summary"
DATE = "경매일자"
KEYS = ["item", DATE, "resolved_at"]
IDENTITY = KEYS + ["spike_label", "run_id"]
DRAWS = 2000
SEED = 20261209


def read_scores(path):
    return pd.read_csv(path, parse_dates=KEYS[1:]).sort_values(KEYS, ignore_index=True)


def statistic(frame, weights):
    y = frame.spike_label.to_numpy(int)
    positives = weights @ y
    assert np.all(positives > 0)
    values = frame.score.to_numpy(float)
    order = np.argsort(-values, kind="stable")
    ends = np.r_[np.flatnonzero(np.diff(values[order])), len(y) - 1]
    w = weights[:, order]
    cumulative_p = np.cumsum(w * y[order], axis=1)[:, ends]
    cumulative_n = np.cumsum(w, axis=1)[:, ends]
    group_p = np.diff(cumulative_p, axis=1, prepend=0)
    precision = cumulative_p / np.maximum(cumulative_n, 1)
    ap = (precision * group_p).sum(axis=1) / positives
    observed = frame.alert.to_numpy(bool)
    fixed_tp = weights @ (y * observed)
    fired = weights @ observed.astype(int)
    fixed_f1 = 2 * fixed_tp / (positives + fired)
    top_tp = np.zeros(len(weights))
    for _, crop in frame.groupby("item", sort=True):
        ranked = crop.sort_values(["score", DATE], ascending=[False, True]).index.to_numpy()
        crop_weight = weights[:, ranked]
        prior = np.cumsum(crop_weight, axis=1) - crop_weight
        chosen = np.minimum(crop_weight, np.maximum(29 - prior, 0))
        assert np.all(chosen.sum(axis=1) == 29)
        top_tp += chosen @ y[ranked]
    return {"ap": ap, "fixed_cut_f1": fixed_f1, "same_116_tp": top_tp,
            "same_116_f1": 2 * top_tp / (positives + 116)}


def main():
    OUT.mkdir(exist_ok=True)
    ranking = RESULTS / "fv2_next_distribution_rank"
    anchor = read_scores(ranking / "test_fv2_direct_neuralprophet_both.csv")
    assert len(anchor) == 1099 and anchor.spike_label.sum() == 126
    blocks = (anchor[DATE] - anchor[DATE].min()).dt.days.to_numpy() // 28
    n_blocks = int(blocks.max() + 1)
    generator = np.random.default_rng(SEED)
    index = generator.integers(n_blocks, size=(DRAWS, n_blocks))
    counts = np.stack([np.bincount(draw, minlength=n_blocks) for draw in index])
    weights = np.concatenate([np.ones((1, len(blocks)), dtype=int), counts[:, blocks]])
    baseline = statistic(anchor, weights)
    entries = []
    completed = []
    for name in ("distribution_rank", "multitask", "tabpfn", "calendar", "neuralprophet_seed_combine"):
        folder = RESULTS / f"fv2_next_{name}"
        selectors = folder / "selection_2025.json"
        if not {"selection_2025.json", "test_metrics.csv"} <= {p.name for p in RESULTS.glob(f"fv2_next_{name}/*")}:
            continue
        selected = json.loads(selectors.read_text(encoding="utf-8"))
        for candidate in selected:
            path = folder / f"test_{candidate}.csv"
            if path.name not in {p.name for p in folder.iterdir()}:
                continue
            frame = read_scores(path)
            pd.testing.assert_frame_equal(frame[IDENTITY], anchor[IDENTITY], check_dtype=False)
            estimate = statistic(frame, weights)
            for metric, vector in estimate.items():
                difference = vector - baseline[metric]
                lo, hi = np.quantile(difference[1:], [.025, .975])
                entries.append({"experiment": name, "candidate": candidate, "metric": metric,
                                "baseline": float(baseline[metric][0]), "estimate": float(vector[0]),
                                "delta": float(difference[0]), "lower_95": float(lo), "upper_95": float(hi)})
        completed.append(name)
    pd.DataFrame(entries).to_csv(OUT / "paired_28day_vs_neuralprophet.csv", index=False)
    print(f"{len(entries)} estimates, {n_blocks} calendar blocks: {completed}")


if __name__ == "__main__":
    main()

