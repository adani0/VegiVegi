"""Validate score-drift adjustments using chronological scores only."""
from __future__ import annotations

from itertools import product
import json

import numpy as np
import pandas as pd
from scipy.special import expit, logit

import evaluate_fv2_next_distribution_rank as shared
from evaluate_fv2_neuralprophet_seed_combine import load
from evaluate_fv2_next_distribution_rank import DATE, FOLDS, ROOT

OUT = ROOT / "model_results/fv2_next_score_drift"
SOURCES = ("incumbent", "seed_penalty")
RULES = (("raw", 0, 0.),) + tuple(product(("rolling_rank", "rolling_standard"), (20, 45, 90), (.25, .50, .75)))


def starting_scores(tensors):
    both = tensors["both"]
    return {"incumbent": both[:, 0], "seed_penalty": both.mean(axis=1) - .5 * both.std(axis=1)}


def adapt(index, scores, rule):
    kind, width, weight = rule
    if kind == "raw":
        return scores.copy()
    u = logit(np.asarray(scores).clip(.0001, .9999))
    adjust = np.empty_like(u)
    for _, rows in index.groupby("item", sort=True):
        order = rows.sort_values(DATE).index.to_numpy()
        assert rows[DATE].is_unique
        for i, pos in enumerate(order):
            past = order[max(0, i - width):i]
            if len(past) < 12:
                adjust[pos] = scores[pos]
                continue
            hist = u[past]
            if kind == "rolling_rank":
                p = (np.sum(hist < u[pos]) + .5 * np.sum(hist == u[pos]) + .5) / (len(hist) + 1)
            else:
                q25, median, q75 = np.quantile(hist, [.25, .50, .75])
                scale = max((q75 - q25) / 1.349, .15)
                p = expit((u[pos] - median) / scale)
            adjust[pos] = (1 - weight) * scores[pos] + weight * p
    return adjust


def check_2025(indexed):
    slices = []
    for a, b in zip(FOLDS[1:-1], FOLDS[2:], strict=True):
        history = indexed.loc[indexed.resolved_at.lt(a)]
        future = indexed.loc[indexed[DATE].ge(a) & indexed[DATE].lt(b)]
        assert history.resolved_at.max() < future[DATE].min()
        absolute = future.score.gt(future.item.map(shared.cuts(history)))
        slices.append(shared.summarize(future, absolute.to_numpy()))
    return {
        "mean_2025_f1": np.mean([row["f1"] for row in slices]),
        "mean_2025_ap": np.mean([row["ap"] for row in slices]),
        "sum_2025_fp": sum(row["fp"] for row in slices),
        "sum_2025_tp": sum(row["tp"] for row in slices),
        "sum_2025_detected": sum(row["detected"] for row in slices),
    }


def tag(rule):
    kind, width, strength = rule
    return f"{kind}_{width}_{int(100 * strength)}" if kind != "raw" else "raw"


def main():
    OUT.mkdir(exist_ok=True)
    shared.OUT = OUT
    vi, va = load("validation")
    before = starting_scores(va)
    protocol = {
        "scope": "fixed fv2 +7 calendar day >=20%, 1191 validation/1099 test",
        "causality": "rolling transforms use only scores from earlier issue dates; fallback raw on fewer than 12 scores",
        "cross_vintage": "preceding 2025 scores are available when starting 2026",
        "quarter_cut": "10% bound on earlier resolved 2025 negatives per crop",
        "test_cut": "10% bound on all 2025 negatives per crop after same date-causal transform",
        "selection": "AP; F1; maximal F1 subject to no more validation false alerts than own raw counterpart",
        "noise": "three fixed window lengths and three fixed mixing strengths",
    }
    (OUT / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    choices, statistics = [], []
    name_to_rule = {tag(rule): rule for rule in RULES}
    for source in SOURCES:
        options = []
        for rule in RULES:
            index = vi.assign(score=adapt(vi, before[source], rule))
            stats = check_2025(index)
            options.append(dict(source=source, rule=tag(rule), **stats))
        statistics.extend(options)
        data = pd.DataFrame(options)
        base_fp = data.loc[data.rule.eq("raw"), "sum_2025_fp"].iloc[0]
        selectors = {
            "raw_control": "raw",
            "ap": data.sort_values(["mean_2025_ap", "rule"], ascending=[False, True]).rule.iloc[0],
            "f1": data.sort_values(["mean_2025_f1", "rule"], ascending=[False, True]).rule.iloc[0],
            "no_additional_fp": data.loc[data.sum_2025_fp.le(base_fp)].sort_values(
                ["mean_2025_f1", "rule"], ascending=[False, True]).rule.iloc[0],
        }
        choices.extend({"source": source, "criterion": k, "rule": v} for k, v in selectors.items())
    pd.DataFrame(statistics).to_csv(OUT / "screen_2025.csv", index=False)
    (OUT / "selection_2025.json").write_text(json.dumps(choices, indent=2), encoding="utf-8")
    ti, ta = load("test")
    after = starting_scores(ta)
    all_index = pd.concat([vi, ti], ignore_index=True)
    results = []
    thresholds = {}
    for source, rule in sorted({(choice["source"], choice["rule"]) for choice in choices}):
        name = f"{source}__{rule}"
        all_scores = np.r_[before[source], after[source]]
        scores = adapt(all_index, all_scores, name_to_rule[rule])
        np.testing.assert_array_equal(scores[:len(vi)], adapt(vi, before[source], name_to_rule[rule]))
        data, thresholds[name] = shared.evaluate(name, vi.assign(score=scores[:len(vi)]),
                                                  ti.assign(score=scores[len(vi):]))
        results.extend(data)
    pd.DataFrame(results).to_csv(OUT / "test_metrics.csv", index=False, encoding="utf-8-sig")
    (OUT / "thresholds_2025.json").write_text(json.dumps(thresholds, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Screened {len(statistics)} 2025 variants, evaluated {len(thresholds)} locked candidates.")


if __name__ == "__main__":
    main()

