"""Screen static causal alert operating points using only expanding 2025 validation."""
from __future__ import annotations

from itertools import product
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_exact7_matched_alert_budget import BLOCK_DAYS, DRAWS, resample_weights
from fv2_next_crop_budget import CHECK, DATE, FOLDS, KEYS, ROOT, SCORE, difference, first_alarms, load
from fv2_next_score_ensemble import hash_file, summarize, threshold_alert

OUT = ROOT / "model_results/fv2_next_operating_point"
GRID = (.025, .04, .06, .08, .10, .125, .15, .20, .25)
FIXED_RATES = (.04, .06, .08, .10, .125, .15, .20)
PRIMARY = "fpr_0.1"
SHRINK_WEIGHTS = (.35, .70)
PRECISION_TARGETS = (.27, .36, .45)
EPISODE_WEIGHTS = (0.0, .5)
ALLOCATE_BUDGETS = (.065, .10, .145)
PSEUDO_N = 15


def boundary(negative, rate):
    count = math.floor(rate * len(negative) + 1.e-10)
    return float(np.sort(negative)[::-1][count])


def decision_score(prior, score, rates):
    table = {}
    for crop, group in prior.groupby("item", sort=True):
        negative = group.loc[group.spike_label.eq(0), score]
        coarse = {}
        npos = int(group.spike_label.sum())
        for rate in rates:
            cut = boundary(negative, rate)
            alert = group[score].gt(cut)
            hits = group.loc[alert & group.spike_label.eq(1), "run_id"]
            tp, alerts = len(hits), int(alert.sum())
            coarse[rate] = (cut, tp, alerts - tp, int(hits.nunique()), npos)
        table[crop] = coarse
    return table


def allocate(table, prior, budget_fraction, episode_weight):
    """Choose crop cutoffs under one historical false-alert limit."""
    budget = math.floor(budget_fraction * int(prior.spike_label.eq(0).sum()) + 1.e-10)
    best = {0: (0.0, 0, ())}
    for values in table.values():
        candidates = {}
        for spent, (previous_utility, positive, cuts) in best.items():
            for threshold, tp, fp, detected, _ in values.values():
                total = spent + fp
                if total > budget:
                    continue
                value = (previous_utility + tp + episode_weight * detected, positive + tp, cuts + (threshold,))
                if total not in candidates or value > candidates[total]:
                    candidates[total] = value
        best = candidates
    spent, (_, _, cuts) = max(best.items(), key=lambda kv: (kv[1][0], kv[1][1], -kv[0], kv[1][2]))
    assert spent <= budget
    return dict(zip(table, cuts, strict=True))


def shrunk_threshold(prior, score, table, weight):
    cuts = {}
    values, center, scale = [], {}, {}
    for crop, group in prior.groupby("item", sort=True):
        negatives = group.loc[group.spike_label.eq(0), score].to_numpy()
        low, mid, high = np.quantile(negatives, [.25, .5, .75])
        center[crop], scale[crop] = mid, max(high - low, 1.e-8)
        values.extend((negatives - center[crop]) / scale[crop])
    common_cut = boundary(np.asarray(values), .10)
    for crop, entries in table.items():
        crop_cut = entries[.10][0]
        pooled_cut = center[crop] + common_cut * scale[crop]
        cuts[crop] = float((1 - weight) * crop_cut + weight * pooled_cut)
    return cuts


def precision_threshold(table, prior, minimum):
    baseline = float(prior.spike_label.mean())
    result = {}
    for crop, values in table.items():
        options = []
        for cut, tp, fp, episodes, npos in values.values():
            conservative_precision = (tp + PSEUDO_N * baseline) / (tp + fp + PSEUDO_N)
            f1 = 2 * tp / (npos + tp + fp) if npos + tp + fp else 0.0
            options.append((cut, tp, fp, episodes, conservative_precision, f1))
        good = [option for option in options if option[4] >= minimum and option[1] > 0]
        if good:
            result[crop] = max(good, key=lambda row: (row[3], row[1], -row[2], row[0]))[0]
        else:
            # Avoid extrapolating an individually optimized cutoff from sparse positives.
            result[crop] = values[.065][0] if .065 in values else values[.06][0]
    return result


def policy_set(prior, score):
    table = decision_score(prior, score, GRID)
    result = {f"fpr_{rate:g}": {crop: values[rate][0] for crop, values in table.items()} for rate in FIXED_RATES}
    for weight in SHRINK_WEIGHTS:
        result[f"iqr_shrink_{weight:g}"] = shrunk_threshold(prior, score, table, weight)
    for precision in PRECISION_TARGETS:
        result[f"precision_guard_{precision:g}"] = precision_threshold(table, prior, precision)
    for budget, weight in product(ALLOCATE_BUDGETS, EPISODE_WEIGHTS):
        result[f"allocate_{budget:g}_episode_{weight:g}"] = allocate(table, prior, budget, weight)
    return result


def fold_screen(frame, score, records, fold_rows):
    alarms = None
    for start, stop in zip(FOLDS[:-1], FOLDS[1:], strict=True):
        past = frame.loc[frame.resolved_at.lt(start)]
        indices = np.flatnonzero(frame[DATE].ge(start) & frame[DATE].lt(stop))
        held = frame.iloc[indices].reset_index(drop=True)
        assert past.resolved_at.max() < held[DATE].min()
        cuts = policy_set(past, score)
        if alarms is None:
            alarms = {method: np.zeros(len(frame), dtype=bool) for method in cuts}
        for method, mapping in cuts.items():
            decision = threshold_alert(held, held[score].to_numpy(), mapping)
            alarms[method][indices] = decision
            y = held.spike_label.eq(1)
            fold_rows.append({"source": score, "rule": method, "cutoff": str(start.date()),
                              "train_n": len(past), "held_n": len(held), "tp": int(sum(decision & y)),
                              "fp": int(sum(decision & ~y)), "detected": len(first_alarms(held, decision)),
                              **{f"cut_{crop}": cut for crop, cut in mapping.items()}})
    subset = frame[DATE].ge(FOLDS[0]).to_numpy()
    held = frame.loc[subset].reset_index(drop=True)
    results = {}
    for method, flags in alarms.items():
        rows = summarize(held, held[score].to_numpy(), flags[subset], split="validation_oof", source=score, rule=method)
        records.extend(rows)
        results[method] = rows[0]
    before = results[PRIMARY]

    # If none passes the forward screen, retain the standard rule.
    valid_strict = [name for name, row in results.items()
                    if row["detected"] >= before["detected"] and row["tp"] >= before["tp"]]
    valid_tradeoff = [name for name, row in results.items()
                      if row["detected"] >= before["detected"] and row["tp"] >= .9 * before["tp"]]
    best_exact_set = [name for name, flags in alarms.items()
                      if set(first_alarms(held, alarms[PRIMARY][subset]).index)
                      <= set(first_alarms(held, flags[subset]).index)
                      and results[name]["tp"] >= before["tp"]]

    def prioritize(name):
        row = results[name]
        return -row["fp"], row["detected"], row["tp"], name == PRIMARY

    locked = {
        "preserve_episode_ids_and_tp": max(best_exact_set, key=prioritize),
        "preserve_episode_count_and_tp": max(valid_strict, key=prioritize),
        "preserve_episode_count_and_90pct_tp": max(valid_tradeoff, key=prioritize),
        "best_oof_f1": max(results, key=lambda name: (results[name]["f1"], name == PRIMARY)),
        "best_oof_detection_same_or_lower_fp": max(
            (name for name, row in results.items() if row["fp"] <= before["fp"] and row["tp"] >= .9 * before["tp"]),
            key=lambda name: (results[name]["detected"], results[name]["tp"], -results[name]["fp"], name == PRIMARY),
        ),
    }
    return locked, results


def boot_f1(y, selected, weights):
    tp = weights @ (y & selected)
    total = (weights @ y) + (weights @ selected)
    return np.divide(2 * tp, total, out=np.full(len(weights), np.nan), where=total > 0)


def main():
    OUT.mkdir(exist_ok=True)
    audit, fold_rows, records = [], [], []
    validation = load("validation", audit)
    assert (len(validation), validation.spike_label.sum()) == (1191, 133)
    candidates, locks, calibration = {}, {}, {}
    for score in SCORE:
        locks[score], candidates[score] = fold_screen(validation, score, records, fold_rows)
        calibration[score] = policy_set(validation, score)
    note = {
        "target": "20% or more exactly seven calendar days forward on the locked fv2 sample",
        "policy": "Static thresholds, held constant across 2026. Within each 2025 fold, quantiles or policies use only resolved outcomes strictly before the fold dates. The chosen rules are refit once on all 2025 records. Appearances in 2026 have no role in choosing candidates or fitting cutoffs.",
        "shrink": "On 2025 nonspikes, convert each crop score to robust median/IQR units, pool the 90th percentile, return to the crop scale and interpolate 35% or 70% toward the pooled cutoff.",
        "precision": "Add 15 pseudo-alerts with prior 2025 pooled positive frequency to stabilize precision; when feasible maximize detected episodes under the stated precision floor, then true hits. If none meet the floor, use crop 6% FPR cutoff.",
        "allocate": "One combined 2025 non-spike alert budget, using per-crop thresholds on a fixed rate grid. Maximize TP or TP+0.5*episode count, break ties toward fewer false alerts.",
        "reference": "Standard per-crop 10% full-2025 FPR cap, and the same standard procedure refit within each 2025 forward fold.",
        "locks": locks, "full_2025_cutoffs": calibration,
        "oof_overall": {score: {name: {k: int(row[k]) if k != "f1" else float(row[k])
                                        for k in ("detected", "tp", "fp", "f1")}
                                for name, row in results.items()} for score, results in candidates.items()},
        "validation_sources": audit.copy(), "script_sha256": hash_file(Path(__file__)),
        "repeat": "The 2026 period was examined by previous project experiments.",
    }
    (OUT / "protocol_2025_lock.json").write_text(json.dumps(note, ensure_ascii=False, indent=2), encoding="utf-8")
    test = load("test", audit)
    assert (len(test), test.spike_label.sum(), len(first_alarms(test, np.ones(len(test), bool)))) == (1099, 126, 54)
    test_cases, changes, intervals = [], [], []
    y = test.spike_label.eq(1).to_numpy()
    weights, blocks = resample_weights(test, DRAWS)
    for score in SCORE:
        same = threshold_alert(test, test[score].to_numpy(), calibration[score][PRIMARY])
        assert (int(sum(same)), int(sum(same & y))) == ((179, 59) if score == "initial_seed" else (171, 53))
        first = boot_f1(y, same, weights)
        for name, cut in calibration[score].items():
            values = test[score].to_numpy()
            flags = threshold_alert(test, values, cut)
            records.extend(summarize(test, values, flags, split="test", source=score, rule=name))
            test_cases.append(test[CHECK].assign(source=score, rule=name, score=values, alert=flags, original_10pct=same))
            changes.append({"source": score, "rule": name, **difference(test, flags, same)})
            if name in locks[score].values():
                delta = boot_f1(y, flags, weights) - first
                lower, upper = np.nanquantile(delta, [.025, .975])
                intervals.append(dict(source=score, rule=name, metric="f1_delta_vs_fpr_0.1",
                                      lo95=lower, hi95=upper, draws=DRAWS, blocks=blocks, block_days=BLOCK_DAYS))
    performance = pd.DataFrame(records)
    performance.to_csv(OUT / "metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(fold_rows).to_csv(OUT / "cv_folds.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(changes).to_csv(OUT / "episode_changes.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(intervals).to_csv(OUT / "bootstrap.csv", index=False, encoding="utf-8-sig")
    pd.concat(test_cases, ignore_index=True).to_csv(OUT / "test_predictions.csv", index=False, encoding="utf-8-sig")
    (OUT / "source_manifest.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(locks, ensure_ascii=False))
    print(performance.loc[performance.item.eq("전체") & performance.rule.isin(
        set(sum([list(choices.values()) for choices in locks.values()], [PRIMARY]))),
        ["source", "split", "rule", "ap", "f1", "alerts", "tp", "fp", "detected"]].to_string(index=False))


if __name__ == "__main__":
    main()
