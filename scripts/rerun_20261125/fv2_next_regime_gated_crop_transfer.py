"""Test pooling, crop-specific fitting, and cross-crop shrinkage on frozen forecasts."""
from __future__ import annotations

from itertools import product
import json
import os
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "2")

import numpy as np
import pandas as pd

from build_exact7_price_diff_panel import DIFF_COLUMNS, PRICE, load_diff_panel
from evaluate_exact7_matched_alert_budget import BLOCK_DAYS, DRAWS, resample_weights
from fv2_next_crop_budget import difference
from fv2_next_regime_gated import (
    ARCHIVE, BENCHMARK, COLUMNS, DATE, FIXED_SPINE, GAP, KEYS, REGIME, YEARS,
    attach, build, historical_held, incumbent_scores, read_spine,
)
from fv2_next_regime_gated_high_target import FOLDER as DIAGONAL
from fv2_next_regime_gated_high_target import distribution_scores, probability_metrics
from fv2_next_score_ensemble import (
    fixed_count, hash_file, label_scores, summarize, threshold_alert, validation_thresholds, weighted_metrics,
)

OUT = DIAGONAL.parent / "crop_transfer"
REPRESENTATIONS = ("raw_scale", "normalized_scale")
SHRINK = (30, 80, 180)
LEAF = 20
FAMILIES = ("pooled", "pooled_with_identity", "separate", "leave_one_crop_out",
            *[f"shrink_{value}" for value in SHRINK])


def data():
    panel, base, manifest = build()
    raw, _ = load_diff_panel()
    raw = raw.sort_values(["item", DATE], ignore_index=True)
    previous = np.log(raw[PRICE]).groupby(raw.item, sort=False).transform(
        lambda values: values.shift(1).rolling(252, min_periods=28).median())
    normalizer = raw[["item", DATE]].assign(price_deviation=np.log(raw[PRICE]) - previous)
    panel = panel.merge(normalizer, on=["item", DATE], validate="one_to_one")
    assert np.isfinite(panel.price_deviation).all()
    ids = [name for name in base if name.startswith("crop_")]
    full = [name for name in base if name not in ids] + [GAP, REGIME]
    normalized = [name for name in full if name not in ["log_price", *DIFF_COLUMNS]] + ["price_deviation"]
    return panel, {"raw_scale": full, "normalized_scale": normalized}, ids, manifest


def fits(train, query, representations, identities, include_other_calibration=False):
    methods, zero_shot, weights = {}, {}, []
    for representation, columns in representations.items():
        methods[f"{representation}|pooled"] = distribution_scores(
            train, query, columns, "from_current", LEAF)
        methods[f"{representation}|pooled_with_identity"] = distribution_scores(
            train, query, [*columns, *identities], "from_current", LEAF)
        family_pred = {name: np.full(len(query), np.nan) for name in FAMILIES[2:]}
        for item in sorted(query.item.unique()):
            relevant = query.item.eq(item).to_numpy()
            own_history = train.loc[train.item.eq(item)]
            others_history = train.loc[train.item.ne(item)]
            assert set(own_history.item.unique()) == {item} and item not in set(others_history.item.unique())
            own_estimate = distribution_scores(
                own_history, query.loc[relevant], columns, "from_current", LEAF)
            if include_other_calibration:
                # Same leave-one-crop-out fit scored on all temporally held crops.
                # In a true target-label-free cutoff, only the other crops calibrate it.
                complete_transfer = distribution_scores(others_history, query, columns, "from_current", LEAF)
                other = query.loc[~relevant].reset_index(drop=True)
                proxy = complete_transfer[~relevant]
                negatives = proxy[other.spike_label.eq(0)]
                zero_shot.setdefault(f"{representation}|leave_one_crop_out", {})[item] = float(
                    np.sort(negatives)[::-1][len(negatives) // 10])
                external = complete_transfer[relevant]
            else:
                external = distribution_scores(others_history, query.loc[relevant], columns, "from_current", LEAF)
            family_pred["separate"][relevant] = own_estimate
            family_pred["leave_one_crop_out"][relevant] = external
            n_events = int(own_history.spike_label.sum())
            for pseudo in SHRINK:
                own_weight = n_events / (n_events + pseudo)
                family_pred[f"shrink_{pseudo}"][relevant] = own_weight * own_estimate + (1 - own_weight) * external
                weights.append({"representation": representation, "item": item, "pseudo_spikes": pseudo,
                                "local_weight": own_weight, "local_spikes": n_events, "local_n": len(own_history)})
        methods.update({f"{representation}|{name}": values for name, values in family_pred.items()})
    assert all(np.isfinite(values).all() for values in methods.values())
    return methods, zero_shot, weights


def row_metrics(query, scores, period, ref):
    values = probability_metrics(query, scores, ref, year=period)
    groups = [("전체", np.arange(len(query))), *query.groupby("item").indices.items()]
    result = []
    for index, (crop, subset) in enumerate(groups):
        labels = query.spike_label.iloc[subset].to_numpy()
        if not labels.sum():
            continue
        if crop == "전체":
            ap, macro = label_scores(query, scores)
        else:
            from sklearn.metrics import average_precision_score
            ap = macro = average_precision_score(labels, scores[subset])
        result.append({**values[index], "n": len(subset), "events": int(labels.sum()), "ap": ap, "macro_ap": macro})
    return result


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    panel, representations, identities, manifest = data()
    past = historical_held(panel)
    oof, fold_results, weights, thresholds, true_zero = [], [], [], {}, {}
    for year in YEARS:
        cutoff = pd.Timestamp(f"{year}-01-01")
        train = panel.loc[panel.resolved_at.lt(cutoff)]
        held = past.loc[past[DATE].dt.year.eq(year)].reset_index(drop=True)
        assert train.resolved_at.max() < held[DATE].min()
        models, cold_cuts, mix = fits(train, held, representations, identities, include_other_calibration=year == 2025)
        baseline = held.item.map(train.groupby("item").spike_label.mean()).to_numpy()
        if year == 2025:
            models[BENCHMARK] = incumbent_scores(held, "validation")
            true_zero = cold_cuts
        for candidate, score in models.items():
            fold_results.extend({**r, "candidate": candidate} for r in row_metrics(held, score, year, baseline))
            oof.append(held[COLUMNS].assign(candidate=candidate, year=year, score=score))
            if year == 2025:
                thresholds[candidate] = validation_thresholds(held, score)
        weights.extend({**item, "year": year} for item in mix)
        print("cross-crop OOT", year, len(held), flush=True)
    annual = pd.DataFrame(fold_results)
    grouped = annual.loc[annual.item.eq("전체") & annual.candidate.ne(BENCHMARK)].groupby("candidate", sort=False)
    macro = grouped.macro_ap.mean()
    brier = grouped.brier.mean()
    selected = macro.idxmax()
    selection = {group: macro.loc[macro.index.str.endswith(f"|{group}")].idxmax() for group in FAMILIES}
    shrinks = macro.index.str.contains("shrink_")
    locked = {
        "learned_recipe": "Same conditional return forest with minimal leaf 20; chosen as stable family in past-only experiments.",
        "normalization": "Subtract the median of up to 252 strict past observed log prices (min 28); omit four already represented raw-KRW differences.",
        "pooled_identity": identities, "representation_columns": representations,
        "leave_one_crop_out": "Base training in each held crop sees only the other three crops. The standard operational threshold still uses target-crop 2025 negatives. 'other_crop_2025_cut' uses only 2025 negatives from the other three, scored by the same fit.",
        "shrinkage": "Blend P_local and P_other with local weight local historical event count/(count+pseudo-spikes).",
        "selection": "Max across 2022–25 mean of yearly crop-macro AP; Brier alternate and each family separately.",
        "ap_selected": selected, "brier_selected": brier.idxmin(), "best_shrink": macro.loc[shrinks].idxmax(),
        "best_family": selection, "historical_mean_macro_ap": macro.to_dict(), "historical_mean_brier": brier.to_dict(),
        "thresholds_target_2025": thresholds, "thresholds_other_crop_2025": true_zero,
        "panel_sha256": manifest["sha256"], "historical_reference_sha256": hash_file(ARCHIVE),
        "validation_reference_sha256": hash_file(FIXED_SPINE / "validation_raw.csv"),
        "script_sha256": hash_file(Path(__file__)),
    }
    (OUT / "protocol_2025_lock.json").write_text(json.dumps(locked, indent=2, ensure_ascii=False), encoding="utf-8")
    annual.to_csv(OUT / "historical_metrics.csv", index=False, encoding="utf-8-sig")
    pd.concat(oof, ignore_index=True).to_csv(OUT / "pre2026_predictions.csv", index=False, encoding="utf-8-sig")
    print("cross-crop 2025-only winner", selected, "Brier", brier.idxmin(), flush=True)

    held = attach(panel, read_spine(FIXED_SPINE / "test_raw.csv"))
    train = panel.loc[panel.resolved_at.lt("2026-01-01")]
    assert (len(held), held.spike_label.sum()) == (1099, 126)
    assert train.resolved_at.max() < held[DATE].min()
    models, _, mix = fits(train, held, representations, identities)
    models[BENCHMARK] = incumbent_scores(held, "test")
    weights.extend({**item, "year": 2026} for item in mix)
    reference = held.item.map(train.groupby("item").spike_label.mean()).to_numpy()
    quota = {item: 29 for item in held.item.unique()}
    decisions = {name: threshold_alert(held, score, thresholds[name]) for name, score in models.items()}
    budgets = {name: fixed_count(held, score, quota) for name, score in models.items()}
    results, calibration, forecast, changes = [], [], [], []
    for name, score in models.items():
        options = {"target_crop_2025_cut": decisions[name], "top116": budgets[name]}
        if name in true_zero:
            options["other_crop_2025_cut"] = threshold_alert(held, score, true_zero[name])
        forecast.append(held[COLUMNS].assign(candidate=name, score=score, **options))
        for policy, flags in options.items():
            results.extend(summarize(held, score, flags, candidate=name, policy=policy))
            same = budgets[BENCHMARK] if policy == "top116" else decisions[BENCHMARK]
            changes.append({"candidate": name, "policy": policy, **difference(held, flags, same)})
        calibration.extend({**r, "candidate": name} for r in row_metrics(held, score, 2026, reference))
    draws, blocks = resample_weights(held, DRAWS)
    comparisons = [(selected, BENCHMARK), (locked["best_shrink"], selection["separate"])]
    for rep in REPRESENTATIONS:
        comparisons.extend([(f"{rep}|separate", f"{rep}|pooled_with_identity"),
                            (f"{rep}|leave_one_crop_out", f"{rep}|separate")])
    for family in FAMILIES:
        comparisons.append((f"normalized_scale|{family}", f"raw_scale|{family}"))
    stats = {name: weighted_metrics(held, models[name], decisions[name], quota, draws)
             for name in dict.fromkeys(name for pair in comparisons for name in pair)}
    y = held.spike_label.to_numpy()
    intervals = []
    for name, control in comparisons:
        diag = {metric: vals - stats[control][metric] for metric, vals in stats[name].items()}
        delta = (models[name] - y) ** 2 - (models[control] - y) ** 2
        diag["brier"] = (draws @ delta) / draws.sum(axis=1)
        for metric, delta in diag.items():
            lo, hi = np.nanquantile(delta, [.025, .975])
            intervals.append({"candidate": name, "reference": control, "metric": metric, "lo95": lo,
                              "hi95": hi, "draws": DRAWS, "block_days": BLOCK_DAYS, "blocks": blocks})
    output = pd.DataFrame(results)
    output.to_csv(OUT / "test_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(calibration).to_csv(OUT / "test_calibration.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(weights).to_csv(OUT / "shrink_weights.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(changes).to_csv(OUT / "episode_changes.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(intervals).to_csv(OUT / "test_bootstrap.csv", index=False, encoding="utf-8-sig")
    pd.concat(forecast, ignore_index=True).to_csv(OUT / "test_predictions.csv", index=False, encoding="utf-8-sig")
    print(output.loc[output.item.eq("전체"),
                     ["candidate", "policy", "ap", "macro_ap", "f1", "alerts", "tp", "fp", "detected"]].to_string(index=False))


if __name__ == "__main__":
    main()
