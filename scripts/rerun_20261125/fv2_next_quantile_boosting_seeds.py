"""Sensitivity of the locked quantile and binary controls to two extra seeds."""
from __future__ import annotations

import json
import os
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "2")

import numpy as np
import pandas as pd

import fv2_next_boosting_families as boosting
from fv2_next_boosting_families import COLUMNS, dataset, history
from fv2_next_quantile_boosting import OUT as SOURCE, boosted_quantiles, diagnostics, pooled_scale, probabilities
from fv2_next_regime_gated_high_target import probability_metrics
from fv2_next_score_ensemble import fixed_count, hash_file, label_scores, summarize, threshold_alert, validation_thresholds

OUT = SOURCE / "seed_sensitivity"
SEEDS = (3019, 3023)


def fitted(seed, variants, train, held, fields):
    values, fit_diagnostics = {}, []
    prior = pooled_scale(train, held)
    for engine, profile in dict.fromkeys((c[0], c[2]) for c in variants):
        raw, seconds = boosted_quantiles(engine, profile, train, held, fields, seed=seed)
        ordered = np.sort(raw, axis=1)
        computed = probabilities(ordered, prior)
        fit_diagnostics.append((engine, profile, raw, ordered, seconds))
        for group, method, depth in variants:
            if (group, depth) == (engine, profile):
                values["|".join((group, method, depth))] = computed[method]
        original = boosting.SEED
        try:
            boosting.SEED = seed
            binary, seconds = boosting.predict((engine, "classify", profile), train, held, fields)
        finally:
            boosting.SEED = original
        values[f"{engine}|binary|{profile}"] = binary
    return values, fit_diagnostics


def record(rows, frame, score, prevalence, seed, year, name):
    ap, macro = label_scores(frame, score)
    diag, *_ = probability_metrics(frame, score, prevalence)
    rows.append({**diag, "seed": seed, "year": year, "candidate": name, "ap": ap, "macro_ap": macro})


def main():
    OUT.mkdir(exist_ok=True)
    lock_path = SOURCE / "protocol_2025_lock.json"
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    variants = [tuple(value.split("|")) for value in dict.fromkeys(
        (lock["best_quantile_by_ap"], lock["best_quantile_by_brier"]))]
    panel, fields, digest, _ = dataset()
    assert fields == lock["columns"] and digest == lock["frozen_panel_sha256"]
    history_records, measures, limits, saved = [], [], {}, []
    for seed in SEEDS:
        limits[seed] = {}
        for year in (2023, 2024, 2025):
            train, held = history(panel, year)
            output, logged = fitted(seed, variants, train, held, fields)
            reference = held.item.map(train.groupby("item").spike_label.mean()).to_numpy()
            for engine, profile, raw, q, runtime in logged:
                measures.append({**diagnostics(raw, q, held, engine, profile, year, "historic", runtime), "seed": seed})
            for name, score in output.items():
                record(history_records, held, score, reference, seed, year, name)
                if year == 2025:
                    limits[seed][name] = validation_thresholds(held, score)
                saved.append(held[COLUMNS].assign(seed=seed, candidate=name, year=year, score=score))
        print("seed historical fits", seed, flush=True)
    protocol = {
        "purpose": "Perturb random seed only; no candidate or depth changes. Conditional distribution choices from main 2025 lock.",
        "main_protocol_sha256": hash_file(lock_path), "script_sha256": hash_file(Path(__file__)),
        "folds": [2023, 2024, 2025], "candidates": variants, "seeds": list(SEEDS), "cut_thresholds": limits,
    }
    (OUT / "protocol_2025_lock.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame(history_records).to_csv(OUT / "historical_ap_brier.csv", index=False, encoding="utf-8-sig")
    pd.concat(saved, ignore_index=True).to_csv(OUT / "pre2026_predictions.csv", index=False, encoding="utf-8-sig")

    train, held = history(panel, 2026)
    reference = held.item.map(train.groupby("item").spike_label.mean()).to_numpy()
    overall, calib, test_predictions = [], [], []
    quota = lock["quota"]
    for seed in SEEDS:
        scores, logged = fitted(seed, variants, train, held, fields)
        for engine, profile, raw, q, runtime in logged:
            measures.append({**diagnostics(raw, q, held, engine, profile, 2026, "test", runtime), "seed": seed})
        for name, estimate in scores.items():
            values = threshold_alert(held, estimate, limits[seed][name])
            quota_flags = fixed_count(held, estimate, quota)
            for policy, flags in (("cut", values), ("top116", quota_flags)):
                overall.extend(summarize(held, estimate, flags, seed=seed, candidate=name, policy=policy))
            record(calib, held, estimate, reference, seed, 2026, name)
            test_predictions.append(held[COLUMNS].assign(seed=seed, candidate=name, score=estimate,
                                                        alert=values, top116=quota_flags))
    results = pd.DataFrame(overall)
    results.to_csv(OUT / "test_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(calib).to_csv(OUT / "test_ap_brier.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(measures).to_csv(OUT / "quantile_diagnostics.csv", index=False, encoding="utf-8-sig")
    pd.concat(test_predictions, ignore_index=True).to_csv(OUT / "test_predictions.csv", index=False, encoding="utf-8-sig")
    print(results.loc[results.item.eq("전체"), ["seed", "candidate", "policy", "ap", "macro_ap",
                                               "f1", "tp", "fp", "detected"]].to_string(index=False))


if __name__ == "__main__":
    main()

