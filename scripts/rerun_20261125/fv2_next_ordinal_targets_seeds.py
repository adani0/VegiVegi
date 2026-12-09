"""Repeat the locked ordinal controls with two different random initializations."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from fv2_next_boosting_families import dataset, history
from fv2_next_ordinal_targets import (
    COLUMNS, MERGE_EDGE, OUT as MAIN, THREADS, diagnostics, estimate, matrix, outcome_bins,
)
from fv2_next_regime_gated_high_target import probability_metrics
from fv2_next_score_ensemble import fixed_count, hash_file, label_scores, summarize, threshold_alert, validation_thresholds

OUT = MAIN / "seed_sensitivity"
SEEDS = (3019, 3023)


def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(THREADS)
    torch.use_deterministic_algorithms(True)
    panel, features, digest, _ = dataset()
    lock = json.loads((MAIN / "protocol_2025_lock.json").read_text(encoding="utf-8"))
    assert lock["frozen_panel_sha256"] == digest and lock["columns"] == features
    widths = lock["selected_widths"]
    names = [(key, widths[key]) for key in ("softmax", "ordered")]
    names.extend([("softmax_merge_near", widths["softmax"]), ("softmax_merge_near", widths["softmax_merge_near"])])
    names.extend([("binary", width) for _, width in list(names)])
    specs = list(dict.fromkeys(names))
    cum_log, cuts, epochs = [], {}, []
    for seed in SEEDS:
        cuts[seed] = {}
        for year in (2023, 2024, 2025):
            train, held = history(panel, year)
            x, z = matrix(train, held, features)
            groups, merged = outcome_bins(train), outcome_bins(train, MERGE_EDGE)
            reference = held.item.map(train.groupby("item").spike_label.mean()).to_numpy()
            for kind, width in specs:
                estimate_values, _, stamp = estimate(x, z, groups, merged, width, kind, seed=seed)
                name = f"{kind}|{width}"
                ap, macro = label_scores(held, estimate_values)
                brier = probability_metrics(held, estimate_values, reference)[0]["brier"]
                cum_log.append({"year": year, "candidate": name, "seed": seed, "ap": ap,
                                "macro_ap": macro, "brier": brier})
                if year == 2025:
                    cuts[seed][name] = validation_thresholds(held, estimate_values)
                epochs.append({"year": year, "candidate": name, "seed": seed, **stamp})
        print("ordinal seed historically calibrated", seed, flush=True)
    lock_note = {"seeds": SEEDS, "candidates": specs, "thresholds": cuts, "main_lock_sha256": hash_file(
        MAIN / "protocol_2025_lock.json"), "script_sha256": hash_file(Path(__file__)),
        "design": "Perturb seed only. The main family, trunk width and bin degrees are frozen. Own 2025 thresholds for each seed."}
    (OUT / "protocol_before_test.json").write_text(json.dumps(lock_note, indent=2, ensure_ascii=False), encoding="utf-8")
    pd.DataFrame(cum_log).to_csv(OUT / "historic_metrics.csv", index=False, encoding="utf-8-sig")
    train, held = history(panel, 2026)
    x, z = matrix(train, held, features)
    groups, merged = outcome_bins(train), outcome_bins(train, MERGE_EDGE)
    reference = held.item.map(train.groupby("item").spike_label.mean()).to_numpy()
    assert (len(held), held.spike_label.sum()) == (1099, 126)
    output, near, calibration, predictions = [], [], [], []
    for seed in SEEDS:
        for kind, width in specs:
            p, _, stamp = estimate(x, z, groups, merged, width, kind, seed=seed)
            name = f"{kind}|{width}"
            first = threshold_alert(held, p, cuts[seed][name])
            second = fixed_count(held, p, lock["quotas"])
            for policy, alarm in (("cut", first), ("top116", second)):
                output.extend(summarize(held, p, alarm, candidate=name, seed=seed, policy=policy))
            a, _ = diagnostics(held, p, name, {"cut": first, "top116": second})
            near.append({**a, "seed": seed})
            calibration.extend(probability_metrics(held, p, reference, candidate=name, seed=seed))
            epochs.append({"year": 2026, "candidate": name, "seed": seed, **stamp})
            predictions.append(held[COLUMNS].assign(candidate=name, seed=seed, score=p, alert=first, top116=second))
    pd.DataFrame(output).to_csv(OUT / "test_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(near).to_csv(OUT / "near_boundary.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(calibration).to_csv(OUT / "calibration.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(epochs).to_csv(OUT / "runtime.csv", index=False, encoding="utf-8-sig")
    pd.concat(predictions, ignore_index=True).to_csv(OUT / "test_predictions.csv", index=False, encoding="utf-8-sig")
    print(pd.DataFrame(output).loc[lambda x: x.item.eq("전체"),
          ["candidate", "seed", "policy", "ap", "f1", "tp", "fp", "detected"]].to_string(index=False))


if __name__ == "__main__":
    main()
