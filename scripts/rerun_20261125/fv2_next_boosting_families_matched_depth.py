"""Verify objective differences at matched depths without changing the main screen."""
from __future__ import annotations

from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_exact7_matched_alert_budget import BLOCK_DAYS, DRAWS, resample_weights
from fv2_next_boosting_families import COLUMNS, ENGINES, LOSSES, OUT, PROFILES, dataset, history, predict
from fv2_next_score_ensemble import fixed_count, hash_file, summarize, threshold_alert, validation_thresholds, weighted_metrics

FOLDER = OUT / "matched_depth"


def fit_all(train, held, fields):
    estimates = {}
    for spec in product(ENGINES, LOSSES, PROFILES):
        estimates["|".join(spec)] = predict(spec, train, held, fields)[0]
    return estimates


def main():
    FOLDER.mkdir(exist_ok=True)
    panel, fields, digest, _ = dataset()
    old = json.loads((OUT / "protocol_2025_lock.json").read_text(encoding="utf-8"))
    assert old["same_inputs"] == fields
    valid_fit, valid = history(panel, 2025)
    build_scores = fit_all(valid_fit, valid, fields)
    threshold = {name: validation_thresholds(valid, score) for name, score in build_scores.items()}
    for name, recorded in old["full_2025_operating_cutoffs"].items():
        if name in threshold:
            assert recorded == threshold[name], name
    (FOLDER / "protocol_before_test.json").write_text(json.dumps({
        "purpose": "Diagnostic. Same predeclared depths 3 and 5 already screened in 2023–24, no new model selected.",
        "method": "Within each engine and fixed depth compare its implemented binary and ranking objectives.",
        "main_protocol_sha256": hash_file(OUT / "protocol_2025_lock.json"),
        "script_sha256": hash_file(Path(__file__)), "source_panel_sha256": digest, "thresholds": threshold,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    test_fit, test = history(panel, 2026)
    assert (len(test), int(test.spike_label.sum())) == (1099, 126)
    forecasts = fit_all(test_fit, test, fields)
    exact = pd.read_csv(OUT / "test_predictions.csv", float_precision="round_trip")
    for name, old_stream in exact.groupby("candidate"):
        if name in forecasts:
            np.testing.assert_allclose(old_stream.score.to_numpy(), forecasts[name], rtol=0, atol=1.e-12)
    quota = old["quotas"]
    rows, comparisons, draws, saved = [], [], {}, []
    weights, blocks = resample_weights(test, DRAWS)
    for candidate, values in forecasts.items():
        v_values = build_scores[candidate]
        v_cut = threshold_alert(valid, v_values, threshold[candidate])
        v_budget = fixed_count(valid, v_values, quota)
        alarms = threshold_alert(test, values, threshold[candidate])
        fixed = fixed_count(test, values, quota)
        for year, frame, score, cut, budget in (
            (2025, valid, v_values, v_cut, v_budget), (2026, test, values, alarms, fixed),
        ):
            for policy, decision in (("cut", cut), ("top116", budget)):
                rows.extend(summarize(frame, score, decision, candidate=candidate, year=year, policy=policy))
            saved.append(frame[COLUMNS].assign(candidate=candidate, year=year, score=score, alert=cut, top116=budget))
        draws[candidate] = weighted_metrics(test, values, alarms, quota, weights)
    for engine, profile in product(ENGINES, PROFILES):
        direct = f"{engine}|classify|{profile}"
        ranking = f"{engine}|pairwise|{profile}"
        for name in draws[direct]:
            delta = draws[ranking][name] - draws[direct][name]
            a, b = np.nanquantile(delta, [.025, .975])
            comparisons.append({"engine": engine, "profile": profile, "metric": name,
                                "lo95": a, "hi95": b, "draws": DRAWS, "block_days": BLOCK_DAYS, "blocks": blocks})
    pd.DataFrame(rows).to_csv(FOLDER / "metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(comparisons).to_csv(FOLDER / "bootstrap.csv", index=False, encoding="utf-8-sig")
    pd.concat(saved, ignore_index=True).to_csv(FOLDER / "predictions.csv", index=False, encoding="utf-8-sig")
    print("Exact replays verified for the six main candidates. No new setting selected.", flush=True)


if __name__ == "__main__":
    main()
