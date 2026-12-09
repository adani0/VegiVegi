"""Compare fixed-L2 additive feature arms; do not alter the 2025 main selection."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

from evaluate_exact7_matched_alert_budget import DRAWS, resample_weights
from fv2_next_additive_gam import OUT as MAIN, PENALTIES, SPECS, data, fit
from fv2_next_boosting_families import history
from fv2_next_regime_gated import COLUMNS
from fv2_next_regime_gated_high_target import probability_metrics
from fv2_next_score_ensemble import fixed_count, hash_file, summarize, threshold_alert, validation_thresholds

OUT = MAIN / "matched_penalty"
CONTRASTS = (("price", "calendar"), ("price_volume", "price"), ("price_weather", "price"),
             ("price_both", "price"), ("price_both_interactions", "price_both"),
             ("price_mono", "price"), ("price_both_mono", "price_both"))


def scores(train, held, year):
    output = {}
    for arm, spec in SPECS.items():
        estimates, *_ = fit(train, held, spec, year, PENALTIES, arm)
        output.update(estimates)
    return output


def main():
    OUT.mkdir(exist_ok=True)
    panel, manifest = data()
    train, val = history(panel, 2025)
    prior = scores(train, val, "matched_2025")
    cuts = {name: validation_thresholds(val, score) for name, score in prior.items()}
    lock = json.loads((MAIN / "protocol_2025_lock.json").read_text(encoding="utf-8"))
    for name, old in lock["thresholds_2025"].items():
        if name in cuts:
            np.testing.assert_allclose(list(old.values()), list(cuts[name].values()), rtol=0, atol=1.e-12)
    protocol = {"purpose": "Fixed L2 comparisons only, not used for new model selection.",
                "penalties": PENALTIES, "cutoffs": cuts, "panel_sha256": manifest["sha256"],
                "script_sha256": hash_file(Path(__file__)), "main_lock_sha256": hash_file(MAIN / "protocol_2025_lock.json")}
    (OUT / "protocol_before_test.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8")
    train, test = history(panel, 2026)
    forecasts = scores(train, test, "matched_2026")
    assert (len(test), test.spike_label.sum()) == (1099, 126)
    reference = test.item.map(train.groupby("item").spike_label.mean()).to_numpy()
    rows, reliability, stored = [], [], []
    for name, estimate in forecasts.items():
        operating = threshold_alert(test, estimate, cuts[name])
        fixed = fixed_count(test, estimate, lock["fixed_alert_count"])
        rows.extend(summarize(test, estimate, operating, candidate=name, policy="cut"))
        rows.extend(summarize(test, estimate, fixed, candidate=name, policy="top116"))
        reliability.extend(probability_metrics(test, estimate, reference, candidate=name))
        stored.append(test[COLUMNS].assign(candidate=name, score=estimate, alert=operating, top116=fixed))
    weights, blocks = resample_weights(test, DRAWS)
    y = test.spike_label.to_numpy()
    intervals = []
    for lam in PENALTIES:
        for arm, control in CONTRASTS:
            name, baseline = f"{arm}|{lam:g}", f"{control}|{lam:g}"
            losses = (forecasts[name] - y) ** 2 - (forecasts[baseline] - y) ** 2
            dif = (weights @ losses) / weights.sum(axis=1)
            low, high = np.quantile(dif, [.025, .975])
            intervals.append({"candidate": name, "reference": baseline, "metric": "brier",
                              "point": losses.mean(), "lo95": low, "hi95": high, "blocks": blocks})
    pd.DataFrame(rows).to_csv(OUT / "test_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(reliability).to_csv(OUT / "test_calibration.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(intervals).to_csv(OUT / "test_bootstrap.csv", index=False, encoding="utf-8-sig")
    pd.concat(stored, ignore_index=True).to_csv(OUT / "test_predictions.csv", index=False, encoding="utf-8-sig")
    print("Fixed-penalty controls reproduce the archived 2025 thresholds.", flush=True)


if __name__ == "__main__":
    main()
