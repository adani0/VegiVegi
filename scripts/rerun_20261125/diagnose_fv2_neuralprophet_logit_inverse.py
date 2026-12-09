"""Replay the unpenalized probability cutoff after the squared-logit stationary inverse."""

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.metrics import average_precision_score

from evaluate_fv2_neuralprophet_logit_path import column, DOSES_MILLI, KEYS, MODES, OUT, PREVIOUS
from summarize_direct_spike_2026 import metrics


def stationary_inverse(probabilities, dose):
    return probabilities + (dose / 500) * logit(probabilities.clip(1e-9, 1 - 1e-9))


def inverse_scores(frame, dose, mode):
    if mode == "mean_two":
        first = stationary_inverse(frame[column(dose, "seed_first")], dose)
        second = stationary_inverse(frame[column(dose, "seed_second")], dose)
        return (first + second) / 2
    return stationary_inverse(frame[column(dose, mode)], dose)


def main():
    assert (OUT / "inverse_link_before_test.json").is_file()
    train_threshold = pd.read_csv(OUT / "thresholds.csv", float_precision="round_trip")
    baseline = train_threshold.loc[train_threshold.penalty.eq(0) & train_threshold.policy.eq("numeric_original_cutoff")]
    test = pd.read_csv(OUT / "test_scores.csv", parse_dates=KEYS[1:], float_precision="round_trip")
    records = []
    for mode in MODES:
        by_crop = baseline.loc[baseline.seed_mode.eq(mode)].set_index("item").threshold
        assert by_crop.index.is_unique and len(by_crop) == 4
        for dose in DOSES_MILLI:
            mapped = inverse_scores(test, dose, mode)
            assert np.isfinite(mapped.to_numpy()).all()
            result = mapped.ge(test.item.map(by_crop))
            if dose == 0:
                np.testing.assert_array_equal(result, test[f"numeric_original_cutoff_{column(0, mode)}"])
            scores = metrics(test, mapped.to_numpy(), result.to_numpy(dtype=bool))
            records.append(dict(mode=mode, penalty=dose / 1000, **scores))
    result = pd.DataFrame(records)
    result.to_csv(OUT / "inverse_link_numeric_cutoff.csv", index=False, encoding="utf-8-sig")
    print(result[["mode", "penalty", "ap", "f1", "alerts", "tp", "fp", "detected_episodes"]]
          .round(5).to_string(index=False), flush=True)
    annual = pd.read_csv(PREVIOUS / "score_folds/2025-01-01_scores.csv", usecols=KEYS + ["spike_label"])
    summaries = []
    folder = OUT / "score_folds/2025-01-01"
    for dose in DOSES_MILLI:
        saved = pd.concat([pd.read_csv(path) for path in sorted(folder.glob(f"*_{dose:03d}.csv"))],
                          ignore_index=True)
        matched = annual.merge(saved, on=KEYS, validate="one_to_one")
        assert len(matched) == 1191
        for mode in MODES:
            raw = matched[column(dose, mode)]
            mapped = inverse_scores(matched, dose, mode)
            summaries.append(dict(mode=mode, penalty=dose / 1000, median_raw=raw.median(),
                                  median_stationary_inverse=mapped.median(),
                                  ap_raw=average_precision_score(matched.spike_label, raw)))
    pd.DataFrame(summaries).to_csv(OUT / "annual_score_scale.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
