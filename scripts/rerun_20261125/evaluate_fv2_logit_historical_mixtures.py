"""Fit missing historical scores and replay the two already locked logit mixtures."""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
import torch
from neuralprophet import set_log_level

from build_exact7_price_diff_panel import load_diff_panel
from evaluate_fv2_next_logit_path_mixture import probabilities
from evaluate_fv2_neuralprophet_logit_path import (
    DATE, DOSES_MILLI, HISTORICAL_LOCK, KEYS, LABELS, OUT as DOSE_OUT, ROOT, SEEDS,
    column, fit_probabilities, model_rows,
)
from summarize_direct_spike_2026 import metrics, select_alerts


OUT = ROOT / "model_results/fv2_next_np_logit_policy"
HISTORY_FILE = OUT / "historical_predictions_2021_2024.csv.gz"
POLICY_DOSES = (0, 40)
MIXTURES = {
    "incumbent_seed04": ("seed_first", "all", "bce_control"),
    "inverse_odds_mean_seed04": ("seed_first", "all", "odds_mean"),
    "raw_high_three_mean_seed04": ("seed_first", "higher", "raw_mean"),
}


def archived_crop(held, year, crop):
    frames = held[KEYS].reset_index(drop=True)
    for dose in (0, 10, 40):
        path = DOSE_OUT / "history_score_folds" / f"{year}-01-01" / f"{crop}_{dose:03d}.csv"
        saved = pd.read_csv(path, parse_dates=KEYS[1:], float_precision="round_trip")
        frames = frames.merge(saved, on=KEYS, validate="one_to_one")
        assert len(frames) == len(held)
    return frames


def train_missing(known, features, out):
    pieces, audits = [], []
    for year in (2021, 2022, 2023, 2024):
        start = pd.Timestamp(year=year, month=1, day=1)
        releasable = known.loc[known.resolved_at.lt(start)]
        year_features = features.loc[features[DATE].dt.year.eq(year)]
        for item, held in year_features.groupby("item", sort=True):
            fit = releasable.loc[releasable.item.eq(item)]
            assert fit.resolved_at.max() < start <= held[DATE].min()
            folder = out / "mixture_history_caches" / str(year)
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"{item}.csv"
            audits.append(dict(year=year, item=item, train_n=len(fit), last_train_outcome=fit.resolved_at.max(),
                               scored_n=len(held)))
            if path.exists():
                frame = pd.read_csv(path, parse_dates=KEYS[1:], float_precision="round_trip")
                pd.testing.assert_frame_equal(frame[LABELS], held[LABELS].reset_index(drop=True))
                pieces.append(frame)
                continue
            prior = archived_crop(held, year, item) if year > 2021 else None
            scores = held[LABELS].reset_index(drop=True)
            for dose in DOSES_MILLI:
                first = column(dose, "seed_first")
                if prior is not None and first in prior:
                    scores[first] = prior[first].to_numpy()
                else:
                    scores[first] = fit_probabilities(fit, held, dose, SEEDS[0])
                if dose in POLICY_DOSES:
                    mean = column(dose, "mean_two")
                    second = column(dose, "seed_second")
                    if prior is not None:
                        scores[mean] = prior[mean].to_numpy()
                    else:
                        scores[second] = fit_probabilities(fit, held, dose, SEEDS[1])
                        scores[mean] = (scores[first] + scores[second]) / 2
            use = LABELS + [column(dose, "seed_first") for dose in DOSES_MILLI] + [
                column(dose, "mean_two") for dose in POLICY_DOSES]
            scores = scores[use]
            assert np.isfinite(scores[use[len(LABELS):]].to_numpy()).all()
            scores.to_csv(path, index=False, encoding="utf-8-sig")
            pieces.append(scores)
            print(f"{year} {item}: historical training n={len(fit)}, scored n={len(scores)}", flush=True)
    result = pd.concat(pieces, ignore_index=True).sort_values(KEYS, ignore_index=True)
    return result, audits


def replay_mixtures(historical, out):
    results, thresholds, episodes = [], [], []
    for year in (2022, 2023, 2024):
        old = historical.loc[historical[DATE].dt.year.eq(year - 1)].reset_index(drop=True)
        test = historical.loc[historical[DATE].dt.year.eq(year)].reset_index(drop=True)
        assert old.resolved_at.max() < test[DATE].min()
        quota = old.groupby("item").size() // 10
        baseline = {}
        for name, configuration in MIXTURES.items():
            old["score"] = probabilities(old, *configuration)
            test["score"] = probabilities(test, *configuration)
            fit = select_alerts(old, test, "neuralprophet", name, "score", "alert")
            thresholds.extend(dict(test_year=year, **item) for item in fit)
            match = np.zeros(len(test), dtype=bool)
            for item, rows in test.groupby("item", sort=True):
                top = rows.sort_values(["score", DATE], ascending=[False, True]).head(quota[item])
                match[top.index] = True
            assert int(match.sum()) == int(quota.sum())
            for policy, alarm in (("own_previous_year_cutoff", test.alert.to_numpy(dtype=bool)),
                                  ("equal_budget", match)):
                row = metrics(test, test.score.to_numpy(), alarm)
                results.append(dict(year=year, model=name, policy=policy, **row))
                hits = test.loc[test.spike_label.eq(1) & alarm].groupby(["item", "run_id"])[DATE].min()
                if name == "incumbent_seed04":
                    baseline[policy] = hits
                    continue
                before = baseline[policy]
                common = before.index.intersection(hits.index)
                episodes.append(dict(year=year, model=name, policy=policy, retained=len(common),
                                     new=len(hits.index.difference(before.index)),
                                     lost=len(before.index.difference(hits.index)),
                                     earlier=int((hits.loc[common] < before.loc[common]).sum()),
                                     later=int((hits.loc[common] > before.loc[common]).sum())))
    result = pd.DataFrame(results)
    result.to_csv(out / "locked_mixtures_historical_metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(thresholds).to_csv(out / "locked_mixtures_historical_thresholds.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(episodes).to_csv(out / "locked_mixtures_historical_episodes.csv", index=False, encoding="utf-8-sig")
    print(result[["year", "model", "policy", "ap", "f1", "alerts", "tp", "fp", "detected_episodes"]]
          .round(5).to_string(index=False), flush=True)


@threadpool_limits.wrap(limits=2)
def main():
    assert (OUT / "protocol_before_test.json").is_file()
    set_log_level("ERROR")
    torch.set_num_threads(2)
    if HISTORY_FILE.exists():
        historical = pd.read_csv(HISTORY_FILE, parse_dates=KEYS[1:], float_precision="round_trip")
    else:
        panel, _ = load_diff_panel()
        lock = pd.read_csv(HISTORICAL_LOCK, usecols=LABELS[:-1], parse_dates=KEYS[1:], float_precision="round_trip")
        lock = lock.loc[lock[DATE].dt.year.between(2021, 2024) & lock.resolved_at.dt.year.eq(lock[DATE].dt.year)]
        lock = lock.assign(split="past_forward").sort_values(KEYS, ignore_index=True)
        known, query = model_rows(panel, lock)
        historical, audits = train_missing(known, query, OUT)
        intermediate = HISTORY_FILE.with_name("historical_predictions_pending.csv.gz")
        historical.to_csv(intermediate, index=False, encoding="utf-8-sig")
        intermediate.replace(HISTORY_FILE)
        pd.DataFrame(audits).to_csv(OUT / "historical_fit_audit.csv", index=False, encoding="utf-8-sig")
    assert not historical.duplicated(KEYS).any()
    replay_mixtures(historical, OUT)


if __name__ == "__main__":
    main()
