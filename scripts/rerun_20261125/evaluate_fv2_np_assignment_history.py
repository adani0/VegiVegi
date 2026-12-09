"""Replay fixed per-crop 2025 assignments on annual cached score archives."""

import hashlib
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import evaluate_fv2_next_distribution_rank as common
from evaluate_fv2_next_np_crop_assignment import (
    DATE, EPOCH, FAMILIES, IDENTITY, KEYS, OUT as ASSIGNMENT, REGISTRY, combine, probabilities,
)
from evaluate_fv2_np_early_annual_mixtures import OUT as EARLY
from evaluate_fv2_logit_historical_mixtures import HISTORY_FILE


OUT = common.ROOT / "model_results/fv2_next_np_crop_assignment_history"
CHOICE = ASSIGNMENT / "selection_2025.json"
SEED = 20261204
YEARS = range(2018, 2025)
METHODS = ("baseline", "F1", "AP")
CALIBRATION = "previous_annual_cutoff"
BUDGET = "equal116"


def read_archive():
    read = {"parse_dates": KEYS[1:], "float_precision": "round_trip"}
    old = pd.read_csv(EARLY / "early_pair_scores.csv.gz", **read)
    old = old.loc[old.seed.eq(SEED) & old[DATE].dt.year.le(2020)]
    recent = pd.read_csv(HISTORY_FILE, **read)
    base = pd.concat([old, recent], ignore_index=True).sort_values(KEYS, ignore_index=True)
    assert not base.duplicated(KEYS).any()
    assert base[DATE].dt.year.unique().tolist() == [2017, *YEARS]
    epochs = pd.read_csv(EPOCH.with_name("fv2_next_np_epoch_history") / "historical_predictions.csv.gz", **read)
    epochs = epochs.loc[epochs.seed.eq(SEED)].sort_values(KEYS, ignore_index=True)
    pd.testing.assert_frame_equal(base[IDENTITY], epochs[IDENTITY], check_dtype=False)
    assert (base.resolved_at - base[DATE]).eq(pd.Timedelta(days=7)).all()
    assert base[DATE].dt.year.eq(base.resolved_at.dt.year).all()
    assert base.spike_label.eq(base.actual_price.ge(1.2 * base.origin_price)).all()
    merged = base[IDENTITY].copy()
    for name, settings in REGISTRY.items():
        merged[name] = probabilities(base, *settings)
    np.testing.assert_array_equal(merged.baseline, epochs.unpenalized)
    merged["ridge_last"] = epochs.ridge_02_last
    merged["ridge_average15"] = epochs.ridge_02_weight_last15
    assert np.isfinite(merged[list(FAMILIES)].to_numpy()).all()
    return merged


def alarm_set(frame, policy):
    cases = frame.loc[frame[policy] & frame.spike_label.eq(1)]
    return cases.groupby(["item", "run_id"])[DATE].min()


def compare_episodes(before, after):
    overlap = before.index.intersection(after.index)
    return {
        "retained": len(overlap), "new": len(after.index.difference(before.index)),
        "lost": len(before.index.difference(after.index)),
        "earlier": int((after.loc[overlap] < before.loc[overlap]).sum()),
        "later": int((after.loc[overlap] > before.loc[overlap]).sum()),
        "same_first": int((after.loc[overlap] == before.loc[overlap]).sum()),
    }


@threadpool_limits.wrap(limits=2)
def main():
    OUT.mkdir(parents=True, exist_ok=True)
    fixed = json.loads(CHOICE.read_text(encoding="utf-8"))
    assert fixed["F1"] == fixed["preserve_all_alert_dates"]
    plan = {
        "selection_source": str(CHOICE.relative_to(common.ROOT)),
        "selection_sha256": hashlib.sha256(CHOICE.read_bytes()).hexdigest(),
        "original_seed": SEED, "methods": list(METHODS), "evaluation_years": list(YEARS),
        "annual_operating_point": "previous-year as-of scores only, each crop's 10% nonspike cut",
        "ranking_diagnostic": "29 retrospective ranked alerts per crop, ties earlier date",
        "archive_fits": 0, "reselected_assignments": 0,
    }
    (OUT / "protocol.json").write_text(json.dumps(plan, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    matrix = read_archive()
    all_rows, paired, first_dates = [], [], []
    for year in YEARS:
        previous = matrix.loc[matrix[DATE].dt.year.eq(year - 1)].reset_index(drop=True)
        current = matrix.loc[matrix[DATE].dt.year.eq(year)].reset_index(drop=True)
        assert previous.resolved_at.max() < current[DATE].min()
        ledger = current[IDENTITY].copy()
        scored, stats, first = {}, {}, {}
        for method in METHODS:
            past = combine(previous, fixed[method])
            now = combine(current, fixed[method])
            thresholds = common.cuts(past)
            now[CALIBRATION] = now.score.gt(now.item.map(thresholds))
            now[BUDGET] = common.budget(now, 29)
            assert now[BUDGET].sum() == 116
            scored[method] = now
            ledger[f"{method}_score"] = now.score
            ledger[f"{method}_prior_cut"] = now.item.map(thresholds)
            for policy in (CALIBRATION, BUDGET):
                ledger[f"{method}_{policy}"] = now[policy]
                stats[method, policy] = common.summarize(now, now[policy].to_numpy())
                first[method, policy] = alarm_set(now, policy)
                all_rows.append(dict(year=year, method=method, policy=policy, **stats[method, policy]))
        for method in METHODS[1:]:
            for policy in (CALIBRATION, BUDGET):
                base, candidate = stats["baseline", policy], stats[method, policy]
                positive = current.spike_label.eq(1)
                true_before = positive & scored["baseline"][policy]
                true_after = positive & scored[method][policy]
                a, b = first["baseline", policy], first[method, policy]
                paired.append(dict(
                    year=year, method=method, policy=policy,
                    **{f"delta_{field}": candidate[field] - base[field]
                       for field in ("ap", "auc", "f1", "tp", "fp", "detected")},
                    true_dates_retained=int((true_before & true_after).sum()),
                    true_dates_added=int((true_after & ~true_before).sum()),
                    true_dates_lost=int((true_before & ~true_after).sum()),
                    **compare_episodes(a, b),
                ))
                episodes = pd.concat([a.rename("first_baseline"), b.rename("first_candidate")], axis=1)
                first_dates.append(episodes.reset_index().assign(year=year, method=method, policy=policy))
        ledger.to_csv(OUT / f"paired_scores_{year}.csv.gz", index=False, encoding="utf-8-sig")
    measures = pd.DataFrame(all_rows)
    measures.to_csv(OUT / "annual_metrics.csv", index=False, encoding="utf-8-sig")
    differences = pd.DataFrame(paired)
    differences.to_csv(OUT / "paired_annual_deltas.csv", index=False, encoding="utf-8-sig")
    pd.concat(first_dates, ignore_index=True).to_csv(OUT / "paired_episode_dates.csv", index=False, encoding="utf-8-sig")
    pooled = []
    for (method, policy), subset in measures.groupby(["method", "policy"], sort=False):
        n, tp, fp, detected = (subset[field].sum() for field in ("positives", "tp", "fp", "detected"))
        pooled.append(dict(method=method, policy=policy, years=len(subset), tp=tp, fp=fp, detected=detected,
                           f1=2 * tp / (n + tp + fp), mean_annual_ap=subset.ap.mean()))
    pooled = pd.DataFrame(pooled)
    pooled.to_csv(OUT / "pooled_metrics.csv", index=False, encoding="utf-8-sig")
    print(pooled.to_string(index=False), flush=True)
    print(differences.groupby(["method", "policy"])[[
        "true_dates_retained", "true_dates_added", "true_dates_lost", "retained", "new", "lost", "earlier", "later",
    ]].sum().to_string(), flush=True)


if __name__ == "__main__":
    main()
