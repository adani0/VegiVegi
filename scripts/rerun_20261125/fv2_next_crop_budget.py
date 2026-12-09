"""Allocate a fixed alert budget across crops with a forward 2025 screen."""
from __future__ import annotations

from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fv2_next_score_ensemble import DATE, KEYS, ROOT, fixed_count, hash_file, summarize

OUT = ROOT / "model_results/fv2_next_crop_budget"
SOURCE = ROOT / "model_results/four_crop_exact7_neuralprophet_seeds_v01"
SEEDS = range(20261204, 20261209)
CHECK = [*KEYS, "origin_price", "actual_price", "spike_label", "run_id"]
FOLDS = pd.date_range("2025-04-01", "2026-01-01", freq="QS")
METHODS = ("equal", "prevalence", "precision_yield", "first_hit_yield", "blended_yield")
FLOOR, CAP, TOTAL = 14, 44, 116
EQUAL = TOTAL // 4
SCORE = ("initial_seed", "conservative_five")


def load(kind, sources):
    name = f"{kind}_raw.csv"
    frames = []
    for seed in SEEDS:
        path = SOURCE / str(seed) / "direct/neuralprophet/long/both" / name
        frame = pd.read_csv(path, parse_dates=KEYS[1:], float_precision="round_trip")
        frames.append(frame.sort_values(KEYS, ignore_index=True))
        sources.append({"path": str(path.relative_to(ROOT)), "sha256": hash_file(path)})
    for frame in frames[1:]:
        pd.testing.assert_frame_equal(frame[CHECK], frames[0][CHECK])
    matrix = np.column_stack([f.score.to_numpy() for f in frames])
    raw = frames[0][CHECK].copy()
    assert np.isfinite(matrix).all()
    assert (raw.resolved_at - raw[DATE]).dt.days.eq(7).all()
    raw["initial_seed"] = matrix[:, 0]
    raw["conservative_five"] = matrix.mean(axis=1) - .5 * matrix.std(axis=1, ddof=0)
    return raw


def largest_remainder(values, count, rotation=0):
    values = np.asarray(values, dtype=float)
    exact = count * values / values.sum()
    result = np.floor(exact).astype(int)
    order = sorted(range(len(values)), key=lambda i: (-(exact[i] - result[i]), (i - rotation) % len(values)))
    result[order[:count - result.sum()]] += 1
    assert result.sum() == count
    return result


def optimal_quota(curves):
    """Discrete allocation. Stable ties prefer quotas closer to equal allocation."""
    best = {0: (0.0, 0, ())}
    for curve in curves:
        current = {}
        for spent, (value, distance, chosen) in best.items():
            for q in range(FLOOR, CAP + 1):
                total = spent + q
                if total > TOTAL:
                    continue
                choice = (value + float(curve[q]), distance - abs(q - EQUAL), chosen + (q,))
                if total not in current or choice > current[total]:
                    current[total] = choice
        best = current
    return np.array(best[TOTAL][2])


def history_curves(previous, field, fraction_of_year):
    """Convert previous calendar time to annual quota curves with fractional interpolation."""
    positions = np.arange(CAP + 1) * fraction_of_year
    curves = {"precision_yield": [], "first_hit_yield": []}
    for _, group in previous.groupby("item", sort=True):
        high = group.sort_values([field, DATE], ascending=[False, True])
        hits = high.spike_label.eq(1)
        first_belongs = high.run_id.where(hits).notna() & ~high.run_id.where(hits).duplicated()
        for name, wins in (("precision_yield", hits), ("first_hit_yield", first_belongs)):
            interpolated = np.interp(positions, np.arange(len(high) + 1), np.r_[0, wins.cumsum()])
            curves[name].append(interpolated / fraction_of_year)
    curves = {name: np.stack(values) for name, values in curves.items()}
    curves["blended_yield"] = curves["first_hit_yield"] + .4 * curves["precision_yield"]
    # Mild shrinkage protects sparse early-quarter empirical yield estimates.
    return {name: .65 * values + .35 * values.mean(axis=0) for name, values in curves.items()}


def allocate(previous, score, method, cutoff):
    crops = sorted(previous.item.unique())
    if method == "equal":
        return np.full(len(crops), EQUAL)
    if method == "prevalence":
        counts = previous.groupby("item").spike_label.agg(["sum", "count"]).reindex(crops)
        shrunk = (counts["sum"].to_numpy() + 60 * previous.spike_label.mean()) / (counts["count"].to_numpy() + 60)
        target = np.sqrt(shrunk)
        desired = TOTAL * target / target.sum()
        possible = np.arange(CAP + 1)
        return optimal_quota(-np.square(possible[None, :] - desired[:, None]))
    fraction = (cutoff - pd.Timestamp("2025-01-01")).days / 365
    return optimal_quota(history_curves(previous, score, fraction)[method])


def first_alarms(frame, selected):
    return frame.loc[selected & frame.spike_label.eq(1)].groupby(["item", "run_id"])[DATE].min()


def difference(frame, candidate, original):
    old, new = (first_alarms(frame, selected) for selected in (original, candidate))
    intersection = old.index.intersection(new.index)
    delta = (new.loc[intersection] - old.loc[intersection]).dt.days
    return {"retained_episodes": len(intersection), "lost_episodes": len(old.index.difference(new.index)),
            "gained_episodes": len(new.index.difference(old.index)), "earlier": int(delta.lt(0).sum()),
            "unchanged": int(delta.eq(0).sum()), "later": int(delta.gt(0).sum())}


def main():
    OUT.mkdir(exist_ok=True)
    sources, folds, records, stored = [], [], [], []
    valid = load("validation", sources)
    assert (len(valid), valid.spike_label.sum()) == (1191, 133)
    crops = sorted(valid.item.unique())
    locks = {}
    for field in SCORE:
        fold_alarms = {method: np.zeros(len(valid), dtype=bool) for method in METHODS}
        template = valid[DATE].ge(FOLDS[0]).to_numpy()
        for index, (start, stop) in enumerate(zip(FOLDS[:-1], FOLDS[1:], strict=True)):
            past = valid.loc[valid.resolved_at.lt(start)]
            ii = np.flatnonzero(valid[DATE].ge(start) & valid[DATE].lt(stop))
            query = valid.iloc[ii].reset_index(drop=True)
            assert past.resolved_at.max() < query[DATE].min()
            for method in METHODS:
                annual = allocate(past, field, method, start)
                partial = largest_remainder(annual, 29, index)
                alerts = fixed_count(query, query[field].to_numpy(), dict(zip(crops, partial, strict=True)))
                fold_alarms[method][ii] = alerts
                folds.append({"source": field, "rule": method, "fold": str(start.date()),
                              "train_n": len(past), "test_n": len(query), "alert_n": int(alerts.sum()),
                              "tp": int((query.spike_label.eq(1) & alerts).sum()),
                              "episodes": len(first_alarms(query, alerts)),
                              **dict(zip(crops, partial, strict=True))})
        held = valid.loc[template].reset_index(drop=True)
        stats = {}
        for name, active in fold_alarms.items():
            s = summarize(held, held[field].to_numpy(), active[template],
                          source=field, rule=name, split="validation_oof")
            records.extend(s)
            stats[name] = (s[0]["detected"], s[0]["tp"])
        winner = max((n for n in METHODS if stats[n][1] >= stats["equal"][1]), key=stats.__getitem__)
        unrestricted = max(METHODS, key=stats.__getitem__)
        year_end = pd.Timestamp("2026-01-01")
        quotas = {rule: dict(zip(crops, allocate(valid, field, rule, year_end).tolist(), strict=True)) for rule in METHODS}
        locks[field] = {"selected": winner, "selected_episode_only": unrestricted,
                        "quotas": quotas, "oof_detected_and_tp": {k: [int(n) for n in v] for k, v in stats.items()}}
    protocol = {
        "design": "Retrospective fixed total 116 per source. Annual crop floor 14 cap 44. Within crop, rank by score then earlier issue date.",
        "selection": "2025 forecast-origins April through December, expanding quarterly. Train with actual target-date resolved before each quarter, spend 29 alerts per quarter by annual-share quotas. Select maximal distinct true episodes among those retaining equal-baseline matched alert count, then maximal TP, then preset method order equal first. Record an exploratory no-retention screen too.",
        "prevalence": "square root of crop spike fraction after shrinkage by 60 global-prior rows, rounded with discrete range constraints",
        "yield": "rank past within crop; cumulative historical hits or first hits over quota-scaled prior fractions. Use 65% empirical crop curve and 35% crop-average curve. Blend first-hit yield plus 0.4 times TP yield.",
        "conservative": "Same long, weather+diff direct NeuralProphet five seed score mean minus 0.5 population standard deviations, chosen previously by 2025 AP.",
        "reference": "same four crops and 1,099 test origins with exact t+7 prices, 126 spikes in 54 episodes; previously examined period",
        "locks": locks, "validation_sources": sources.copy(), "script_sha256": hash_file(Path(__file__)),
    }
    (OUT / "protocol_2025_lock.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")
    test = load("test", sources)
    assert (len(test), test.spike_label.sum(), len(first_alarms(test, np.ones(len(test), bool)))) == (1099, 126, 54)
    original_alerts = pd.read_csv(SOURCE / str(SEEDS.start) / "direct/neuralprophet/long/both/predictions.csv",
                                  parse_dates=KEYS[1:]).sort_values(KEYS, ignore_index=True)
    comparable = test[KEYS].merge(original_alerts[KEYS + ["alert"]], on=KEYS, validate="one_to_one")
    base_tp = int((comparable.alert & test.spike_label.eq(1)).sum())
    assert (int(comparable.alert.sum()), base_tp) == (179, 59)
    deltas = []
    for source, method in product(SCORE, METHODS):
        values = test[source].to_numpy()
        equal = fixed_count(test, values, locks[source]["quotas"]["equal"])
        quota = locks[source]["quotas"][method]
        decisions = fixed_count(test, values, quota)
        assert sum(quota.values()) == decisions.sum() == TOTAL and all(FLOOR <= q <= CAP for q in quota.values())
        records.extend(summarize(test, values, decisions, source=source, rule=method, split="test"))
        stored.append(test[CHECK].assign(source=source, rule=method, score=values, alert=decisions,
                                        equal_alert=equal))
        deltas.append({"source": source, "rule": method, **quota, **difference(test, decisions, equal)})
    final = pd.DataFrame(records)
    final.to_csv(OUT / "metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(folds).to_csv(OUT / "cv_folds.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(deltas).to_csv(OUT / "episode_changes.csv", index=False, encoding="utf-8-sig")
    pd.concat(stored, ignore_index=True).to_csv(OUT / "test_predictions.csv", index=False, encoding="utf-8-sig")
    (OUT / "source_manifest.json").write_text(json.dumps(sources, ensure_ascii=False, indent=2), encoding="utf-8")
    print(final.loc[final.item.eq("전체"), ["source", "split", "rule", "ap", "f1", "alerts", "tp", "fp", "detected"]].to_string(index=False))
    print(json.dumps(locks, ensure_ascii=False))


if __name__ == "__main__":
    main()
