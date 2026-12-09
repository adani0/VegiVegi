"""Annual out-of-time tests for recent-high-gated exact-seven-day spike models."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
import json
import os
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "2")

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from build_exact7_price_diff_panel import DIFF_COLUMNS, PANEL, PRICE, load_diff_panel
from evaluate_exact7_matched_alert_budget import BLOCK_DAYS, DRAWS, resample_weights
from fv2_next_score_ensemble import (
    DATE, KEYS, ROOT, fixed_count, hash_file, label_scores, summarize, threshold_alert,
    validation_thresholds, weighted_metrics,
)
from fv2_next_crop_budget import difference

OUT = ROOT / "model_results/fv2_next_regime_gated"
ARCHIVE = ROOT / "model_results/four_crop_exact7_frozen_paper_v01/rolling_predictions.csv"
DIRECT = ROOT / "model_results/four_crop_exact7_factorial_direct_v01"
NP_SCORE = DIRECT / "neuralprophet/long/both"
FIXED_SPINE = DIRECT / "arima/long/both"
LABELS = ["origin_price", "actual_price", "spike_label", "run_id"]
COLUMNS = [*KEYS, *LABELS]
YEARS = (2022, 2023, 2024, 2025)
HORIZON = 7
CUT = np.log1p(.20)
WEATHER = ("temp_mean_c_mean_7d_lag3", "rain_reported_sum_7d_lag3")
GAP = "required_log_gain_above_prior28"
REGIME = "must_exceed_prior28"
BENCHMARK = "fv2_neuralprophet_direct"


@dataclass(frozen=True)
class Candidate:
    family: str
    level: float
    mode: str

    @property
    def name(self):
        return f"{self.family}_{self.level:g}_{self.mode}"


CANDIDATES = (
    Candidate("gnb", .01, "pooled_gap"),
    *tuple(Candidate(family, level, mode)
           for (family, levels), mode in product(
               (("logistic", (.12, .6)), ("hist_boost", (7, 15)), ("conditional_forest", (20, 42))),
               ("pooled_gap", "gated"))
           for level in levels),
    Candidate("logistic", .12, "pooled_no_gap"),
    Candidate("hist_boost", 7, "pooled_no_gap"),
    Candidate("conditional_forest", 20, "pooled_no_gap"),
)


def build():
    panel, manifest = load_diff_panel()
    frame = panel.rename(columns={"target_date": "resolved_at"}).sort_values(["item", DATE], ignore_index=True)
    frame["origin_price"] = frame[PRICE]
    frame["actual_price"] = frame.target_price
    frame["spike_label"] = frame.actual_price.ge(1.2 * frame.origin_price).astype(int)
    frame["log_return"] = np.log(frame.actual_price / frame.origin_price)
    frame["log_price"] = np.log(frame.origin_price)
    frame["log_volume"] = np.log1p(frame["거래물량_kg"])
    price = frame.groupby("item", sort=False).log_price
    prior28 = price.transform(lambda series: series.shift().rolling(28).max())
    frame[GAP] = CUT + frame.log_price - prior28
    frame[REGIME] = frame[GAP].gt(0).astype(int)
    frame["prior28_start"] = frame.groupby("item", sort=False)[DATE].shift(28)
    # The gate is unknown only at the start of the source panel, before the warm-up.
    known = prior28.notna()
    assert (frame.loc[known, "prior28_start"] < frame.loc[known, DATE]).all()
    np.testing.assert_array_equal(frame.loc[known, REGIME], (1.2 * frame.loc[known, PRICE] > np.exp(prior28[known])).astype(int))
    features = {f"log_change_{k}": frame.log_price - price.shift(k) for k in (1, 2, 3, 5, 7, 14, 21, 27)}
    step = features["log_change_1"].groupby(frame.item, sort=False)
    for window in (7, 14, 28):
        for label, fn in (("high", "max"), ("low", "min"), ("mean", "mean")):
            point = getattr(price.rolling(window), fn)().droplevel(0).reindex(frame.index)
            features[f"distance_{label}_{window}"] = frame.log_price - point
        features[f"volatility_{window}"] = step.rolling(window - 1).std().droplevel(0).reindex(frame.index)
    calendar = 2 * np.pi * (frame[DATE].dt.dayofyear - 1) / 365.2425
    day = 2 * np.pi * frame[DATE].dt.dayofweek / 7
    features.update(calendar_sin=np.sin(calendar), calendar_cos=np.cos(calendar),
                    week_sin=np.sin(day), week_cos=np.cos(day))
    encoded = pd.get_dummies(frame.item, prefix="crop", dtype=float)
    frame = pd.concat([frame, pd.DataFrame(features), encoded], axis=1)
    fields = ["log_price", *features, *WEATHER, *DIFF_COLUMNS, *encoded]
    frame = frame.loc[frame.actual_price.notna() & known].copy()
    assert np.isfinite(frame[[*fields, GAP, REGIME, "log_return"]]).all().all()
    assert (frame.resolved_at - frame[DATE]).dt.days.eq(HORIZON).all()
    return frame, fields, manifest


def read_spine(path):
    return pd.read_csv(path, usecols=COLUMNS, float_precision="round_trip", parse_dates=KEYS[1:])


def attach(base, locked):
    locked = locked.sort_values(KEYS, ignore_index=True)
    assert not locked.duplicated(KEYS[:2]).any()
    joined = locked[KEYS + ["run_id"]].merge(base, on=KEYS, validate="one_to_one", how="left")
    np.testing.assert_array_equal(joined.spike_label, locked.spike_label)
    for col in ("origin_price", "actual_price"):
        np.testing.assert_allclose(joined[col], locked[col], rtol=0, atol=1.e-8)
    return joined


def historical_held(base):
    archive = read_spine(ARCHIVE)
    archive = archive.loc[archive[DATE].dt.year.isin(YEARS[:-1]) & archive.resolved_at.lt("2026-01-01")]
    locked = read_spine(FIXED_SPINE / "validation_raw.csv")
    assert (len(locked), int(locked.spike_label.sum())) == (1191, 133)
    known = attach(base, pd.concat([archive, locked], ignore_index=True))
    assert tuple(sorted(known[DATE].dt.year.unique())) == YEARS
    return known


def model_scores(cand, train, query, fields):
    x, z = train[fields].to_numpy(), query[fields].to_numpy()
    y = train.spike_label.to_numpy()
    assert len(train) > 100 and 0 < y.sum() < len(y)
    if cand.family == "gnb":
        gaussian = make_pipeline(StandardScaler(), GaussianNB(var_smoothing=cand.level))
        return gaussian.fit(x, y).predict_proba(z)[:, 1]
    if cand.family == "logistic":
        linear = make_pipeline(StandardScaler(), LogisticRegression(C=cand.level, max_iter=1000))
        return linear.fit(x, y).predict_proba(z)[:, 1]
    if cand.family == "hist_boost":
        binary = HistGradientBoostingClassifier(
            max_iter=100, max_leaf_nodes=int(cand.level), min_samples_leaf=40, learning_rate=.045,
            l2_regularization=2., early_stopping=False, random_state=3017,
        )
        return binary.fit(x, y).predict_proba(z)[:, 1]
    assert cand.family == "conditional_forest"
    forest = ExtraTreesRegressor(n_estimators=56, min_samples_leaf=int(cand.level),
                                 max_features=.75, n_jobs=2, random_state=3017)
    forest.fit(x, train.log_return.to_numpy())
    average = y.mean()
    probability = np.zeros(len(query))
    for estimator in forest.estimators_:
        fit_leaf = estimator.apply(x)
        occupancy = np.bincount(fit_leaf, minlength=estimator.tree_.node_count)
        count = np.bincount(fit_leaf, weights=y, minlength=estimator.tree_.node_count)
        survival = (count + 8 * average) / (occupancy + 8)
        probability += survival[estimator.apply(z)]
    return probability / len(forest.estimators_)


def predict(cand, train, query, base):
    fields = list(base)
    if cand.mode != "pooled_no_gap":
        fields.extend([GAP, REGIME])
    if cand.mode != "gated":
        score = model_scores(cand, train, query, fields)
    else:
        score = np.empty(len(query))
        for regime in (0, 1):
            chosen = query[REGIME].eq(regime).to_numpy()
            # Two independently fit models with disjoint training subsets.
            score[chosen] = model_scores(cand, train.loc[train[REGIME].eq(regime)], query.loc[chosen], fields)
    assert np.isfinite(score).all()
    return score


def incumbent_scores(held, split):
    path = NP_SCORE / f"{split}_raw.csv"
    raw = pd.read_csv(path, parse_dates=KEYS[1:], float_precision="round_trip")
    overlay = held[COLUMNS].merge(raw[KEYS + ["score", "spike_label", "run_id"]],
                                  on=KEYS, validate="one_to_one", suffixes=("", "_check"))
    np.testing.assert_array_equal(overlay.spike_label, overlay.spike_label_check)
    np.testing.assert_array_equal(overlay.run_id, overlay.run_id_check)
    return overlay.score.to_numpy()


def crop_year_differences(frame, reports, records):
    for year, year_records in reports.items():
        held = frame.loc[frame[DATE].dt.year.eq(year)].reset_index(drop=True)
        for first, second in product(CANDIDATES, CANDIDATES):
            if first.mode != "gated" or second.mode != "pooled_gap":
                continue
            if (first.family, first.level) != (second.family, second.level):
                continue
            a, b = year_records[first.name], year_records[second.name]
            for regime in (0, 1):
                ix = held[REGIME].eq(regime).to_numpy()
                y = held.spike_label.to_numpy()[ix]
                records.append({"year": year, "family": first.family, "param": first.level, "regime": regime,
                                "n": int(ix.sum()), "positives": int(y.sum()),
                                "ap_gated": average_precision_score(y, a[ix]),
                                "ap_pooled_gap": average_precision_score(y, b[ix])})


def main():
    OUT.mkdir(exist_ok=True)
    panel, fields, manifest = build()
    historical = historical_held(panel)
    fold_records, score_records, regime_records, past, cuts = [], [], [], {}, {}
    lock_fields = COLUMNS + [GAP, REGIME]
    for year in YEARS:
        boundary = pd.Timestamp(f"{year}-01-01")
        fit = panel.loc[panel.resolved_at.lt(boundary)]
        held = historical.loc[historical[DATE].dt.year.eq(year)].reset_index(drop=True)
        assert fit.resolved_at.max() < boundary <= held[DATE].min()
        past[year] = {cand.name: predict(cand, fit, held, fields) for cand in CANDIDATES}
        if year == 2025:
            past[year][BENCHMARK] = incumbent_scores(held, "validation")
        for name, score in past[year].items():
            ap, macro = label_scores(held, score)
            fold_records.append({"candidate": name, "year": year, "train_n": len(fit), "n": len(held),
                                 "events": int(held.spike_label.sum()), "ap": ap, "macro_ap": macro,
                                 "latest_train_target": str(fit.resolved_at.max().date())})
            score_records.append(held[lock_fields].assign(candidate=name, year=year, score=score))
            if year == 2025:
                cuts[name] = validation_thresholds(held, score)
        print("rolled", year, len(fit), len(held), int(held.spike_label.sum()), flush=True)
    summary = pd.DataFrame(fold_records)
    selector = (summary.loc[summary.candidate.ne(BENCHMARK)].groupby("candidate", sort=False).macro_ap.mean())
    chosen = selector.idxmax()
    selection = {}
    for family, mode in dict.fromkeys((c.family, c.mode) for c in CANDIDATES):
        candidates = [c.name for c in CANDIDATES if c.family == family and c.mode == mode]
        selection[f"{family}:{mode}"] = selector.reindex(candidates).idxmax()
    crop_year_differences(historical, past, regime_records)
    guessed = historical.loc[historical[DATE].dt.year.eq(2025)]
    quotas = {crop: len(rows) // 10 for crop, rows in guessed.groupby("item")}
    assert sum(quotas.values()) == 116
    protocol = {
        "source": str(PANEL.relative_to(ROOT)), "panel_sha256": manifest["sha256"],
        "historical_spine": str(ARCHIVE.relative_to(ROOT)), "historical_spine_sha256": hash_file(ARCHIVE),
        "validation_spine_sha256": hash_file(FIXED_SPINE / "validation_raw.csv"),
        "incumbent_validation_sha256": hash_file(NP_SCORE / "validation_raw.csv"),
        "gate": "log(1.20) + log(P_t) - max log(P) over previous 28 actual trade observations, excluding t. Positive=new high required.",
        "same_data": "All new candidates use the same training rows and base features. Every gated pair compares two disjoint fits against one pooled fit that observes the same gap and regime indicator.",
        "base_features": fields, "add_gate": [GAP, REGIME],
        "objective": "Maximize 2022-25 unweighted mean across years of crop-macro AP; choose one separately per family and regime treatment too.",
        "year_controls": "Before each year fit expanding history strictly on targets resolved before Jan 1. 2025 validation matches the manuscript; NP historical 2022–24 resides in a separate exact-repeat script if completed.",
        "operational_threshold": "Crop cutoff at 10% of historical negatives, strictly greater than the (floor(0.10*n0)+1)st largest negative in full 2025, then transfer unchanged to 2026.",
        "fixed_count": "Top 29 scores per crop among eligible 2026 rows, earlier issue date on ties; retrospective.",
        "cohort_early_rows": "Candidate model training has one extra observation warm-up to compute the strict prior-28 maximum.",
        "selection": selection, "chosen": chosen, "historical_mean_macro_ap": selector.to_dict(),
        "thresholds_2025": cuts, "quotas": quotas, "script_sha256": hash_file(Path(__file__)),
        "versions": {"numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__},
    }
    (OUT / "protocol_2025_lock.json").write_text(json.dumps(protocol, indent=2, ensure_ascii=False), encoding="utf-8")
    summary.to_csv(OUT / "annual_2022_2025.csv", index=False, encoding="utf-8-sig")
    pd.concat(score_records, ignore_index=True).to_csv(OUT / "pre2026_predictions.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(regime_records).to_csv(OUT / "pre2026_paired_regime_ap.csv", index=False, encoding="utf-8-sig")
    print("locked", chosen, float(selector[chosen]), "families", selection, flush=True)

    test = attach(panel, read_spine(FIXED_SPINE / "test_raw.csv"))
    assert (len(test), int(test.spike_label.sum())) == (1099, 126)
    assert len(test.loc[test.spike_label.eq(1), ["item", "run_id"]].drop_duplicates()) == 54
    train = panel.loc[panel.resolved_at.lt("2026-01-01")]
    assert train.resolved_at.max() < test[DATE].min()
    scores = {cand.name: predict(cand, train, test, fields) for cand in CANDIDATES}
    scores[BENCHMARK] = incumbent_scores(test, "test")
    rows, stored, breakdown, compare = [], [], [], []
    operational = {name: threshold_alert(test, score, cuts[name]) for name, score in scores.items()}
    fixed = {name: fixed_count(test, score, quotas) for name, score in scores.items()}
    assert (int(operational[BENCHMARK].sum()), int((operational[BENCHMARK] & test.spike_label.eq(1)).sum())) == (179, 59)
    for name, score in scores.items():
        stored.append(test[lock_fields].assign(candidate=name, score=score,
                                               alert_static=operational[name], alert_top116=fixed[name]))
        for label, alarms in (("operational_2025_cut", operational[name]), ("top116", fixed[name])):
            rows.extend(summarize(test, score, alarms, candidate=name, policy=label))
            compare.append({"candidate": name, "policy": label, **difference(
                test, alarms, operational[BENCHMARK] if label == "operational_2025_cut" else fixed[BENCHMARK])})
            for regime in (0, 1):
                selected = test[REGIME].eq(regime).to_numpy()
                y = test.spike_label.eq(1).to_numpy()
                subset = test.loc[selected & alarms & y, ["item", "run_id"]]
                breakdown.append({"candidate": name, "policy": label, "regime": regime,
                                  "n": int(selected.sum()), "positives": int((selected & y).sum()),
                                  "ap": average_precision_score(y[selected], score[selected]),
                                  "alerts": int((selected & alarms).sum()), "tp": int((selected & alarms & y).sum()),
                                  "fp": int((selected & alarms & ~y).sum()),
                                  "detected_with_origin_in_regime": len(subset.drop_duplicates())})
    draws, blocks = resample_weights(test, DRAWS)
    pairs = [(chosen, BENCHMARK)]
    for family in ("logistic", "hist_boost", "conditional_forest"):
        gated_name = selection[f"{family}:gated"]
        matched = gated_name.replace("_gated", "_pooled_gap")
        pairs.append((gated_name, matched))
    stats = {name: weighted_metrics(test, scores[name], operational[name], quotas, draws)
             for name in dict.fromkeys(name for pair in pairs for name in pair)}
    intervals = []
    for name, reference in pairs:
        for metric in stats[name]:
            low, high = np.nanquantile(stats[name][metric] - stats[reference][metric], [.025, .975])
            intervals.append(dict(candidate=name, reference=reference, metric=metric, lo95=low, hi95=high,
                                  draws=DRAWS, block_days=BLOCK_DAYS, blocks=blocks))
    output = pd.DataFrame(rows)
    output.to_csv(OUT / "test_metrics.csv", index=False, encoding="utf-8-sig")
    pd.concat(stored, ignore_index=True).to_csv(OUT / "test_predictions.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(breakdown).to_csv(OUT / "test_regimes.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(compare).to_csv(OUT / "episode_changes_vs_np.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(intervals).to_csv(OUT / "test_bootstrap.csv", index=False, encoding="utf-8-sig")
    print(output.loc[output.item.eq("전체") & output.candidate.isin([chosen, BENCHMARK, *selection.values()]),
                     ["candidate", "policy", "ap", "macro_ap", "f1", "alerts", "tp", "fp", "detected"]].to_string(index=False))


if __name__ == "__main__":
    main()
