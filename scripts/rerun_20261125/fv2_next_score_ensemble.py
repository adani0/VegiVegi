"""Fit score-level ensembles on blocked 2025 validation and replay fixed exact-7 forecasts."""
from __future__ import annotations

import argparse
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score


from evaluate_exact7_matched_alert_budget import (
    BLOCK_DAYS, DRAWS, KEYS, MODELS, ROOT, resample_weights, top_budget,
)

DATE = KEYS[1]
SOURCES = {
    "price": ROOT / "model_results/four_crop_exact7_factorial_v01",
    "direct": ROOT / "model_results/four_crop_exact7_factorial_direct_v01",
}
OUT = ROOT / "model_results/fv2_next_score_ensemble"
ARMS = ("base", "weather", "diff", "both")
HISTORIES = ("short", "long")
FOLDS = pd.to_datetime(["2025-04-01", "2025-07-01", "2025-10-01", "2026-01-01"])
CANDIDATES = (
    "best_single_oof", "best_single_per_crop", "all_rank_mean",
    "price_rank_mean", "direct_rank_mean", "top4_family_rank_mean",
    "family_ap_weighted_rank", "rank_logistic_c0.03", "rank_logistic_c0.3",
    "rank_logistic_c3", "robust_logistic_c0.3", "nonnegative_rank_logistic",
)
BENCHMARKS = (
    ("direct", "arima", "long", "both"),
    ("direct", "neuralprophet", "long", "both"),
    ("price", "neuralprophet", "long", "both"),
)


def hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_panel(name, source_audit):
    reference = None
    streams = {}
    for route, model, period, arm in product(SOURCES, MODELS, HISTORIES, ARMS):
        directory = SOURCES[route] / model / period / arm
        path = directory / name
        frame = pd.read_csv(path, parse_dates=KEYS[1:], float_precision="round_trip")
        frame = frame.sort_values(KEYS, ignore_index=True)
        cols = [*KEYS, "origin_price", "actual_price", "spike_label", "run_id"]
        if reference is None:
            reference = frame[cols]
            assert not reference.duplicated(KEYS[:2]).any()
            assert (reference.resolved_at - reference[DATE]).eq(pd.Timedelta(days=7)).all()
            assert reference.spike_label.eq(reference.actual_price.ge(1.2 * reference.origin_price)).all()
        else:
            pd.testing.assert_frame_equal(reference, frame[cols], check_exact=False, rtol=0, atol=1e-8)
        score = frame.forecast / frame.origin_price - 1 if route == "price" and name == "validation_raw.csv" else frame.score
        assert np.isfinite(score).all()
        streams[(route, model, period, arm)] = score.to_numpy(copy=True)
        source_audit.append({"path": str(path.relative_to(ROOT)), "sha256": hash_file(path)})
    matrix = pd.DataFrame(streams)
    matrix.columns = matrix.columns.set_names(["route", "model", "period", "arm"])
    return reference, matrix


def training_transforms(train, train_x, target, target_x, kind):
    """Score scalers are fit separately by crop using only earlier validation rows."""
    a, z = np.empty_like(train_x), np.empty_like(target_x)
    for crop in sorted(train.item.unique()):
        ii = train.item.eq(crop).to_numpy()
        jj = target.item.eq(crop).to_numpy()
        source = train_x[ii]
        if kind == "robust":
            q1, center, q3 = np.quantile(source, [.25, .50, .75], axis=0)
            denom = q3 - q1
            denom = np.where(denom > 0, denom, np.maximum(source.std(axis=0), 1e-9))
            a[ii] = np.clip((source - center) / denom, -8, 8)
            z[jj] = np.clip((target_x[jj] - center) / denom, -8, 8)
            continue
        for col, sample in enumerate(source.T):
            sorted_sample = np.sort(sample)
            for values, dest, subset in ((source[:, col], a, ii), (target_x[jj, col], z, jj)):
                left = np.searchsorted(sorted_sample, values, side="left")
                right = np.searchsorted(sorted_sample, values, side="right")
                dest[subset, col] = (left + right + 1) / (2 * (len(sample) + 1))
    return a, z


def best_columns(train, matrix, columns):
    best = {}
    y = train.spike_label.to_numpy()
    groups = {family: np.flatnonzero(columns.get_level_values("model") == family) for family in MODELS}
    groups_with_events = [ii for ii in train.groupby("item").indices.values() if y[ii].any()]
    fallback = None
    for crop in sorted(train.item.unique()):
        mask = train.item.eq(crop).to_numpy()
        if y[mask].any():
            aps = np.array([average_precision_score(y[mask], column[mask]) for column in matrix.T])
        else:
            # No within-crop AP can be estimated before the first resolved spike.
            if fallback is None:
                fallback = np.array([
                    np.mean([average_precision_score(y[ii], column[ii]) for ii in groups_with_events])
                    for column in matrix.T
                ])
            aps = fallback
        family_best = [ii[np.argmax(aps[ii])] for ii in groups.values() if ii.size]
        family_best = sorted(family_best, key=lambda col: (-aps[col], col))
        best[crop] = aps, family_best, np.argmax(aps), float(y[mask].mean())
    return best


def logistic_scores(train, target, a, z, c, nonnegative=False):
    a_crop = pd.get_dummies(train.item, dtype=float)
    z_crop = pd.get_dummies(target.item, dtype=float).reindex(columns=a_crop.columns, fill_value=0.0)
    x = np.column_stack([a, a_crop])
    future = np.column_stack([z, z_crop])
    y = train.spike_label.to_numpy()
    if nonnegative:
        score_columns = a.shape[1]
        penalty = np.r_[np.full(score_columns, 1 / c), np.full(a_crop.shape[1], .05)]

        def objective(beta):
            eta = x @ beta
            loss = np.logaddexp(0, eta) - y * eta
            value = loss.sum() + .5 * np.dot(penalty * beta, beta)
            return value, x.T @ (expit(eta) - y) + penalty * beta

        bounds = [(0, None)] * score_columns + [(None, None)] * a_crop.shape[1]
        fit = minimize(objective, np.zeros(x.shape[1]), jac=True, bounds=bounds, method="L-BFGS-B")
        if not fit.success:
            raise RuntimeError(f"Nonnegative logistic optimization failed: {fit.message}")
        return expit(future @ fit.x), fit.x
    fit = LogisticRegression(C=c, max_iter=2500).fit(x, y)
    return fit.predict_proba(future)[:, 1], fit.coef_[0]


def score_candidates(train, train_x, target, target_x, columns, global_column, phase, scope):
    output = {"best_single_oof": target_x[:, global_column]}
    details = []
    train_rank, target_rank = training_transforms(train, train_x, target, target_x, "rank")
    route = columns.get_level_values("route")
    output["all_rank_mean"] = target_rank.mean(axis=1)
    output["price_rank_mean"] = target_rank[:, route == "price"].mean(axis=1)
    output["direct_rank_mean"] = target_rank[:, route == "direct"].mean(axis=1)
    local_names = ("best_single_per_crop", "top4_family_rank_mean", "family_ap_weighted_rank")
    output.update({name: np.empty(len(target)) for name in local_names})
    for crop, (aps, family, top_one, prevalence) in best_columns(train, train_x, columns).items():
        jj = target.item.eq(crop).to_numpy()
        for name, selected, weight in (
            (local_names[0], [top_one], [1.0]),
            (local_names[1], family[:4], np.full(4, .25)),
            (local_names[2], family, np.maximum(aps[family] - prevalence, 0) + .02),
        ):
            weight = np.asarray(weight, dtype=float)
            weight = weight / weight.sum()
            output[name][jj] = target_rank[jj][:, selected] @ weight
            for ix, value in zip(selected, weight, strict=True):
                details.append((scope, phase, name, crop, "|".join(columns[ix]), float(value), float(aps[ix])))
    for c in (.03, .3, 3):
        name = f"rank_logistic_c{c}"
        output[name], coef = logistic_scores(train, target, train_rank, target_rank, c)
        for key, value in zip(columns, coef[:len(columns)], strict=True):
            details.append((scope, phase, name, "pooled", "|".join(key), float(value), np.nan))
    a, z = training_transforms(train, train_x, target, target_x, "robust")
    for name, first, second, constrained in (
        ("robust_logistic_c0.3", a, z, False),
        ("nonnegative_rank_logistic", train_rank, target_rank, True),
    ):
        output[name], coef = logistic_scores(train, target, first, second, .3, constrained)
        for key, value in zip(columns, coef[:len(columns)], strict=True):
            details.append((scope, phase, name, "pooled", "|".join(key), float(value), np.nan))
    assert set(output) == set(CANDIDATES)
    return output, details


def label_scores(frame, score):
    y = frame.spike_label
    overall = average_precision_score(y, score)
    per_crop = [
        average_precision_score(y[ii], score[ii])
        for ii in frame.groupby("item").indices.values()
        if y.iloc[ii].any()
    ]
    return overall, float(np.mean(per_crop))


def validation_thresholds(frame, scores):
    result = {}
    for crop, ii in frame.groupby("item").indices.items():
        negatives = scores[ii][frame.spike_label.iloc[ii].eq(0)]
        allowed = len(negatives) // 10
        boundary = np.sort(negatives)[::-1][allowed]
        result[crop] = float(boundary)
        assert (negatives > boundary).sum() <= allowed
    return result


def fixed_count(frame, score, quotas):
    selected = np.zeros(len(frame), dtype=bool)
    order = frame.assign(score=score).sort_values(["item", "score", DATE], ascending=[True, False, True])
    for crop, sub in order.groupby("item"):
        selected[sub.index[:quotas[crop]]] = True
    assert selected.sum() == sum(quotas.values())
    return selected


def threshold_alert(frame, score, cutoffs):
    return score > frame.item.map(cutoffs).to_numpy()


def summarize(frame, score, alert, **info):
    result = []
    overall = np.arange(len(frame))
    for crop, ii in [("전체", overall), *frame.groupby("item").indices.items()]:
        y = frame.spike_label.iloc[ii].eq(1).to_numpy()
        decision = alert[ii]
        tp, fp = (y & decision).sum(), (~y & decision).sum()
        npos = y.sum()
        groups = frame.iloc[ii].loc[y, ["item", "run_id"]]
        detected = frame.iloc[ii].loc[y & decision, ["item", "run_id"]]
        ap = average_precision_score(y, score[ii])
        macro_ap = label_scores(frame, score)[1] if crop == "전체" else ap
        result.append({
            **info, "item": crop, "n": len(ii), "events": npos,
            "ap": ap, "macro_ap": macro_ap, "roc_auc": roc_auc_score(y, score[ii]),
            "alerts": tp + fp, "tp": tp, "fp": fp, "fn": npos - tp, "tn": (~y).sum() - fp,
            "precision": tp / (tp + fp) if tp + fp else 0.0, "recall": tp / npos,
            "f1": 2 * tp / (npos + tp + fp), "fpr": fp / (~y).sum(),
            "episodes": len(groups.drop_duplicates()), "detected": len(detected.drop_duplicates()),
        })
    return result


def validate_scope(frame, matrix, in_scope, scope, weights):
    subset = matrix.loc[:, in_scope]
    x, columns = subset.to_numpy(), subset.columns
    oof_mask = frame[DATE].ge(FOLDS[0]).to_numpy()
    oof_idx = np.flatnonzero(oof_mask)
    oof_frame = frame.iloc[oof_idx].reset_index(drop=True)
    singles = np.array([label_scores(oof_frame, column[oof_idx])[1] for column in x.T])
    global_column = int(np.argmax(singles))
    oof = {name: np.full(len(frame), np.nan) for name in CANDIDATES}
    folds = []
    for fold_start, fold_stop in zip(FOLDS[:-1], FOLDS[1:], strict=True):
        train_idx = np.flatnonzero(frame.resolved_at.lt(fold_start))
        valid_idx = np.flatnonzero(frame[DATE].ge(fold_start) & frame[DATE].lt(fold_stop))
        training = frame.iloc[train_idx].reset_index(drop=True)
        held = frame.iloc[valid_idx].reset_index(drop=True)
        local_aps = [label_scores(training, column[train_idx])[1] for column in x.T]
        # Within each fold the screened single is selected using only its training side.
        fold_column = int(np.argmax(local_aps))
        score, details = score_candidates(
            training, x[train_idx], held, x[valid_idx], columns, fold_column, str(fold_start.date()), scope,
        )
        weights.extend(details)
        weights.append((scope, str(fold_start.date()), "best_single_oof", "all", "|".join(columns[fold_column]), 1.0, local_aps[fold_column]))
        for name, values in score.items():
            oof[name][valid_idx] = values
        for name, values in score.items():
            ap, macro = label_scores(held, values)
            folds.append({"scope": scope, "candidate": name, "holdout_start": str(fold_start.date()),
                          "train_n": len(training), "holdout_n": len(held), "events": int(held.spike_label.sum()),
                          "ap": ap, "macro_ap": macro})
    oof = {name: values[oof_idx] for name, values in oof.items()}
    assert all(np.isfinite(values).all() for values in oof.values())
    # Final identity follows the same selection procedure as the earlier folds.
    full_scores = np.asarray([label_scores(frame, column)[1] for column in x.T])
    screen = int(np.argmax(full_scores))
    oof_ap = {name: label_scores(oof_frame, values)[1] for name, values in oof.items()}
    locked_ensemble = max((n for n in CANDIDATES if not n.startswith("best_single")), key=oof_ap.__getitem__)
    locked_any = max(CANDIDATES, key=oof_ap.__getitem__)
    cuts = {name: validation_thresholds(oof_frame, values) for name, values in oof.items()}
    selection = {
        "scope": scope, "source_columns": len(columns), "selected_ensemble": locked_ensemble,
        "selected_any": locked_any, "selected_single_final": "|".join(columns[screen]),
        "selected_single_macro_ap_full_2025": float(full_scores[screen]),
        "single_full_oof_window_screen": "|".join(columns[global_column]),
        "single_full_oof_window_macro_ap": float(singles[global_column]),
        "oof_macro_ap": oof_ap, "oof_cuts": cuts,
    }
    return selection, oof_frame, oof, folds, screen


def weighted_metrics(frame, score, alerts, quotas, weights):
    y = frame.spike_label.eq(1).to_numpy()
    pos = weights @ y
    rank = np.argsort(-score, kind="stable")
    ends = np.flatnonzero(np.r_[score[rank][1:] != score[rank][:-1], True])
    rows = weights[:, rank]
    tp = (rows * y[rank]).cumsum(axis=1)[:, ends]
    totals = rows.cumsum(axis=1)[:, ends]
    precision = np.divide(tp, totals, out=np.zeros(tp.shape), where=totals > 0)
    numerator = (precision * np.diff(tp, prepend=0, axis=1)).sum(axis=1)
    ap = np.divide(numerator, pos, out=np.full(len(weights), np.nan), where=pos > 0)
    hits = weights @ (y & alerts)
    count = weights @ alerts
    f1 = np.divide(2 * hits, pos + count, out=np.full(len(weights), np.nan), where=pos + count > 0)
    ranked_frame = frame.assign(score=score)
    top_hits = np.zeros(len(weights))
    for crop, ix in frame.groupby("item").indices.items():
        _, h, _ = top_budget(ranked_frame, ix, [quotas[crop]], weights)[quotas[crop]]
        top_hits += h
    return {"ap": ap, "f1_with_cut": f1, "f1_top116": 2 * top_hits / (pos + sum(quotas.values()))}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    audit = []
    ref, val = read_panel("validation_raw.csv", audit)
    assert (len(ref), ref.spike_label.sum()) == (1191, 133)
    assert ref.resolved_at.max() == pd.Timestamp("2025-12-31")
    quotas = {crop: len(ii) // 10 for crop, ii in ref.groupby("item").indices.items()}
    assert set(quotas.values()) == {29} and sum(quotas.values()) == 116
    scopes = {"six_models": val.columns.get_level_values("model") != "timesfm3",
              "seven_models": np.ones(val.shape[1], dtype=bool)}
    metrics, weights, fold_rows, predictions, locks, final_screen = [], [], [], [], {}, {}
    for scope, select in scopes.items():
        lock, oof_frame, oof, folds, screen = validate_scope(ref, val, select, scope, weights)
        locks[scope], final_screen[scope] = lock, screen
        fold_rows.extend(folds)
        for name, scores in oof.items():
            threshold = lock["oof_cuts"][name]
            decision = threshold_alert(oof_frame, scores, threshold)
            metrics.extend(summarize(oof_frame, scores, decision,
                                     scope=scope, split="validation_oof", policy="oof_cut", candidate=name))
            predictions.append(oof_frame.assign(scope=scope, candidate=name, split="validation_oof",
                                                score=scores, alert=decision))
        for benchmark in BENCHMARKS:
            name = "|".join(benchmark)
            chosen = ref[DATE].ge(FOLDS[0]).to_numpy()
            scores = val[benchmark].to_numpy()[chosen]
            lock["oof_cuts"][name] = validation_thresholds(oof_frame, scores)
            lock.setdefault("official_benchmark_cuts", {})[name] = validation_thresholds(ref, val[benchmark].to_numpy())
            metrics.extend(summarize(oof_frame, scores, threshold_alert(oof_frame, scores, lock["oof_cuts"][name]),
                                     scope=scope, split="validation_oof", policy="oof_cut", candidate=name))
    protocol = {
        "purpose": "Exploratory 2025-blocked selection with frozen exact-7 calendar-day 20% labels; 2026 is historically examined.",
        "selection": "Macro AP on pooled 2025 forward-fold scores; ensemble and inclusive winners recorded before test scores are read.",
        "fold": "Train on labels resolved before quarter start; issue dates of each held quarter are scored by that fold model.",
        "candidate_screening": "Fold single-model and top-family picks use earlier 2025 only; final picks use full 2025. In a crop with no earlier positive example, the mean AP of the earlier crops with events determines its fallback weights. Fold-level macro AP averages crops with positives; pooled OOF has positives in all four crops.",
        "calibration": "One upper-10%-of-nonspikes cutoff per crop from Apr-Dec OOF scores, then transfer to refitted 2026 scores. Common window for all candidates. Original benchmarks also reported with the full-2025 cutoff.",
        "fixed_quota": "Top 29 test scores per crop retrospectively, ties go to earlier date. Only 1,099 eligible rows, never uses test labels for ranking. Quota based on full 2025 sample size.",
        "candidate_definitions": {
            "best_single_oof": "Choose single available stream by prior macro AP across the 4 crops.",
            "best_single_per_crop": "Choose a single stream independently by earlier crop AP, convert score to earlier crop ECDF percentile.",
            "all_rank_mean": "Equal weights on crop ECDF ranks of every model/route/input/history.",
            "price_rank_mean": "Equal weights on price route crop ECDF ranks.",
            "direct_rank_mean": "Equal weights on direct route crop ECDF ranks.",
            "top4_family_rank_mean": "Average four best distinct-family streams by prior crop AP; one winning configuration per family.",
            "family_ap_weighted_rank": "Average each family's best crop-AP stream with weights proportional to max(AP-prevalence,0)+0.02.",
            "rank_logistic_c0.03": "Ridge logistic stack on all crop ECDF features and crop intercept indicators.",
            "rank_logistic_c0.3": "Ridge logistic stack on all crop ECDF features and crop intercept indicators.",
            "rank_logistic_c3": "Ridge logistic stack on all crop ECDF features and crop intercept indicators.",
            "robust_logistic_c0.3": "Ridge logistic stack on crop median/IQR scaled scores truncated to +/-8, plus crop indicators.",
            "nonnegative_rank_logistic": "Positive coefficients on ECDF features with L2 penalty, separate crop intercepts.",
        },
        "locks": locks, "quotas": quotas,
        "library_versions": {"numpy": np.__version__, "pandas": pd.__version__, "scikit-learn": sklearn.__version__},
        "validation_sources": audit.copy(), "script_sha256": hash_file(Path(__file__)),
    }
    (out / "locked_2025_rule.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")
    test, test_matrix = read_panel("predictions.csv", audit)
    assert (len(test), test.spike_label.sum()) == (1099, 126)
    assert test[DATE].min() == pd.Timestamp("2026-01-01")
    assert test.loc[test.spike_label.eq(1), ["item", "run_id"]].drop_duplicates().shape[0] == 54
    bootstrap_rows = []
    draw_weights, block_count = resample_weights(test, DRAWS)
    for scope, select in scopes.items():
        lock = locks[scope]
        names = val.columns[select]
        scores, details = score_candidates(
            ref, val.loc[:, select].to_numpy(), test, test_matrix.loc[:, select].to_numpy(),
            names, final_screen[scope], "final_2026", scope,
        )
        weights.extend(details)
        weights.append((scope, "final_2026", "best_single_oof", "all",
                        lock["selected_single_final"], 1.0, lock["selected_single_macro_ap_full_2025"]))
        for benchmark in BENCHMARKS:
            scores["|".join(benchmark)] = test_matrix[benchmark].to_numpy()
        for name, score in scores.items():
            assert np.isfinite(score).all()
            oof_alert = threshold_alert(test, score, lock["oof_cuts"][name])
            count_alert = fixed_count(test, score, quotas)
            for policy, alert in (("oof_cut", oof_alert), ("top116", count_alert)):
                metrics.extend(summarize(test, score, alert, scope=scope, split="test", policy=policy, candidate=name))
            predictions.append(test.assign(scope=scope, candidate=name, split="test",
                                           score=score, alert=oof_alert, alert_top116=count_alert))
            if name in lock["official_benchmark_cuts"]:
                original = threshold_alert(test, score, lock["official_benchmark_cuts"][name])
                route, model, period, arm = name.split("|")
                stored = pd.read_csv(SOURCES[route] / model / period / arm / "predictions.csv",
                                     parse_dates=KEYS[1:]).sort_values(KEYS, ignore_index=True)
                np.testing.assert_array_equal(original, stored.alert.to_numpy())
                metrics.extend(summarize(test, score, original, scope=scope, split="test",
                                         policy="official_full_2025", candidate=name))
        eligible_bootstrap = (
            lock["selected_ensemble"], "best_single_oof", *("|".join(bench) for bench in BENCHMARKS),
        )
        boot = {
            name: weighted_metrics(test, scores[name],
                                   threshold_alert(test, scores[name], lock["oof_cuts"][name]),
                                   quotas, draw_weights)
            for name in eligible_bootstrap
        }
        selected = lock["selected_ensemble"]
        for baseline in eligible_bootstrap[1:]:
            for metric in boot[selected]:
                delta = boot[selected][metric] - boot[baseline][metric]
                low, high = np.nanquantile(delta, [.025, .975])
                bootstrap_rows.append({"scope": scope, "candidate": selected, "baseline": baseline,
                                       "metric": metric, "lo95": low, "hi95": high, "draws": DRAWS,
                                       "block_days": BLOCK_DAYS, "blocks": block_count})
    pd.DataFrame(bootstrap_rows).to_csv(out / "bootstrap.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(metrics).to_csv(out / "metrics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(fold_rows).to_csv(out / "cv_by_fold.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(weights, columns=["scope", "phase", "candidate", "item", "source", "weight_or_coef", "training_ap"]).to_csv(
        out / "weights.csv", index=False, encoding="utf-8-sig")
    pd.concat(predictions, ignore_index=True).to_csv(out / "predictions.csv", index=False, encoding="utf-8-sig")
    (out / "source_manifest.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    result = pd.DataFrame(metrics)
    print(result.loc[result.item.eq("전체"), ["scope", "split", "policy", "candidate", "ap", "macro_ap", "f1",
                                              "alerts", "tp", "fp", "detected"]].to_string(index=False))
    print({scope: {key: lock[key] for key in ("selected_ensemble", "selected_any", "selected_single_final")}
           for scope, lock in locks.items()})


if __name__ == "__main__":
    main()


