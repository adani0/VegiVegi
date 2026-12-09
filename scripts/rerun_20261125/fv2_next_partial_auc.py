"""Matched low-FPR partial-AUC training against BCE and full-pair ranking."""
from __future__ import annotations

import json
import os
from pathlib import Path
from time import perf_counter

for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "2")

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from evaluate_exact7_matched_alert_budget import BLOCK_DAYS, DRAWS, resample_weights
from fv2_next_boosting_families import dataset, history
from fv2_next_crop_budget import difference
from fv2_next_regime_gated import BENCHMARK, COLUMNS, ROOT, incumbent_scores
from fv2_next_regime_gated_high_target import probability_metrics
from fv2_next_score_ensemble import (
    fixed_count, hash_file, label_scores, summarize, threshold_alert, validation_thresholds, weighted_metrics,
)

OUT = ROOT / "model_results/fv2_next_partial_auc"
REFERENCE = "https://proceedings.mlr.press/v28/narasimhan13.html"
MODES = {"bce": None, "bce_full_auc_pair": (1.0, "crop"),
         "bce_pauc10_pooled": (.10, "pool"), "bce_pauc10_pair": (.10, "crop")}
PAIR_STRENGTH = .35
L2 = .012
MAX_FPR = .10


def matrix(train, held, fields):
    a, b = (frame[fields].to_numpy() for frame in (train, held))
    missing = np.isnan(a).any(axis=0)
    center = np.nanmedian(a, axis=0)
    center = np.where(np.isfinite(center), center, 0.)
    x, q = np.where(np.isnan(a), center, a), np.where(np.isnan(b), center, b)
    mean, scale = x.mean(axis=0), np.maximum(x.std(axis=0), 1.e-8)
    values = [(mat - mean) / scale for mat in (x, q)]
    return (np.column_stack([np.ones(len(mat)), standardized.clip(-8., 8.), np.isnan(mat[:, missing])])
            for mat, standardized in zip((a, b), values, strict=True))


def pair_loss(scores, groups, beta):
    penalty = 0.
    derivative = np.zeros(len(scores))
    for positive, negative in groups:
        if beta < 1:
            count = max(1, int(np.ceil(beta * len(negative))))
            rank = np.argpartition(scores[negative], -count)[-count:]
            negative = negative[rank]
        # Smooth logistic ranking: higher-scoring negatives incur larger loss.
        difference = scores[negative][None, :] - scores[positive, None]
        penalty += np.logaddexp(0., difference).mean()
        scaled = expit(difference) / (len(negative) * len(positive))
        derivative[positive] -= scaled.sum(axis=1)
        derivative[negative] += scaled.sum(axis=0)
    return penalty / len(groups), derivative / len(groups)


def fit(train, held, fields):
    x, q = matrix(train, held, fields)
    y = train.spike_label.to_numpy()
    crops = []
    for _, ii in train.groupby("item").indices.items():
        positive, negative = ii[y[ii] == 1], ii[y[ii] == 0]
        assert len(positive) and len(negative)
        crops.append((positive, negative))
    results, records = {}, []
    for choice, control in MODES.items():
        initial = np.zeros(x.shape[1])
        initial[0] = np.log(y.mean()) - np.log1p(-y.mean())
        ridge = np.full(x.shape[1], L2)
        ridge[0] = 0.

        def objective(coefficients):
            scores = x @ coefficients
            risk = np.mean(np.logaddexp(0., scores) - scores * y)
            grad = (expit(scores) - y) / len(y)
            if control is not None:
                beta, grouping = control
                groups = crops if grouping == "crop" else [(np.flatnonzero(y == 1), np.flatnonzero(y == 0))]
                extra, direction = pair_loss(scores, groups, beta)
                risk += PAIR_STRENGTH * extra
                grad += PAIR_STRENGTH * direction
            return risk + .5 * np.dot(ridge * coefficients, coefficients), x.T @ grad + ridge * coefficients

        begin = perf_counter()
        solved = minimize(objective, initial, jac=True, method="L-BFGS-B",
                          options={"maxiter": 120, "maxls": 70, "ftol": 1.e-9, "gtol": 1.e-7})
        if not solved.success:
            # Piecewise top-k objectives can stop on a tie. Finish with deterministic subgradient descent.
            initial = solved.x.copy()
            best = (float(solved.fun), initial.copy())
            for iteration in range(1, 121):
                f, gradient = objective(initial)
                if f < best[0]:
                    best = f, initial.copy()
                initial -= .08 / np.sqrt(iteration) * gradient
            final, solve = best[1], "lbfgs_with_subgradient_finish"
        else:
            final, solve = solved.x, "lbfgs"
        values = expit(q @ final)
        assert np.isfinite(values).all()
        results[choice] = values
        records.append({"candidate": choice, "solve": solve, "optimizer_message": str(solved.message),
                        "iterations": int(solved.nit), "seconds": perf_counter() - begin,
                        "training_rows": len(train), "features": x.shape[1]})
    return results, records


def partial(held, score):
    y = held.spike_label.to_numpy()
    micro = roc_auc_score(y, score, max_fpr=MAX_FPR)
    separate = [roc_auc_score(y[ii], score[ii], max_fpr=MAX_FPR) for ii in held.groupby("item").indices.values()]
    return micro, float(np.mean(separate))


def weighted_partial(labels, score, weights, max_fpr=MAX_FPR):
    order = np.argsort(-score, kind="stable")
    ends = np.flatnonzero(np.r_[score[order][1:] != score[order][:-1], True])
    selected = weights[:, order]
    hit = (selected * labels[order]).cumsum(axis=1)[:, ends]
    negatives = selected.cumsum(axis=1)[:, ends] - hit
    p, n = hit[:, -1], negatives[:, -1]
    tpr = np.divide(hit, p[:, None], where=p[:, None] > 0, out=np.zeros(hit.shape))
    fpr = np.divide(negatives, n[:, None], where=n[:, None] > 0, out=np.zeros(negatives.shape))
    tpr, fpr = np.pad(tpr, ((0, 0), (1, 0))), np.pad(fpr, ((0, 0), (1, 0)))
    widths = np.diff(fpr, axis=1)
    clipped = np.minimum(fpr[:, 1:], max_fpr) - np.minimum(fpr[:, :-1], max_fpr)
    fraction = np.divide(clipped, widths, where=widths > 0, out=np.zeros(widths.shape))
    area = (clipped * (tpr[:, :-1] + .5 * np.diff(tpr, axis=1) * fraction)).sum(axis=1)
    floor = .5 * max_fpr**2
    return np.where(p * n > 0, .5 * (1. + (area - floor) / (max_fpr - floor)), np.nan)


def main():
    OUT.mkdir(exist_ok=True)
    begin = perf_counter()
    panel, columns, digest, _ = dataset()
    annual, archive, runtime = [], [], []
    available = {}
    for year in (2023, 2024, 2025):
        train, hold = history(panel, year)
        available, logs = fit(train, hold, columns)
        runtime.extend({"year": year, **row} for row in logs)
        if year == 2025:
            available[BENCHMARK] = incumbent_scores(hold, "validation")
        prior = hold.item.map(train.groupby("item").spike_label.mean()).to_numpy()
        for name, score in available.items():
            ap, macro = label_scores(hold, score)
            pauc, macro_pauc = partial(hold, score)
            brier = probability_metrics(hold, score, prior)[0]["brier"]
            annual.append({"candidate": name, "year": year, "ap": ap, "macro_ap": macro, "pauc": pauc,
                           "macro_pauc": macro_pauc, "brier": brier, "n": len(hold), "events": int(hold.spike_label.sum())})
            archive.append(hold[COLUMNS].assign(candidate=name, year=year, score=score))
        print("pAUC historical", year, len(hold), flush=True)
    historical = pd.DataFrame(annual)
    scores = historical.loc[historical.candidate.ne(BENCHMARK)]
    chosen = scores.loc[scores.year.eq(2025)].set_index("candidate").macro_pauc.idxmax()
    multi = scores.groupby("candidate", sort=False).macro_pauc.mean().idxmax()
    cut = {name: validation_thresholds(hold, value) for name, value in available.items()}
    quota = {item: len(data) // 10 for item, data in hold.groupby("item")}
    protocol = {
        "reference": REFERENCE,
        "purpose": "A low-FPR objective inspired by top-negative partial ROC risk. Smooth logistic pair loss plus a row-wise BCE term, not reproduction of the SVM solver.",
        "grouping": "Full-batch pair loss across all negatives within crop, top 10% within each crop, or top 10% across all crops. Identical BCE/ridge and linear feature inputs. No batches or random initialization; pair ranking uses only training scores.",
        "target": "Exact 7 days and >=20%, same labels/same prefitted 89 inputs, same logistic link, same L2.",
        "selection": "2025 crop-macro standardized partial AUC on [0,.1]; show three-year winner separately, no changing the rule after 2026.",
        "chosen_2025": chosen, "chosen_avg_2023_25": multi, "thresholds": cut, "quotas": quota,
        "pair_strength": PAIR_STRENGTH, "L2": L2, "code_sha256": hash_file(Path(__file__)),
        "panel_sha256": digest, "report": "Scikit standardized partial AUC, where diagonal ranking is .5.",
    }
    (OUT / "protocol_2025_lock.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")
    historical.to_csv(OUT / "historical_metrics.csv", index=False, encoding="utf-8-sig")
    pd.concat(archive, ignore_index=True).to_csv(OUT / "pre2026_predictions.csv", index=False, encoding="utf-8-sig")
    print("pAUC locked", chosen, multi, flush=True)

    train, hold = history(panel, 2026)
    assert (len(hold), hold.spike_label.sum()) == (1099, 126)
    result, logs = fit(train, hold, columns)
    runtime.extend({"year": 2026, **row} for row in logs)
    result[BENCHMARK] = incumbent_scores(hold, "test")
    prior = hold.item.map(train.groupby("item").spike_label.mean()).to_numpy()
    rows, probability, saved, episodes = [], [], [], []
    y = hold.spike_label.to_numpy()
    weights, blocks = resample_weights(hold, DRAWS)
    bootstrap = {}
    for name, values in result.items():
        operational = threshold_alert(hold, values, cut[name])
        matched = fixed_count(hold, values, quota)
        for policy, decisions in (("cut", operational), ("top116", matched)):
            rows.extend(summarize(hold, values, decisions, candidate=name, policy=policy))
            base = threshold_alert(hold, result[BENCHMARK], cut[BENCHMARK]) if policy == "cut" else fixed_count(
                hold, result[BENCHMARK], quota)
            episodes.append({"candidate": name, "policy": policy, **difference(hold, decisions, base)})
        p_auc, p_macro = partial(hold, values)
        probability.extend({"candidate": name, "pauc": p_auc, "macro_pauc": p_macro, **r}
                           for r in probability_metrics(hold, values, prior))
        saved.append(hold[COLUMNS].assign(candidate=name, score=values, alert=operational, top116=matched))
        bootstrap[name] = weighted_metrics(hold, values, operational, quota, weights)
        bootstrap[name]["pauc"] = weighted_partial(y, values, weights)
        np.testing.assert_allclose(weighted_partial(y, values, np.ones((1, len(y))))[0], p_auc, atol=1.e-12)
    pairs = [("bce_pauc10_pair", "bce"), ("bce_pauc10_pair", "bce_full_auc_pair"),
             ("bce_pauc10_pair", "bce_pauc10_pooled"), (chosen, BENCHMARK)]
    intervals = []
    for first, other in pairs:
        outcomes = {metric: val - bootstrap[other][metric] for metric, val in bootstrap[first].items()}
        error = (result[first] - y) ** 2 - (result[other] - y) ** 2
        outcomes["brier_delta"] = (weights @ error) / weights.sum(axis=1)
        for metric, values in outcomes.items():
            a, b = np.nanquantile(values, [.025, .975])
            intervals.append({"candidate": first, "baseline": other, "metric": metric, "lo95": a, "hi95": b,
                              "draws": DRAWS, "blocks": blocks, "block_days": BLOCK_DAYS})
    tab = pd.DataFrame(rows)
    for name, table in (("test_metrics", tab), ("test_calibration_pauc", probability), ("test_bootstrap", intervals),
                        ("episode_changes", episodes), ("runtime", runtime)):
        pd.DataFrame(table).to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8-sig")
    pd.concat(saved, ignore_index=True).to_csv(OUT / "test_predictions.csv", index=False, encoding="utf-8-sig")
    print(tab.loc[tab.item.eq("전체"), ["candidate", "policy", "ap", "macro_ap", "f1", "alerts", "tp", "fp",
                                        "detected"]].to_string(index=False))
    print(pd.DataFrame(probability).loc[lambda f: f.item.eq("전체"),
                                       ["candidate", "pauc", "macro_pauc", "brier"]].to_string(index=False))
    print("elapsed seconds", round(perf_counter() - begin, 2), flush=True)


if __name__ == "__main__":
    main()

