"""Match crop-grouped and pooled low-FPR pair losses using a smooth upper-tail term."""
from __future__ import annotations

import json
from pathlib import Path
from time import perf_counter

from fv2_next_partial_auc import (
    BLOCK_DAYS, DRAWS, L2, OUT as MAIN, REFERENCE, difference, fixed_count,
    hash_file, label_scores, matrix, partial, probability_metrics, resample_weights,
    summarize, threshold_alert, validation_thresholds, weighted_metrics, weighted_partial,
)
from fv2_next_boosting_families import DATE, dataset, history
from fv2_next_regime_gated import BENCHMARK, COLUMNS

import numpy as np
import pandas as pd
from scipy.optimize import check_grad, minimize
from scipy.special import expit

OUT = MAIN / "smooth_tail"
BETA = .10
TEMP = .025
TAIL_REFERENCE = "https://doi.org/10.21314/jor.2000.038"
MODES = {"smooth_group_07": ("crop", .07), "smooth_pool_07": ("pool", .07),
         "smooth_group_35": ("crop", .35), "smooth_pool_35": ("pool", .35)}
CONTROLS = ["bce", "bce_full_auc_pair", "bce_pauc10_pair", "bce_pauc10_pooled", BENCHMARK]


def smooth_group(scores, positive, negative, location):
    denominator = BETA * len(negative)
    value, count = 0., 0.
    direction = np.zeros(len(scores))
    for start in range(0, len(negative), 256):
        indices = negative[start:start + 256]
        d = scores[indices][None, :] - scores[positive, None]
        mean_loss = np.logaddexp(0., d).mean(axis=0)
        scaled_loss = (mean_loss - location) / TEMP
        membership = expit(scaled_loss)
        value += np.logaddexp(0., scaled_loss).sum()
        count += membership.sum()
        weighted = expit(d) * (membership / (len(positive) * denominator))[None, :]
        direction[positive] -= weighted.sum(axis=1)
        direction[indices] += weighted.sum(axis=0)
    return location + TEMP * value / denominator, direction, 1. - count / denominator


def check_derivative():
    rng = np.random.default_rng(812)
    scores = rng.normal(0., .3, 70)
    y = np.r_[np.ones(20), np.zeros(50)]
    positive, negative = np.flatnonzero(y), np.flatnonzero(y == 0)

    def value(location):
        return smooth_group(location[:-1], positive, negative, location[-1])

    error = check_grad(lambda b: value(b)[0], lambda b: np.r_[value(b)[1], value(b)[2]],
                       np.r_[scores, .80])
    assert error < 1.e-5, error
    return error


def fit(train, held, fields):
    x, q = matrix(train, held, fields)
    y = train.spike_label.to_numpy()
    groups = {"crop": [(ii[y[ii] == 1], ii[y[ii] == 0]) for ii in train.groupby("item").indices.values()],
              "pool": [(np.flatnonzero(y == 1), np.flatnonzero(y == 0))]}
    ridge = np.full(x.shape[1], L2)
    ridge[0] = 0.
    start = np.zeros(x.shape[1])
    start[0] = np.log(y.mean()) - np.log1p(-y.mean())

    def bce(coefficients):
        scores = x @ coefficients
        risk = np.mean(np.logaddexp(0., scores) - scores * y)
        cost = risk + .5 * np.dot(ridge * coefficients, coefficients)
        return cost, (expit(scores) - y) / len(y), scores

    def pure(coefficients):
        loss, g, _ = bce(coefficients)
        return loss, x.T @ g + ridge * coefficients

    options = {"maxiter": 120, "maxls": 50, "ftol": 5.e-8, "gtol": 5.e-6}
    warm = minimize(pure, start, jac=True, method="L-BFGS-B", options=options)
    results, records = {}, []
    for name, (grouping, weight) in MODES.items():
        splits = groups[grouping]
        count = len(splits)

        def objective(variables):
            coefficients, locations = variables[:-count], variables[-count:]
            risk, direction, scores = bce(coefficients)
            derivative_t = np.empty(count)
            for j, ((p, n), t) in enumerate(zip(splits, locations, strict=True)):
                loss, grad, grad_t = smooth_group(scores, p, n, t)
                risk += weight * loss / count
                direction += weight * grad / count
                derivative_t[j] = weight * grad_t / count
            return risk, np.r_[x.T @ direction + ridge * coefficients, derivative_t]

        begin = perf_counter()
        solved = minimize(objective, np.r_[warm.x, np.full(count, .8)], jac=True, method="L-BFGS-B", options=options)
        values = expit(q @ solved.x[:-count])
        gradient = float(np.max(np.abs(solved.jac)))
        assert np.isfinite(values).all() and (solved.success or gradient < 3.e-4), (name, solved.message, gradient)
        results[name] = values
        records.append({"candidate": name, "optimizer": str(solved.message), "success": bool(solved.success), "iterations": solved.nit,
                        "gradient_inf": float(np.max(np.abs(solved.jac))), "seconds": perf_counter() - begin,
                        "score_std": float(values.std()), "train_n": len(train),
                        "tail_locations": json.dumps(solved.x[-count:].tolist())})
        print("smooth tail", name, len(held), "seconds", round(records[-1]["seconds"], 2), flush=True)
    return results, records


def controls(archive, cohort):
    scores = {}
    for name in CONTROLS:
        rows = archive.loc[archive.candidate.eq(name), [DATE, "item", "spike_label", "score"]]
        if rows.empty:
            continue
        same = cohort[[DATE, "item", "spike_label"]].merge(
            rows, on=[DATE, "item", "spike_label"], how="left", validate="one_to_one")
        assert same.score.notna().all(), name
        scores[name] = same.score.to_numpy()
    return scores


def main():
    OUT.mkdir(exist_ok=True)
    begin = perf_counter()
    gradient_check = check_derivative()
    panel, columns, digest, _ = dataset()
    pre = pd.read_csv(MAIN / "pre2026_predictions.csv", parse_dates=[DATE], float_precision="round_trip")
    summaries, predictions, run = [], [], []
    for year in (2023, 2024, 2025):
        train, hold = history(panel, year)
        vals, logs = fit(train, hold, columns)
        run.extend({"year": year, **row} for row in logs)
        vals.update(controls(pre.loc[pre.year.eq(year)], hold))
        for name, score in vals.items():
            ap, macro = label_scores(hold, score)
            pauc, macro_pauc = partial(hold, score)
            summaries.append({"year": year, "candidate": name, "ap": ap, "macro_ap": macro,
                              "pauc": pauc, "macro_pauc": macro_pauc})
            predictions.append(hold[COLUMNS].assign(candidate=name, year=year, score=score))
    hist = pd.DataFrame(summaries)
    h25 = hist.loc[hist.year.eq(2025) & hist.candidate.ne(BENCHMARK)].set_index("candidate")
    best = h25.macro_pauc.idxmax()
    best_smooth = h25.loc[list(MODES)].macro_pauc.idxmax()
    avg = hist.loc[hist.candidate.ne(BENCHMARK)].groupby("candidate").macro_pauc.mean()
    cut = {name: validation_thresholds(hold, score) for name, score in vals.items()}
    quota = {item: len(data) // 10 for item, data in hold.groupby("item")}
    manifest = {
        "same_data_cohort_outputs_as": str(MAIN), "panel_sha256": digest, "code_sha256": hash_file(Path(__file__)),
        "references": [REFERENCE, TAIL_REFERENCE], "logistic_ridge": L2, "training_target_fpr_tail": BETA,
        "temperature": TEMP, "modes": MODES, "fpr_cutoffs": cut, "per_crop_quota": quota,
        "selection": "2025 crop-macro McClish-standardized partial AUC, [0,.1]; mean across 2023–25 shown separately",
        "best_2025_any": best, "best_2025_smooth": best_smooth, "best_3years_any": avg.idxmax(),
        "purpose": "Exploratory numerical follow-up on sorting-sensitive sharp top-k experiments. Common deterministic linear score and 89 inputs.",
        "smooth_objective": "BCE plus ridge plus weight times min_t(t+T/(beta*n_neg) * sum(softplus((mean_positive_pair_loss_by_negative-t)/T)))",
        "derivative_finite_difference_error": gradient_check,
    }
    (OUT / "protocol_2025_lock.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    hist.to_csv(OUT / "historical_metrics.csv", index=False, encoding="utf-8-sig")
    pd.concat(predictions, ignore_index=True).to_csv(OUT / "pre2026_predictions.csv", index=False, encoding="utf-8-sig")
    print("smooth lock", best, best_smooth, avg.idxmax(), flush=True)
    train, hold = history(panel, 2026)
    scores, logs = fit(train, hold, columns)
    run.extend({"year": 2026, **row} for row in logs)
    scores.update(controls(pd.read_csv(MAIN / "test_predictions.csv", parse_dates=[DATE], float_precision="round_trip"), hold))
    assert (len(hold), hold.spike_label.sum()) == (1099, 126)
    y = hold.spike_label.to_numpy()
    rows, calibration, raw, episodes, ci = [], [], [], [], []
    w, blocks = resample_weights(hold, DRAWS)
    boot = {}
    observed_prior = hold.item.map(train.groupby("item").spike_label.mean()).to_numpy()
    for name, score in scores.items():
        policy = threshold_alert(hold, score, cut[name])
        same = fixed_count(hold, score, quota)
        for typ, alarm in (("cut", policy), ("top116", same)):
            rows.extend(summarize(hold, score, alarm, candidate=name, policy=typ))
            control = threshold_alert(hold, scores[BENCHMARK], cut[BENCHMARK]) if typ == "cut" else fixed_count(
                hold, scores[BENCHMARK], quota)
            episodes.append({"candidate": name, "policy": typ, **difference(hold, alarm, control)})
        pauc, macro_pauc = partial(hold, score)
        calibration.extend({"candidate": name, "pauc": pauc, "macro_pauc": macro_pauc,
                            **m} for m in probability_metrics(hold, score, observed_prior))
        raw.append(hold[COLUMNS].assign(candidate=name, score=score, alert=policy, top116=same))
        boot[name] = weighted_metrics(hold, score, policy, quota, w)
        boot[name]["pauc"] = weighted_partial(y, score, w)
        boot[name]["brier"] = w @ (y - score)**2 / w.sum(axis=1)
    pairs = [(best_smooth, "bce"), (best_smooth, "bce_full_auc_pair"), (best_smooth, BENCHMARK),
             ("smooth_group_07", "smooth_pool_07"), ("smooth_group_35", "smooth_pool_35"),
             ("smooth_group_35", "bce_pauc10_pair"), ("smooth_pool_35", "bce_pauc10_pooled")]
    for a, b in pairs:
        for metric in boot[a]:
            lo, hi = np.nanquantile(boot[a][metric] - boot[b][metric], [.025, .975])
            ci.append({"candidate": a, "baseline": b, "metric": metric, "lo95": lo, "hi95": hi,
                       "draws": DRAWS, "blocks": blocks, "block_days": BLOCK_DAYS})
    output = pd.DataFrame(rows)
    for name, table in (("test_metrics", output), ("test_calibration_pauc", calibration),
                        ("test_bootstrap", ci), ("episode_changes", episodes), ("runtime", run)):
        pd.DataFrame(table).to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8-sig")
    pd.concat(raw, ignore_index=True).to_csv(OUT / "test_predictions.csv", index=False, encoding="utf-8-sig")
    print(output.loc[output.item.eq("전체"), ["candidate", "policy", "ap", "macro_ap", "f1", "tp", "fp", "detected"]
                     ].to_string(index=False))
    print(pd.DataFrame(calibration).loc[lambda f: f.item.eq("전체"), ["candidate", "pauc", "macro_pauc", "brier"]
                                         ].to_string(index=False))
    print("elapsed seconds", round(perf_counter() - begin, 2), flush=True)


if __name__ == "__main__":
    main()




