"""Test whether event-level weighting improves exact-7-day alert decisions."""
from __future__ import annotations

from itertools import product
import json

from lightgbm import LGBMClassifier
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler, SplineTransformer

import evaluate_fv2_next_distribution_rank as shared
from evaluate_fv2_next_distribution_rank import DATA, DATE, FOLDS, KEYS, ROOT, TREE

ARMS = ("price_both", "shape_both")
ESTIMATORS = ("lgb", "logistic", "spline_logistic")
OBJECTIVES = ("bce", "event_equal", "early_event", "early_hard_negative", "near_miss")


def weights(train, objective):
    label = train.spike_label.astype(bool)
    if objective == "bce":
        return np.ones(len(train))
    out = pd.Series(1.0, index=train.index)
    if objective in ("event_equal", "early_event", "early_hard_negative"):
        n_episodes = 0
        for _, group in train.groupby("item", sort=True):
            group = group.sort_values(DATE)
            boundary = group.spike_label.ne(group.spike_label.shift()) | group.trade_index.diff().ne(1)
            groups = group.loc[group.spike_label.eq(1)].groupby(boundary.cumsum(), sort=False)
            for _, event in groups:
                n_episodes += 1
                value = np.ones(len(event)) if objective == "event_equal" else np.exp(-np.arange(len(event)) * .60)
                out.loc[event.index] = value / value.sum()
        assert n_episodes
        out.loc[label] *= label.sum() / n_episodes
    if objective in ("early_hard_negative", "near_miss"):
        close = ~label & train.log_return.ge(np.log1p(.10))
        out.loc[close] *= 1.75
        out.loc[~label] *= (~label).sum() / out.loc[~label].sum()
    assert np.isfinite(out).all() and np.isclose(out.sum(), len(out))
    return out.to_numpy()


def score(estimator, objective, panel, query, fields, cutoff):
    fit = panel.loc[panel.resolved_at.lt(cutoff)].copy()
    assert fit.resolved_at.max() < cutoff <= query[DATE].min()
    x, z = fit[fields].to_numpy(), query[fields].to_numpy()
    y = fit.spike_label.to_numpy()
    w = weights(fit, objective)
    if estimator == "lgb":
        predictions = LGBMClassifier(**TREE).fit(x, y, sample_weight=w).predict_proba(z)[:, 1]
    else:
        if estimator == "spline_logistic":
            # Apply separate smooth one-dimensional bases while preserving the original inputs.
            mapper = SplineTransformer(n_knots=4, degree=2, knots="quantile", include_bias=False)
            nonconstant = np.std(x, axis=0) > 0
            unique_counts = np.array([np.unique(col).size for col in x.T])
            smooth = nonconstant & (unique_counts > 10)
            both_x = mapper.fit_transform(x[:, smooth])
            both_z = mapper.transform(z[:, smooth])
            x, z = np.column_stack([x, both_x]), np.column_stack([z, both_z])
        scale = StandardScaler().fit(x)
        model = LogisticRegression(C=.12, max_iter=1000).fit(scale.transform(x), y, sample_weight=w)
        predictions = model.predict_proba(scale.transform(z))[:, 1]
    assert np.isfinite(predictions).all() and np.unique(predictions).size > 4
    return query[KEYS + ["spike_label", "run_id"]].assign(score=predictions)


def main():
    output = ROOT / "model_results/fv2_next_episode_loss"
    output.mkdir(exist_ok=True)
    shared.OUT = output
    panel, fields, data_hash = shared.input_panel()
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    schedule = pd.read_csv(DATA / manifest["panel"], usecols=["item", DATE], parse_dates=[DATE])
    schedule = schedule.sort_values(["item", DATE])
    schedule["trade_index"] = schedule.groupby("item").cumcount()
    panel = panel.merge(schedule, on=["item", DATE], validate="one_to_one")
    validation = shared.held("validation", panel)
    protocol = {"data_sha256": data_hash, "target": "exact 7 days, 20%", "models": ESTIMATORS,
                "objectives": OBJECTIVES, "inputs": ARMS,
                "weighting": "computed only from labels resolved before the fold; preserve total class weight",
                "selection": ["quarter_mean_ap", "quarter_budget_detected", "forward_cut_f1"],
                "cut": "10% per crop 2025 negatives from fixed 2024 fit", "test": "frozen 2026 exact fv2 cohort"}
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    cache = output / "validation"
    cache.mkdir(exist_ok=True)
    completed = {p.name for p in cache.iterdir()}
    records = []
    for estimator, arm, objective in product(ESTIMATORS, ARMS, OBJECTIVES):
        name = "__".join((estimator, arm, objective))
        candidates = []
        for a, b in zip(FOLDS[:-1], FOLDS[1:], strict=True):
            path = cache / f"{name}_{a:%Y%m%d}.csv"
            if path.name in completed:
                frame = pd.read_csv(path, parse_dates=KEYS[1:])
            else:
                q = validation.loc[validation[DATE].ge(a) & validation[DATE].lt(b)]
                frame = score(estimator, objective, panel, q, fields[arm], a)
                frame.to_csv(path, index=False)
            candidates.append(frame)
        metrics, _ = shared.screen(candidates)
        records.append({"candidate": name, "estimator": estimator, "arm": arm, "objective": objective, **metrics})
        pd.DataFrame(records).to_csv(output / "screen_2025.csv", index=False)
        print(f"{len(records)}/30 {name}: 2025 AP {metrics['quarter_mean_ap']:.4f}; "
              f"matched-alert episodes {metrics['quarter_budget_detected']}", flush=True)
    comparison = pd.DataFrame(records)
    choices = set()
    for _, part in comparison.groupby("estimator"):
        for metric in protocol["selection"]:
            chosen = part.sort_values([metric, "candidate"], ascending=[False, True]).iloc[0].candidate
            choices.add(chosen)
    choices.update(f"{name.split('__')[0]}__{name.split('__')[1]}__bce" for name in list(choices))
    (output / "selection_2025.json").write_text(json.dumps(sorted(choices), indent=2), encoding="utf-8")
    test = shared.held("test", panel)
    metrics, cuts = [], {}
    for name in sorted(choices):
        estimator, arm, objective = name.split("__")
        v = score(estimator, objective, panel, validation, fields[arm], FOLDS[0])
        t = score(estimator, objective, panel, test, fields[arm], FOLDS[-1])
        result, cuts[name] = shared.evaluate(name, v, t)
        metrics.extend(result)
    pd.DataFrame(metrics).to_csv(output / "test_metrics.csv", index=False, encoding="utf-8-sig")
    (output / "thresholds_2025.json").write_text(json.dumps(cuts, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

