"""Screen causal ranking and conditional-distribution models on the fv2 cohorts."""
from __future__ import annotations

from hashlib import file_digest
import json
from pathlib import Path

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRanker
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data/at_four_crop_exact7_weather_diffs_v01"
BASE = ROOT / "model_results/four_crop_exact7_factorial_direct_v01"
PRICE_RESULTS = ROOT / "model_results/four_crop_exact7_factorial_v01"
OUT = ROOT / "model_results/fv2_next_distribution_rank"
DATE = "경매일자"
PRICE = "가격_원kg"
VOLUME = "거래물량_kg"
KEYS = ["item", DATE, "resolved_at"]
CUTOFF = np.log1p(0.2)
WEATHER = ["temp_mean_c_mean_7d_lag3", "rain_reported_sum_7d_lag3"]
DIFFS = [f"price_diff_obs{k}" for k in (1, 3, 5, 7)]
FOLDS = list(pd.date_range("2025-01-01", "2026-01-01", freq="QS"))
INPUTS = ("price", "price_both", "shape", "shape_both", "shape_both_volume")
MODELS = ("logistic", "lgb", "lgb_recency", "hurdle", "lambdarank", "rank_xendcg",
          "return_forest", "survival_forest", "neighbors")
TREE = dict(n_estimators=160, num_leaves=15, min_child_samples=45,
            learning_rate=.035, reg_lambda=2., verbosity=-1, random_state=3017,
            n_jobs=2, deterministic=True, force_col_wise=True)


def input_panel():
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    path = DATA / manifest["panel"]
    with path.open("rb") as stream:
        assert file_digest(stream, "sha256").hexdigest() == manifest["sha256"]
    fields = ["item", DATE, PRICE, VOLUME, "target_date", "target_price", *WEATHER, *DIFFS]
    panel = pd.read_csv(path, usecols=fields, parse_dates=[DATE, "target_date"])
    panel = panel.rename(columns={"target_date": "resolved_at"}).sort_values(["item", DATE])
    assert not panel.duplicated(["item", DATE]).any()
    assert (panel.resolved_at - panel[DATE]).eq(pd.Timedelta(days=7)).all()
    assert (panel[PRICE] > 0).all()
    panel["history_start"] = panel.groupby("item")[DATE].shift(27)
    panel["origin_price"] = panel[PRICE]
    panel["actual_price"] = panel.target_price
    panel["log_return"] = np.log(panel.target_price / panel[PRICE])
    panel["spike_label"] = panel.target_price.ge(1.2 * panel[PRICE]).astype(int)
    panel["log_price"] = np.log(panel[PRICE])
    panel["log_volume"] = np.log1p(panel[VOLUME].clip(lower=0))
    price = panel.groupby("item")["log_price"]
    volume = panel.groupby("item")["log_volume"]
    levels = {f"lag_{k}": price.shift(k) for k in range(28)}
    shape = {f"change_{k}": panel.log_price - levels[f"lag_{k}"]
             for k in (1, 2, 3, 5, 7, 14, 21, 27)}
    panel["one_step"] = shape["change_1"]
    one_step = panel.groupby("item")["one_step"]
    for n in (7, 14, 28):
        rolling = price.rolling(n, min_periods=n)
        for label, agg in [("high", rolling.max), ("low", rolling.min), ("mean", rolling.mean)]:
            shape[f"distance_{label}_{n}"] = panel.log_price - agg().reset_index(level=0, drop=True)
        change_roll = one_step.rolling(n - 1, min_periods=n - 1)
        shape[f"volatility_{n}"] = change_roll.std().reset_index(level=0, drop=True)
    phase = 2 * np.pi * (panel[DATE].dt.dayofyear - 1) / 365.2425
    shape.update(log_price=panel.log_price, season_sin=np.sin(phase), season_cos=np.cos(phase),
                 weekday_sin=np.sin(2*np.pi*panel[DATE].dt.dayofweek/7),
                 weekday_cos=np.cos(2*np.pi*panel[DATE].dt.dayofweek/7))
    volume_columns = {"relative_volume": panel.log_volume - volume.rolling(28).mean().reset_index(level=0, drop=True)}
    item = pd.get_dummies(panel.item, prefix="crop", dtype=float)
    frame = pd.concat([panel, pd.DataFrame(levels), pd.DataFrame(shape).drop(columns="log_price"),
                       pd.DataFrame(volume_columns), item], axis=1)
    fields_by_arm = {
        "price": list(levels), "price_both": [*levels, *WEATHER, *DIFFS],
        "shape": list(shape), "shape_both": [*shape, *WEATHER, *DIFFS],
        "shape_both_volume": [*shape, *WEATHER, *DIFFS, *volume_columns],
    }
    fields_by_arm = {name: [*fields, *item.columns] for name, fields in fields_by_arm.items()}
    frame = frame.loc[frame.actual_price.notna() & frame.history_start.notna()].copy()
    assert np.isfinite(frame[list(dict.fromkeys(sum(fields_by_arm.values(), [])))]).all().all()
    return frame, fields_by_arm, manifest["sha256"]


def held(split, panel):
    source = BASE / "arima/long/both" / f"{split}_raw.csv"
    spine = pd.read_csv(source, parse_dates=KEYS[1:], float_precision="round_trip")
    expected = (1191, 133) if split == "validation" else (1099, 126)
    assert (len(spine), spine.spike_label.sum()) == expected
    query = spine[KEYS + ["spike_label", "run_id"]].merge(
        panel.drop(columns="spike_label"), on=KEYS, how="left", validate="one_to_one")
    assert query.actual_price.notna().all() and np.allclose(query.actual_price, spine.actual_price)
    assert np.array_equal(query.actual_price.ge(1.2 * query.origin_price), query.spike_label)
    return query


def predict(model, train, query, fields, cutoff):
    x, z = train[fields].to_numpy(), query[fields].to_numpy()
    y = train.spike_label.to_numpy()
    if model == "logistic":
        return make_pipeline(StandardScaler(), LogisticRegression(C=.12, max_iter=500)).fit(x, y).predict_proba(z)[:, 1]
    if model == "neighbors":
        return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=80, weights="distance", n_jobs=2)).fit(x, y).predict_proba(z)[:, 1]
    if model in ("lgb", "lgb_recency"):
        weights = np.exp2(-(cutoff - train.resolved_at).dt.days / 730) if model == "lgb_recency" else None
        fit = LGBMClassifier(**TREE).fit(x, y, sample_weight=weights)
        return fit.predict_proba(z)[:, 1]
    if model == "hurdle":
        rising = train.log_return.to_numpy() >= np.log1p(.10)
        entry = LGBMClassifier(**TREE).fit(x, rising).predict_proba(z)[:, 1]
        excess = LGBMClassifier(**TREE).fit(x[rising], y[rising]).predict_proba(z)[:, 1]
        return entry * excess
    if model in ("lambdarank", "rank_xendcg"):
        groups = (train.item + "-" + train[DATE].dt.year.astype(str)).to_numpy()
        order = np.argsort(groups, kind="stable")
        _, sizes = np.unique(groups[order], return_counts=True)
        params = {"lambdarank_truncation_level": 35} if model == "lambdarank" else {}
        fit = LGBMRanker(objective=model, **TREE, **params).fit(x[order], y[order], group=sizes)
        return fit.predict(z)
    if model == "survival_forest":
        levels = np.log1p([0., .05, .10, .15, .20, .25, .35, .50])
        targets = train.log_return.to_numpy()[:, None] >= levels
    else:
        assert model == "return_forest"
        targets = train.log_return
    forest = ExtraTreesRegressor(n_estimators=80, min_samples_leaf=25, max_features=.75,
                                 n_jobs=2, random_state=3017).fit(x, targets)
    if model == "survival_forest":
        return forest.predict(z)[:, 4]
    # The split objective uses continuous returns. The same leaves estimate exceedance.
    rate = y.mean()
    probabilities = []
    for tree in forest.estimators_:
        source_leaf = tree.apply(x)
        hit = np.bincount(source_leaf, weights=y, minlength=tree.tree_.node_count)
        count = np.bincount(source_leaf, minlength=tree.tree_.node_count)
        probabilities.append(((hit + 8 * rate) / (count + 8))[tree.apply(z)])
    return np.mean(probabilities, axis=0)


def fit_score(model, panel, query, fields, cutoff):
    train = panel.loc[panel.resolved_at.lt(cutoff)].copy()
    assert train.resolved_at.max() < cutoff <= query[DATE].min()
    score = predict(model, train, query, fields, cutoff)
    assert np.isfinite(score).all() and np.unique(score).size > 4, (model, cutoff)
    return query[KEYS + ["spike_label", "run_id"]].assign(score=score)


def summarize(frame, alarm):
    y = frame.spike_label.to_numpy(bool)
    tp = int((y & alarm).sum())
    fp = int((~y & alarm).sum())
    positives = int(y.sum())
    return {
        "n": len(y), "positives": positives,
        "ap": average_precision_score(y, frame.score) if positives else np.nan,
        "auc": roc_auc_score(y, frame.score) if 0 < positives < len(y) else np.nan,
        "pauc_010": roc_auc_score(y, frame.score, max_fpr=.10) if 0 < positives < len(y) else np.nan,
        "alerts": tp + fp, "tp": tp, "fp": fp, "precision": tp / max(1, tp + fp),
        "recall": tp / max(1, positives), "f1": 2 * tp / max(1, positives + tp + fp),
        "accuracy": (tp + len(y) - positives - fp) / len(y),
        "detected": len(frame.loc[y & alarm, ["item", "run_id"]].drop_duplicates()),
        "episodes": len(frame.loc[y, ["item", "run_id"]].drop_duplicates()),
        "unique_scores": frame.score.nunique(),
    }


def budget(frame, n):
    ordered = frame.sort_values(["item", "score", DATE], ascending=[True, False, True])
    selected = ordered.groupby("item", sort=False).head(n).index
    return frame.index.isin(selected)


def cuts(frame):
    limits = {}
    for crop, rows in frame.groupby("item"):
        negative = np.sort(rows.loc[rows.spike_label.eq(0), "score"].to_numpy())[::-1]
        limits[crop] = float(negative[int(.10 * len(negative))])
    return limits


def screen(frames):
    oof = pd.concat(frames, ignore_index=True)
    quarter_metrics = [summarize(f, budget(f, max(1, round(.10*len(f)/4)))) for f in frames]
    seen_metrics = []
    for stop, subset in zip(FOLDS[1:-1], frames[1:], strict=True):
        known = oof.loc[oof.resolved_at.lt(stop)]
        seen_metrics.append(summarize(subset, subset.score.gt(subset.item.map(cuts(known))).to_numpy()))
    ap_by_crop = [summarize(g, budget(g, 29))["ap"] for _, g in oof.groupby("item")]
    return {"ap": summarize(oof, budget(oof, 29))["ap"],
            "macro_ap": float(np.nanmean(ap_by_crop)),
            "quarter_mean_ap": float(np.mean([m["ap"] for m in quarter_metrics])),
            "quarter_mean_pauc_010": float(np.mean([m["pauc_010"] for m in quarter_metrics])),
            "quarter_budget_tp": sum(m["tp"] for m in quarter_metrics),
            "quarter_budget_detected": sum(m["detected"] for m in quarter_metrics),
            "forward_cut_f1": float(np.mean([m["f1"] for m in seen_metrics])),
            "forward_cut_fp": sum(m["fp"] for m in seen_metrics),
            "min_unique_scores": min(m["unique_scores"] for m in quarter_metrics)}, oof


def old_score(root, model, split, arm):
    path = root / model / "long" / arm / f"{split}_raw.csv"
    frame = pd.read_csv(path, parse_dates=KEYS[1:], float_precision="round_trip")
    if "score" not in frame:
        frame["score"] = frame.forecast / frame.origin_price - 1
    return frame[KEYS + ["spike_label", "run_id", "score"]]


def evaluate(name, v, t):
    chosen_cuts = cuts(v)
    t = t.assign(alert=t.score.gt(t.item.map(chosen_cuts)), top29=budget(t, 29))
    records = []
    for scope, group in [("전체", t), *t.groupby("item")]:
        for policy in ("alert", "top29"):
            records.append(dict(candidate=name, scope=scope, policy=policy,
                                **summarize(group, group[policy].to_numpy())))
    t.assign(candidate=name).to_csv(OUT / f"test_{name}.csv", index=False)
    return records, chosen_cuts


def main():
    OUT.mkdir(exist_ok=True)
    panel, fields, data_hash = input_panel()
    validation = held("validation", panel)
    protocol = {
        "input_sha256": data_hash, "threshold": "target_price >= 1.20 * origin_price",
        "screen": "Expanding 2025 quarters; training labels resolved strictly before each quarter",
        "selection": ["quarter_mean_ap", "quarter_mean_pauc_010", "quarter_budget_tp", "forward_cut_f1"],
        "deployment_calibration": "Separate fixed fit through 2024 scores the 2025 calibration cohort",
        "evaluation": "Fixed fit through 2025 scoring locked fv2 2026 cohort; known retrospective period",
        "fixed_count": "Diagnostic top 29 scores per crop, ties by earliest issue date",
        "models": MODELS, "inputs": fields, "lightgbm_params": TREE,
    }
    (OUT / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")
    cache = OUT / "screen_predictions"
    cache.mkdir(exist_ok=True)
    rows = []
    for arm, columns in fields.items():
        for model in MODELS:
            name = f"{model}__{arm}"
            path = cache / f"{name}.csv"
            if path.exists():
                scores = pd.read_csv(path, parse_dates=KEYS[1:], float_precision="round_trip")
                scores_by_fold = [scores.loc[scores[DATE].ge(a) & scores[DATE].lt(b)]
                                  for a, b in zip(FOLDS[:-1], FOLDS[1:], strict=True)]
                assert len(scores) == len(validation)
            else:
                scores_by_fold = []
                for a, b in zip(FOLDS[:-1], FOLDS[1:], strict=True):
                    q = validation.loc[validation[DATE].ge(a) & validation[DATE].lt(b)]
                    scores_by_fold.append(fit_score(model, panel, q, columns, a))
            result, scores = screen(scores_by_fold)
            if not path.exists():
                scores.to_csv(path, index=False)
            rows.append(dict(candidate=name, model=model, arm=arm, **result))
            pd.DataFrame(rows).to_csv(OUT / "screen_2025.csv", index=False)
            print(f"{len(rows):2d}/{len(fields)*len(MODELS)} {name}: AP {result['quarter_mean_ap']:.4f}, "
                  f"matched alerts TP {result['quarter_budget_tp']}", flush=True)
    ranked = pd.DataFrame(rows)
    chosen = {}
    for key in protocol["selection"]:
        winner = ranked.sort_values([key, "candidate"], ascending=[False, True]).iloc[0].candidate
        chosen.setdefault(winner, []).append(key)
    chosen.setdefault("lgb__price_both", []).append("matched_features_control")
    for _, group in ranked.groupby("model"):
        winner = group.sort_values(["quarter_mean_ap", "candidate"], ascending=[False, True]).iloc[0].candidate
        chosen.setdefault(winner, []).append("family_ap_winner")
    (OUT / "selection_2025.json").write_text(json.dumps(chosen, indent=2), encoding="utf-8")
    test = held("test", panel)
    results, thresholds = [], {}
    for name in chosen:
        model, arm = name.split("__")
        v = fit_score(model, panel, validation, fields[arm], FOLDS[0])
        t = fit_score(model, panel, test, fields[arm], FOLDS[-1])
        additions, thresholds[name] = evaluate(name, v, t)
        results.extend(additions)
        print(f"Fixed test completed for {name}", flush=True)
    for name, root, model, arm in (
        ("fv2_direct_arima", BASE, "arima", "both"),
        ("fv2_direct_neuralprophet_base", BASE, "neuralprophet", "base"),
        ("fv2_direct_neuralprophet_both", BASE, "neuralprophet", "both"),
        ("fv2_price_neuralprophet_both", PRICE_RESULTS, "neuralprophet", "both"),
    ):
        v, t = [old_score(root, model, split, arm) for split in ("validation", "test")]
        additions, thresholds[name] = evaluate(name, v, t)
        results.extend(additions)
    pd.DataFrame(results).to_csv(OUT / "test_metrics.csv", index=False, encoding="utf-8-sig")
    (OUT / "thresholds_2025.json").write_text(
        json.dumps(thresholds, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Finished:", OUT, flush=True)


if __name__ == "__main__":
    with threadpool_limits(2):
        main()

