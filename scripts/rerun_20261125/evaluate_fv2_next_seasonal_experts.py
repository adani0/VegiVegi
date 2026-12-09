"""Compare season-weighted learning under the same exact-7-day alert contract."""
from __future__ import annotations

from itertools import product
import json

from lightgbm import LGBMClassifier
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import evaluate_fv2_next_distribution_rank as shared
from evaluate_fv2_next_distribution_rank import DATE, FOLDS, KEYS, ROOT, TREE

OUT = ROOT / "model_results/fv2_next_seasonal_experts"
FAMILIES = ("lgb", "logistic")
FIELDS = ("price_both", "shape_both_volume")
WIDTHS = (30, 60, 90)
BLEND = (.35, .65, 1.)


def model(family, train_x, y, test_x, w):
    if family == "lgb":
        fit = LGBMClassifier(**TREE).fit(train_x, y, sample_weight=w)
        return fit.predict_proba(test_x)[:,1]
    scale = StandardScaler().fit(train_x)
    fit = LogisticRegression(C=.12,max_iter=500).fit(scale.transform(train_x), y, sample_weight=w)
    return fit.predict_proba(scale.transform(test_x))[:,1]


def forecast(family, panel, query, fields, cutoff, widths):
    train = panel.loc[panel.resolved_at.lt(cutoff)]
    assert train.resolved_at.max() < cutoff <= query[DATE].min()
    x, z = train[fields].to_numpy(), query[fields].to_numpy()
    y = train.spike_label.to_numpy()
    result = query[KEYS + ["spike_label", "run_id"]].copy()
    result["raw"] = model(family, x, y, z, None)
    phase = 2 * np.pi * (train[DATE].dt.day_of_year.to_numpy() - .5) / 365.2425
    month = query[DATE].dt.month.to_numpy()
    for width in widths:
        output = np.empty(len(query))
        for m in np.unique(month):
            center = (pd.Timestamp(2025,int(m),15).dayofyear - .5) * (2 * np.pi / 365.2425)
            distance = np.abs(np.angle(np.exp(1j * (phase - center)))) * (365.2425 / (2 * np.pi))
            sample_weight = .10 + .90 * np.exp(-.5 * (distance / width)**2)
            sample_weight /= sample_weight.mean()
            keep = month == m
            output[keep] = model(family, x, y, z[keep], sample_weight)
        for weight in BLEND:
            name = f"{width}_{int(weight * 100)}"
            result[name] = (1-weight) * result.raw + weight * output
    return result


def main():
    OUT.mkdir(exist_ok=True)
    shared.OUT = OUT
    panel, fields, digest = shared.input_panel()
    valid = shared.held("validation", panel)
    protocol = {"data_sha256": digest, "target": "fv2 exact +7 days +20%", "families": FAMILIES,
                "arms": FIELDS, "bandwidth_days": WIDTHS, "blend": BLEND,
                "method": "Gaussian circular calendar distance, floor=.10, same input columns",
                "training": "only labels resolved before split; month known at issue",
                "selection": "2025 quarterly AP/F1/TP; final full 2025 empirical 10% FPR threshold"}
    (OUT / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    trials = []
    for family, arm in product(FAMILIES,FIELDS):
        fold = []
        for a, b in zip(FOLDS[:-1], FOLDS[1:], strict=True):
            path = OUT / f"validation_{family}_{arm}_{a:%Y%m%d}.csv"
            if path.name in {f.name for f in OUT.iterdir()}:
                pred = pd.read_csv(path, parse_dates=KEYS[1:])
            else:
                query = valid.loc[valid[DATE].ge(a) & valid[DATE].lt(b)]
                pred = forecast(family, panel, query, fields[arm], a, WIDTHS)
                pred.to_csv(path,index=False)
            fold.append(pred)
            print(f"Seasonal experts completed {family}/{arm} {a.date()}", flush=True)
        for policy in [c for c in fold[0] if c not in KEYS + ["spike_label","run_id"]]:
            metrics, _ = shared.screen([f.assign(score=f[policy]) for f in fold])
            trials.append({"candidate":f"{family}__{arm}__{policy}",
                           "family":family,"arm":arm,"policy":policy, **metrics})
        pd.DataFrame(trials).to_csv(OUT / "screen_2025.csv",index=False)
    board = pd.DataFrame(trials)
    candidates = set()
    for _, group in board.groupby(["family","arm"]):
        for m in ("quarter_mean_ap","quarter_budget_tp","forward_cut_f1"):
            candidates.add(group.sort_values([m,"candidate"],ascending=[False,True]).candidate.iloc[0])
    candidates.update(f"{n.split('__')[0]}__{n.split('__')[1]}__raw" for n in list(candidates))
    (OUT / "selection_2025.json").write_text(json.dumps(sorted(candidates),indent=2),encoding="utf-8")
    test = shared.held("test",panel)
    metrics, cutoffs = [], {}
    for family, arm in product(FAMILIES,FIELDS):
        local = sorted(n for n in candidates if n.startswith(f"{family}__{arm}__"))
        policies = [name.split("__")[-1] for name in local]
        widths = sorted({int(policy.split("_")[0]) for policy in policies if policy != "raw"})
        v = forecast(family,panel,valid,fields[arm],FOLDS[0],widths)
        t = forecast(family,panel,test,fields[arm],FOLDS[-1],widths)
        for name,policy in zip(local,policies,strict=True):
            result, cutoffs[name] = shared.evaluate(name,v.assign(score=v[policy]),t.assign(score=t[policy]))
            metrics.extend(result)
    pd.DataFrame(metrics).to_csv(OUT / "test_metrics.csv",index=False,encoding="utf-8-sig")
    (OUT / "thresholds_2025.json").write_text(json.dumps(cutoffs,ensure_ascii=False,indent=2),encoding="utf-8")


if __name__ == "__main__":
    main()

