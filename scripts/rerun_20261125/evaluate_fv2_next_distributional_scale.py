"""Learn location and conditional scale from earlier out-of-time price errors."""
from __future__ import annotations
from itertools import product
import json

from lightgbm import LGBMRegressor
import numpy as np
import pandas as pd
from scipy.special import ndtr
from scipy.stats import t as student
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import evaluate_fv2_next_distribution_rank as shared
from evaluate_fv2_next_distribution_rank import DATE,FOLDS,KEYS,ROOT,TREE

OUT = ROOT / "model_results/fv2_next_distributional_scale"
LOCATION = ("ridge","lgb_huber")
INPUTS = ("price_both","shape_both","shape_both_volume")
SCORES = ("location","constant_gaussian","constant_t4","scale_gaussian","scale_t4")
TARGET = np.log1p(.20)


def regressor(kind, x, y):
    if kind == "ridge":
        return make_pipeline(StandardScaler(),Ridge(alpha=20)).fit(x,y)
    return LGBMRegressor(objective="huber",**TREE).fit(x,y)


def estimate_location(kind, source, query, columns, cut):
    stage = source.loc[source.resolved_at.lt(cut)]
    assert stage.resolved_at.max() < cut <= query[DATE].min()
    fit = regressor(kind,stage[columns].to_numpy(),stage.log_return.to_numpy())
    return fit.predict(query[columns].to_numpy())


def historical_errors(kind, panel, columns):
    pivots = pd.date_range("2019-01-01","2025-01-01",freq="YS").tolist()+FOLDS[1:]
    rows = []
    for a,b in zip(pivots[:-1],pivots[1:],strict=True):
        time = panel.loc[panel[DATE].ge(a)&panel[DATE].lt(b)]
        loc = estimate_location(kind,panel,time,columns,a)
        rows.append(time.assign(error=time.log_return - loc))
    return pd.concat(rows)


def fitted(kind, source, query, residuals, columns, cut):
    prior = residuals.loc[residuals.resolved_at.lt(cut)].copy()
    assert prior.resolved_at.max() < cut <= query[DATE].min()
    location = estimate_location(kind,source,query,columns,cut)
    bias = prior.groupby("item").error.median()
    sigma = prior.assign(absolute=lambda f: (f.error - f.item.map(bias)).abs()
                        ).groupby("item").absolute.median().clip(lower=.02) / .6745
    adjusted = prior.error - prior.item.map(bias)
    scale_x = prior[columns].to_numpy()
    scale_model = Ridge(alpha=25)
    spread_fit = make_pipeline(StandardScaler(),scale_model).fit(scale_x,
        np.log(np.maximum(adjusted.abs().to_numpy(),.025)))
    fit_scale = np.exp(spread_fit.predict(scale_x)).clip(.025,.40)
    ratio = (adjusted.abs() / fit_scale).groupby(prior.item).median().clip(lower=.2)
    relative_scale = np.exp(spread_fit.predict(query[columns].to_numpy())).clip(.025,.40)
    relative_scale *= query.item.map(ratio).to_numpy() / .6745
    constant = (location + query.item.map(bias).to_numpy() - TARGET)/query.item.map(sigma).to_numpy()
    varying = (location + query.item.map(bias).to_numpy() - TARGET)/relative_scale
    return query[KEYS+["spike_label","run_id"]].assign(
        location=location,constant_gaussian=ndtr(constant),constant_t4=student.cdf(constant,4),
        scale_gaussian=ndtr(varying),scale_t4=student.cdf(varying,4))


def main():
    OUT.mkdir(exist_ok=True)
    shared.OUT = OUT
    panel, fields, digest = shared.input_panel()
    valid = shared.held("validation",panel)
    criteria = ("quarter_mean_ap","quarter_budget_tp","forward_cut_f1")
    protocol = {"data_sha256":digest,"target":"exact 7 days +20%",
                "method":"conditional location from historical returns; scale from year/quarter OOT log-absolute errors",
                "sources":["https://doi.org/10.1111/j.1467-9876.2005.00510.x","https://proceedings.mlr.press/v119/duan20a.html"],
                "distribution":"normal and t(4) with same parameters, no guarantee of score calibration",
                "threshold_and_choice":"strict prior resolution; full 2025 empirical 10% FPR, 2025 nested selection",
                "choices":criteria}
    (OUT / "protocol.json").write_text(json.dumps(protocol,indent=2),encoding="utf-8")
    records = []
    caches = {}
    for kind,arm in product(LOCATION,INPUTS):
        columns = fields[arm]
        residuals = historical_errors(kind,panel,columns)
        caches[kind,arm] = residuals
        runs = []
        for a,b in zip(FOLDS[:-1],FOLDS[1:],strict=True):
            rows = valid.loc[valid[DATE].ge(a)&valid[DATE].lt(b)]
            runs.append(fitted(kind,panel,rows,residuals,columns,a))
        for score in SCORES:
            summary,_ = shared.screen([frame.assign(score=frame[score]) for frame in runs])
            records.append({"candidate":"__".join((kind,arm,score)),"kind":kind,"arm":arm,"method":score,**summary})
        pd.DataFrame(records).to_csv(OUT / "screen_2025.csv",index=False)
        print(f"{kind} {arm} complete, {len(records)}/30",flush=True)
    rank = pd.DataFrame(records)
    chosen = set()
    for _,group in rank.groupby("kind"):
        for key in criteria:
            chosen.add(group.sort_values([key,"candidate"],ascending=[False,True]).iloc[0].candidate)
    chosen.update(f"{n.split('__')[0]}__{n.split('__')[1]}__location" for n in list(chosen))
    (OUT / "selection_2025.json").write_text(json.dumps(sorted(chosen),indent=2),encoding="utf-8")
    test = shared.held("test",panel)
    results,thresholds = [],{}
    for kind,arm in sorted({tuple(name.split("__")[:2]) for name in chosen}):
        v = fitted(kind,panel,valid,caches[kind,arm],fields[arm],FOLDS[0])
        t = fitted(kind,panel,test,caches[kind,arm],fields[arm],FOLDS[-1])
        for name in sorted(n for n in chosen if n.startswith(f"{kind}__{arm}__")):
            score = name.split("__")[-1]
            metrics,thresholds[name] = shared.evaluate(name,v.assign(score=v[score]),t.assign(score=t[score]))
            if score != "location":
                for row in metrics:
                    selected = t if row["scope"]=="전체" else t.loc[t.item.eq(row["scope"])]
                    row["brier"] = float(np.mean((selected[score]-selected.spike_label)**2))
            results.extend(metrics)
    pd.DataFrame(results).to_csv(OUT / "test_metrics.csv",index=False,encoding="utf-8-sig")
    (OUT / "thresholds_2025.json").write_text(json.dumps(thresholds,ensure_ascii=False,indent=2),encoding="utf-8")


if __name__ == "__main__":
    main()

