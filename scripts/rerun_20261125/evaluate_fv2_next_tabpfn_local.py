"""Test local-history context selection for cached TabPFN-3 at the same cutoff."""
from __future__ import annotations

from itertools import product
from hashlib import file_digest
import json

import numpy as np
import pandas as pd
from tabpfn import TabPFNClassifier
import torch

import evaluate_fv2_next_distribution_rank as shared
from evaluate_fv2_next_distribution_rank import DATE,FOLDS,KEYS,ROOT
from evaluate_fv2_next_tabpfn import CHECKPOINT,EXPECTED_SHA

OUT = ROOT / "model_results/fv2_next_tabpfn_local"
POLICIES = ("complete","uniform","recency","season","season_price")
ARMS = ("shape","shape_both_volume")
SIZES = (420,840,1260)
SEED = 20261203


def select(ref, q, policy, n):
    if policy=="complete" or len(ref)<=n:
        return ref
    if policy=="recency":
        return ref.sort_values(DATE).tail(n)
    if policy=="uniform":
        return ref.sample(n=n,random_state=SEED).sort_values(DATE)
    assert policy in ("season","season_price")
    day=q[DATE].dt.day_of_year.to_numpy()
    midpoint = float(np.arctan2(np.mean(np.sin(2*np.pi*(day-1)/365.2425)),
                                np.mean(np.cos(2*np.pi*(day-1)/365.2425))))
    season=2*np.pi*(ref[DATE].dt.day_of_year.to_numpy()-1)/365.2425
    annual_dist=np.abs(np.angle(np.exp(1j*(season-midpoint))))*365.2425/(2*np.pi)
    distance=annual_dist/60
    if policy=="season_price":
        g=ref.distance_high_28.to_numpy()
        cent=float(q.distance_high_28.median())
        scale=max(float(np.quantile(g,.75)-np.quantile(g,.25)),.02)
        distance=distance+np.abs(g-cent)/scale
    # Keep chronological ties stable, with no outcome-dependent query grouping.
    loc=np.argsort(distance,kind="stable")[:n]
    return ref.iloc[loc].sort_values(DATE)


def predict(panel, query, fields, before, policy, n):
    known=panel.loc[panel.resolved_at.lt(before)]
    assert known.resolved_at.max()<before<=query[DATE].min()
    predictions=[]
    for crop, group in query.groupby("item",sort=True):
        train=known.loc[known.item.eq(crop)].sort_values(DATE)
        if policy in ("complete","uniform","recency"):
            pieces=[group]
        elif policy=="season":
            pieces=[q for _,q in group.groupby(group[DATE].dt.quarter)]
        else:
            assert policy=="season_price"
            bounds=np.quantile(train.distance_high_28,[1/3,2/3])
            price_state=np.searchsorted(bounds,group.distance_high_28.to_numpy(),side="right")
            pieces=[q for _,q in group.groupby([group[DATE].dt.quarter,price_state])]
        for q in pieces:
            neighborhood=select(train,q,policy,n)
            if neighborhood.spike_label.nunique()<2:
                neighborhood=train
            assert neighborhood.resolved_at.max()<before
            fit=TabPFNClassifier(model_path=CHECKPOINT,device="cuda",n_estimators=3,
                                 random_state=SEED,fit_mode="fit_preprocessors")
            p=fit.fit(neighborhood[fields],neighborhood.spike_label).predict_proba(q[fields])[:,1]
            assert np.isfinite(p).all()
            predictions.append(q[KEYS+["spike_label","run_id"]].assign(score=p))
            del fit
            torch.cuda.empty_cache()
    return pd.concat(predictions)


def main():
    OUT.mkdir(exist_ok=True)
    shared.OUT=OUT
    torch.set_num_threads(2)
    assert torch.cuda.is_available()
    with CHECKPOINT.open("rb") as stream:
        assert file_digest(stream,"sha256").hexdigest()==EXPECTED_SHA
    panel,fields,digest=shared.input_panel()
    valid=shared.held("validation",panel)
    config=[(arm,"complete",0) for arm in ARMS]
    config+=list(product(ARMS,POLICIES[1:],SIZES))
    args={"input_sha256":digest,"checkpoint_sha256":EXPECTED_SHA,
          "source":"https://storage.googleapis.com/prior-labs-tabpfn-public/reports/TabPFN_3_model_report.pdf",
          "alert_target":"locked fv2 +7 calendar days +20%",
          "sampling":"select only earlier resolved windows; season and high gap groups depend only on known inputs",
          "parameters":config,"criteria":["quarter_mean_ap","quarter_budget_tp","forward_cut_f1"],
          "test":"full 2025 threshold and fixed quota diagnostic on already-examined 2026"}
    (OUT / "protocol.json").write_text(json.dumps(args,indent=2),encoding="utf-8")
    cache=OUT/"validation"
    cache.mkdir(exist_ok=True)
    done={p.name for p in cache.iterdir()}
    rows=[]
    for arm,policy,n in config:
        name=f"{arm}__{policy}__{n}"
        all_folds=[]
        for a,b in zip(FOLDS[:-1],FOLDS[1:],strict=True):
            p=cache/f"{name}_{a:%Y%m%d}.csv"
            if p.name in done:
                frame=pd.read_csv(p,parse_dates=KEYS[1:])
            else:
                q=valid.loc[valid[DATE].ge(a)&valid[DATE].lt(b)]
                frame=predict(panel,q,fields[arm],a,policy,n)
                frame.to_csv(p,index=False)
            all_folds.append(frame)
        metrics,_=shared.screen(all_folds)
        rows.append({"candidate":name,"arm":arm,"policy":policy,"n_context":n,**metrics})
        pd.DataFrame(rows).to_csv(OUT/"screen_2025.csv",index=False)
        print(f"{len(rows)}/{len(config)} {name} AP={metrics['quarter_mean_ap']:.4f}",flush=True)
    table=pd.DataFrame(rows)
    selected={f"{arm}__complete__0" for arm in ARMS}
    for key in args["criteria"]:
        winner=table.sort_values([key,"candidate"],ascending=[False,True]).iloc[0].candidate
        selected.add(winner)
    for _,part in table.groupby("policy"):
        selected.add(part.sort_values(["quarter_mean_ap","candidate"],ascending=[False,True]).iloc[0].candidate)
    (OUT/"selection_2025.json").write_text(json.dumps(sorted(selected),indent=2),encoding="utf-8")
    test=shared.held("test",panel)
    results,cutoffs=[],{}
    for name in sorted(selected):
        arm,policy,n=name.split("__")
        v=predict(panel,valid,fields[arm],FOLDS[0],policy,int(n))
        t=predict(panel,test,fields[arm],FOLDS[-1],policy,int(n))
        result,cutoffs[name]=shared.evaluate(name,v,t)
        results.extend(result)
    pd.DataFrame(results).to_csv(OUT/"test_metrics.csv",index=False,encoding="utf-8-sig")
    (OUT/"thresholds_2025.json").write_text(json.dumps(cutoffs,ensure_ascii=False,indent=2),encoding="utf-8")


if __name__=="__main__":
    main()

