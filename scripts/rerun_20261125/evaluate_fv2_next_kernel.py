"""Matched RBF feature and support-vector alternatives for the fv2 alert task."""
from __future__ import annotations
from itertools import product
import json

import numpy as np
import pandas as pd
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import pairwise_distances
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

import evaluate_fv2_next_distribution_rank as shared
from evaluate_fv2_next_distribution_rank import DATE,FOLDS,KEYS,ROOT

OUT = ROOT / "model_results/fv2_next_kernel"
ARMS = ("price_both","shape_both","shape_both_volume")
METHODS = ("linear","nystrom","nystrom_weighted","svm","svm_weighted")
REGS = (.2,1.,4.)
GAMMAS = (.4,1.4)
SEED = 20161


def classify(name,panel,query,fields,cutoff,reg,gamma_ratio):
    train=panel.loc[panel.resolved_at.lt(cutoff)]
    assert train.resolved_at.max() < cutoff <= query[DATE].min()
    x=train[fields].to_numpy()
    z=query[fields].to_numpy()
    sc=StandardScaler().fit(x)
    x=sc.transform(x).clip(-8,8); z=sc.transform(z).clip(-8,8)
    y=train.spike_label.to_numpy()
    if name == "linear":
        result=LogisticRegression(C=reg,max_iter=750).fit(x,y).predict_proba(z)[:,1]
    else:
        gen=np.random.default_rng(SEED)
        centers=gen.choice(len(x),size=min(500,len(x)),replace=False)
        d=pairwise_distances(x[centers],metric="sqeuclidean")
        gamma=gamma_ratio/max(float(np.median(d[d>0])),.01)
        if name.startswith("nystrom"):
            transform=Nystroem(kernel="rbf",gamma=gamma,n_components=256,random_state=SEED,n_jobs=2).fit(x)
            xx=np.column_stack([x,transform.transform(x)])
            zz=np.column_stack([z,transform.transform(z)])
            w = np.where(y == 1, 1.8, 1.) if name == "nystrom_weighted" else None
            result=LogisticRegression(C=reg,max_iter=750).fit(xx,y,sample_weight=w).predict_proba(zz)[:,1]
        else:
            weight={0:1.,1:2.} if name=="svm_weighted" else None
            result=SVC(C=reg,gamma=gamma,class_weight=weight,cache_size=400,random_state=SEED).fit(x,y).decision_function(z)
    assert np.isfinite(result).all()
    return query[KEYS+["spike_label","run_id"]].assign(score=result)


def make_schedule():
    return [(arm,"linear",r,1.) for arm,r in product(ARMS,REGS)]+[
        (arm,m,r,g) for arm,m,r,g in product(ARMS,METHODS[1:],REGS,GAMMAS)]


def main():
    OUT.mkdir(exist_ok=True)
    shared.OUT=OUT
    panel,fields,digest=shared.input_panel()
    valid=shared.held("validation",panel)
    criteria=["quarter_mean_ap","quarter_budget_tp","forward_cut_f1"]
    protocol={"data_sha256":digest,"target":"fixed fv2 exact +7 and +20%",
              "methods":METHODS,"arms":ARMS,"C":REGS,"gamma multipliers":GAMMAS,
              "gamma_reference":"median training-only squared distance",
              "train":"all known historical accepted cohorts, 2025 expanding folds",
              "score_cut":"same full 2025 empirical 10% versus own model class by crop",
              "selectors":criteria}
    (OUT/"protocol.json").write_text(json.dumps(protocol,indent=2),encoding="utf-8")
    registry={}
    cache=OUT/"validation"
    cache.mkdir(exist_ok=True)
    existing={p.name for p in cache.iterdir()}
    rows=[]
    schedule=make_schedule()
    for arm,method,reg,gamma in schedule:
        name=f"{arm}__{method}__{reg:.1f}__{gamma:.1f}"
        registry[name]=(arm,method,reg,gamma)
        all_folds=[]
        for start,end in zip(FOLDS[:-1],FOLDS[1:],strict=True):
            path=cache/f"{name}_{start:%Y%m%d}.csv"
            if path.name in existing:
                q=pd.read_csv(path,parse_dates=KEYS[1:])
            else:
                val=valid.loc[valid[DATE].ge(start)&valid[DATE].lt(end)]
                q=classify(method,panel,val,fields[arm],start,reg,gamma)
                q.to_csv(path,index=False)
            all_folds.append(q)
        stats,_=shared.screen(all_folds)
        rows.append({"candidate":name,"method":method,"arm":arm,**stats})
        pd.DataFrame(rows).to_csv(OUT/"screen_2025.csv",index=False)
        print(f"{len(rows)}/{len(schedule)} {name} 2025 AP {stats['quarter_mean_ap']:.4f}",flush=True)
    board=pd.DataFrame(rows)
    nominated=set()
    for _,part in board.groupby("method"):
        nominated.add(part.sort_values(["quarter_mean_ap","candidate"],ascending=[False,True]).iloc[0].candidate)
    for objective in criteria:
        nominated.add(board.sort_values([objective,"candidate"],ascending=[False,True]).iloc[0].candidate)
    nominated.update(f"{registry[n][0]}__linear__{registry[n][2]:.1f}__1.0" for n in list(nominated))
    (OUT/"selection_2025.json").write_text(json.dumps(sorted(nominated),indent=2),encoding="utf-8")
    hold=shared.held("test",panel)
    result, cuts=[],{}
    for name in sorted(nominated):
        arm,method,reg,gamma=registry[name]
        v=classify(method,panel,valid,fields[arm],FOLDS[0],reg,gamma)
        t=classify(method,panel,hold,fields[arm],FOLDS[-1],reg,gamma)
        stats,cuts[name]=shared.evaluate(name,v,t)
        result.extend(stats)
    pd.DataFrame(result).to_csv(OUT/"test_metrics.csv",index=False,encoding="utf-8-sig")
    (OUT/"thresholds_2025.json").write_text(json.dumps(cuts,ensure_ascii=False,indent=2),encoding="utf-8")


if __name__=="__main__":
    main()

