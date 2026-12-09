"""Choose seed-pooling weights solely in earlier portions of 2025 and freeze before the 2026 replay."""

from itertools import product
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

import evaluate_fv2_next_distribution_rank as common
from evaluate_fv2_next_np_seed_pool import MODELS, SEEDS, read_scores


OUT=common.ROOT/"model_results/fv2_next_np_seed_weighting"
RECIPES=("uniform","ap_02","ap_05","best5","best10","best20","brier_003","brier_01",
         "simplex_005","simplex_02")
DATE=common.DATE


def weights(matrix,y,mode):
    count=matrix.shape[1]
    neutral=np.full(count,1/count)
    if mode=="uniform":
        return neutral
    if mode.startswith(("ap_","best")):
        precision=np.array([average_precision_score(y,stream) for stream in matrix.T])
        if mode.startswith("best"):
            places=int(mode.removeprefix("best"))
            chosen=np.argsort(-precision,kind="stable")[:places]
            result=np.zeros(count)
            result[chosen]=1./places
            return result
        temp=.02 if mode=="ap_02" else .05
        return softmax(precision/temp)
    if mode.startswith("brier"):
        quality=np.mean((matrix-y[:,None])**2,axis=0)
        temp=.003 if mode=="brier_003" else .01
        return softmax(-quality/temp)
    penalty=.005 if mode=="simplex_005" else .02
    def outcome(coeff):
        residual=matrix@coeff-y
        difference=coeff-neutral
        return np.mean(residual**2)+penalty*np.dot(difference,difference),(
            2*matrix.T@residual/len(y)+2*penalty*difference)
    fit=minimize(outcome,neutral,jac=True,method="SLSQP",bounds=[(0.,1.)]*count,
                 constraints={"type":"eq","fun":lambda z:z.sum()-1.,"jac":lambda z:np.ones_like(z)},
                 options={"maxiter":250,"ftol":1e-10})
    assert fit.success
    return fit.x


def apply_weights(prior,hold,known_z,future_z,mode,per_crop):
    y=prior.spike_label.to_numpy(dtype=float)
    shared=weights(known_z,y,mode)
    left=known_z @ shared
    right=future_z @ shared
    recombine={"all":shared}
    if per_crop:
        for crop, train_ix in prior.groupby("item").indices.items():
            test_ix=np.flatnonzero(hold.item.eq(crop).to_numpy())
            # Small seasonal classes retain weight on the global ensemble.
            count=int(y[train_ix].sum())
            if count<3:
                continue
            wg=weights(known_z[train_ix],y[train_ix],mode)
            shrink=min(.70,count/(count+18))
            v=shrink*wg+(1-shrink)*shared
            left[train_ix]=known_z[train_ix]@v
            right[test_ix]=future_z[test_ix]@v
            recombine[crop]=v
    return prior.assign(score=left),hold.assign(score=right),recombine


def fit_experiment(model,kind,local,validation,x):
    scores=[]
    y_date=validation[DATE]
    for a,b in zip(common.FOLDS[1:-1],common.FOLDS[2:],strict=True):
        past=np.flatnonzero(validation.resolved_at.lt(a).to_numpy())
        q=np.flatnonzero((y_date.ge(a)&y_date.lt(b)).to_numpy())
        baseline,score,weight=apply_weights(validation.iloc[past],validation.iloc[q],x[past],x[q],kind,local)
        alarm=score.score.gt(score.item.map(common.cuts(baseline))).to_numpy()
        metrics=common.summarize(score,alarm)
        metrics["budget_tp"]=common.summarize(score,common.budget(score,7))["tp"]
        metrics["seeds_global"]=1/np.square(weight["all"]).sum()
        scores.append(metrics)
    return {
        "candidate":f"{model}__{kind}__{'crop' if local else 'shared'}","model":model,"kind":kind,"crop":local,
        "mean_ap":np.mean([z["ap"] for z in scores]),"mean_f1":np.mean([z["f1"] for z in scores]),
        "tp":sum(z["tp"] for z in scores),"fp":sum(z["fp"] for z in scores),
        "top_tp":sum(z["budget_tp"] for z in scores),"effective_seeds":np.mean([z["seeds_global"] for z in scores]),
    }


@threadpool_limits.wrap(limits=2)
def main():
    OUT.mkdir(exist_ok=True)
    common.OUT=OUT
    protocol=dict(
        frozen_seeds=SEEDS,methods=MODELS,selectors=RECIPES,
        design="same frozen 40 seed forecasts; retain time causal validation label delay before each 2025 quarter",
        shrink="crop coefficients blend into pooled weights in ratio n_positive/(n_positive+18), at most .70",
        test="once frozen calibration on full 2025, same 2026 rows and per-crop 29 observation warning quota",
    )
    (OUT/"protocol.json").write_text(json.dumps(protocol,indent=2),encoding="utf-8")
    v,x=read_scores(SEEDS,"validation",MODELS)
    choices=[(m,w,c) for m,w,c in product(MODELS,RECIPES,[False,True]) if w!="uniform" or not c]
    board=pd.DataFrame([fit_experiment(m,w,local,v,x[m]) for m,w,local in choices])
    board.to_csv(OUT/"screen_2025.csv",index=False)
    final={}
    for m,part in board.groupby("model"):
        ref=part.loc[part.kind.eq("uniform")].iloc[0]
        constrained=part.loc[part.fp.le(ref.fp)]
        for policy,metric,sub in (("control","mean_ap",part.loc[part.kind.eq("uniform")]),("AP","mean_ap",part),
                                  ("operating","mean_f1",constrained),("equal116","top_tp",part)):
            best=sub.sort_values([metric,"fp","candidate"],ascending=[False,True,True]).iloc[0]
            final.setdefault(best.candidate,[]).append(policy)
    (OUT/"selection_2025.json").write_text(json.dumps(final,indent=2),encoding="utf-8")
    test,z=read_scores(SEEDS,"test",MODELS)
    metrics=[]; importance=[]; cut={}
    for name in final:
        row=board.loc[board.candidate.eq(name)].iloc[0]
        a,b,parts=apply_weights(v,test,x[row.model],z[row.model],row.kind,row.crop)
        r,cut[name]=common.evaluate(name,a,b)
        metrics.extend(r)
        for crop,vector in parts.items():
            importance.extend(dict(candidate=name,item=crop,seed=seed,weight=wt) for seed,wt in zip(SEEDS,vector,strict=True))
    pd.DataFrame(metrics).to_csv(OUT/"test_metrics.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(importance).to_csv(OUT/"weights_2025.csv",index=False,encoding="utf-8-sig")
    (OUT/"thresholds_2025.json").write_text(json.dumps(cut,ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"{len(board)} validation rules, {len(final)} fixed 2026 comparisons.",flush=True)


if __name__=="__main__":
    main()

