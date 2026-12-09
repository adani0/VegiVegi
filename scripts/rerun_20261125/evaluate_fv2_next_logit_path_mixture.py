"""Freeze mixtures of the NeuralProphet logit-regularization path in 2025."""
from __future__ import annotations

from itertools import product
import json

import numpy as np
import pandas as pd
from scipy.special import expit, logit

import evaluate_fv2_next_distribution_rank as shared
from evaluate_fv2_next_distribution_rank import DATE,FOLDS,KEYS,ROOT

SOURCE = ROOT / "model_results/fv2_next_np_logit_path"
OUT = ROOT / "model_results/fv2_next_logit_path_mixture"
FAMILIES = ("mean_two","seed_first")
LAMBDA_GROUP = {"all":(0,1,3,5,10,20,40),"low":(0,1,3,5),"middle":(5,10,20),"higher":(10,20,40)}
TRANSFORMS = ("raw_mean","inverse_mean","inverse_consensus","odds_mean")
LABEL = KEYS + ["spike_label","run_id"]


def annual():
    index = shared.old_score(shared.BASE,"neuralprophet","validation","both")[LABEL]
    for k in LAMBDA_GROUP["all"]:
        frames = pd.concat([pd.read_csv(f,parse_dates=KEYS[1:])
                            for f in (SOURCE / "score_folds/2025-01-01").glob(f"*_{k:03d}.csv")])
        assert len(frames)==1191
        index = index.merge(frames,on=KEYS,how="left",validate="one_to_one")
    return index


def probabilities(frame, flavor, group, method):
    if method == "bce_control":
        return frame[f"penalty_000_{flavor}"].to_numpy()
    rules = LAMBDA_GROUP[group]
    x = np.column_stack([frame[f"penalty_{k:03d}_{flavor}"] for k in rules])
    if method=="raw_mean":
        return x.mean(axis=1)
    inv = (x+2*np.array(rules)/1000*logit(x.clip(.0001,.9999))).clip(.0001,.9999)
    if method=="inverse_mean":
        return inv.mean(axis=1)
    if method=="inverse_consensus":
        return inv.mean(axis=1)-.50*inv.std(axis=1)
    return expit(logit(inv).mean(axis=1))


def validate(year_frame,fold_predictions,candidate):
    reference = year_frame.assign(score=probabilities(year_frame,*candidate))
    holdout = fold_predictions.assign(score=probabilities(fold_predictions,*candidate))
    rows=[]
    for a,b in zip(FOLDS[1:-1],FOLDS[2:],strict=True):
        known = reference.loc[reference.resolved_at.lt(a)]
        sample = holdout.loc[holdout[DATE].ge(a)&holdout[DATE].lt(b)]
        assert known.resolved_at.max() < sample[DATE].min()
        alerts = sample.score.gt(sample.item.map(shared.cuts(known)))
        rows.append(shared.summarize(sample,alerts.to_numpy()))
    return {"mean_f1":np.mean([r["f1"] for r in rows]),"mean_ap":np.mean([r["ap"] for r in rows]),
            "fp":sum(r["fp"] for r in rows),"tp":sum(r["tp"] for r in rows),
            "episode_hits":sum(r["detected"] for r in rows)}


def main():
    OUT.mkdir(exist_ok=True)
    shared.OUT=OUT
    v=annual()
    fold=pd.read_csv(SOURCE / "validation_rolling_scores.csv",parse_dates=KEYS[1:])
    assert len(v)==1191 and len(fold)==899
    protocol={"mode":"fixed path mixtures motivated by known score-scale differences; follow-up retrospective",
              "groups":LAMBDA_GROUP,"methods":TRANSFORMS,
              "validation":"earlier resolved annual 2025 predictions choose each cutoff, apply to expanding Q2-Q4 2025 score",
              "select":"max AP, max F1 subject to FP no greater than same seed-control; held 2026 labels unused",
              "test":"same 2026 fv2 sample; final own 2025 FPR 10% cut plus fixed 116"}
    (OUT / "protocol.json").write_text(json.dumps(protocol,indent=2),encoding="utf-8")
    choice={}; rows=[]; spec={}
    for flavor in FAMILIES:
        raw=(flavor,"all","bce_control")
        settings=[raw,*product([flavor],LAMBDA_GROUP,TRANSFORMS)]
        local=[]
        for candidate in settings:
            name="__".join(candidate)
            spec[name]=candidate
            local.append(dict(candidate=name,flavor=flavor,**validate(v,fold,candidate)))
        tally=pd.DataFrame(local)
        bound=tally.loc[tally.candidate.eq("__".join(raw)),"fp"].iloc[0]
        choice["__".join(raw)]="control"
        best=tally.loc[tally.fp.le(bound)].sort_values(["mean_f1","candidate"],ascending=[False,True]).iloc[0].candidate
        choice[best]=choice.get(best,"") + "|operating"
        ap=tally.sort_values(["mean_ap","candidate"],ascending=[False,True]).iloc[0].candidate
        choice[ap]=choice.get(ap,"")+"|ap"
        rows.extend(local)
    pd.DataFrame(rows).to_csv(OUT / "screen_2025.csv",index=False)
    (OUT / "selection_2025.json").write_text(json.dumps(choice,indent=2),encoding="utf-8")
    target=pd.read_csv(SOURCE / "test_scores.csv",parse_dates=KEYS[1:])
    assert len(target)==1099 and target.spike_label.sum()==126
    frozen=shared.old_score(shared.BASE,"neuralprophet","test","both")[LABEL]
    pd.testing.assert_frame_equal(target[LABEL].sort_values(KEYS,ignore_index=True),
                                  frozen.sort_values(KEYS,ignore_index=True),check_dtype=False)
    metrics,cuts=[],{}
    for name,reason in choice.items():
        left=v.assign(score=probabilities(v,*spec[name]))
        right=target.assign(score=probabilities(target,*spec[name]))
        result,cuts[name]=shared.evaluate(name,left,right)
        metrics.extend(result)
    pd.DataFrame(metrics).to_csv(OUT / "test_metrics.csv",index=False,encoding="utf-8-sig")
    (OUT / "thresholds_2025.json").write_text(json.dumps(cuts,ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"{len(rows)} mixtures screened, {len(choice)} evaluated.")


if __name__=="__main__":
    main()

