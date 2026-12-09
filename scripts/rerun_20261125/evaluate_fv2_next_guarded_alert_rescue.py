"""Test conservative alert rescues alongside an exact-date preservation guard."""

from itertools import product
import json

import numpy as np
import pandas as pd
from scipy.special import logit
from threadpoolctl import threadpool_limits

import evaluate_fv2_next_distribution_rank as common
from evaluate_fv2_next_blend_corrections import PRIMARY
from evaluate_fv2_next_guarded_alert_reduction import BASE, PASS, decisions, measure
from evaluate_fv2_next_logit_path_mixture import SOURCE, annual as np_annual, probabilities
from evaluate_fv2_next_np_seed_pool import MODELS, SEEDS, read_scores


OUT=common.ROOT/"model_results/fv2_next_guarded_alert_rescue"
EPOCH=common.ROOT/"model_results/fv2_next_np_epoch_average/scores/ridge_02"
DATE=common.DATE
KEYS=common.KEYS
ID=["item",DATE,"resolved_at","spike_label","run_id"]
REMOVALS={
    "none":PASS,
    "strict":("no_penalty",.30,.05),
    "raw":("raw_mean_01_02_04",5.,.05),
}
ALTERNATIVES=("odds","raw","epoch")
SUPPORT=(.15,.30,.45,.60,.75,.90)
MARGINS=(0.,.15,.30,.60)


def augment(frame, main, split):
    stable=main[ID].sort_values(KEYS,ignore_index=True)
    frame=frame.sort_values(KEYS,ignore_index=True)
    pd.testing.assert_frame_equal(frame[ID],stable[ID],check_dtype=False)
    frame[BASE]=main.sort_values(KEYS,ignore_index=True)[BASE]
    for name,key in [("odds","np_odds"),("raw","np_ridge")]:
        frame[name]=probabilities(main.sort_values(KEYS,ignore_index=True),*PRIMARY[key])
    folder=EPOCH/f"{split}0101"
    model=pd.concat([pd.read_csv(f,parse_dates=KEYS[1:]) for f in sorted(folder.glob("*_20261204.csv"))], ignore_index=True)
    return frame.merge(model[KEYS+["weight_last15"]].rename(columns={"weight_last15":"epoch"}),
                       on=KEYS,how="left",validate="one_to_one")


def make_signals(prior, current, sources, targets):
    state=decisions(prior,current,PASS,sources,targets)
    for name,params in REMOVALS.items():
        guarded=decisions(prior,current,params,sources,targets)
        state[f"keep_{name}"]=guarded.alert
    for choice in ALTERNATIVES:
        limits=common.cuts(prior.assign(score=prior[choice]))
        state[f"improve_{choice}"]=logit(current[choice].clip(.0001,.9999))-logit(current.item.map(limits).clip(.0001,.9999))
    state["vote_fraction"]=0.
    for crop,idx in current.groupby("item").indices.items():
        known=prior.item.eq(crop)&prior.spike_label.eq(0)
        scores=sources["raw_mean_01_02_04"][known]
        raw_limit=np.sort(scores,axis=0)[::-1][int(len(scores)*.1)]
        candidates=targets["raw_mean_01_02_04"][idx]
        state.loc[state.index[idx],"vote_fraction"]=(candidates>raw_limit).mean(axis=1)
    return state


def evaluate_set(q,config):
    remove, vote, margin, hits=config
    if not hits:
        return q.assign(alert=q[f"keep_{remove}"])
    alternate=(q[[f"improve_{x}" for x in ALTERNATIVES]]>margin).sum(axis=1)>=hits
    extension=~q.baseline&alternate&q.vote_fraction.ge(vote)
    return q.assign(alert=q[f"keep_{remove}"]|extension)


def name(rule):
    remove,vote,margin,hits=rule
    return f"{remove}__vote{vote:.2f}__margin{margin:.2f}__hit{hits}"


@threadpool_limits.wrap(limits=2)
def main():
    OUT.mkdir(exist_ok=True)
    valid,x=read_scores(SEEDS,"validation",MODELS)
    valid=augment(valid,np_annual(),"2025")
    assert np.isfinite(valid[list(ALTERNATIVES)+[BASE]]).all().all()
    cfg=dict(
        target="same 7 calendar days and observed >=20% increase, original rows",
        base_removals=REMOVALS,rescue_model_support=SUPPORT,logit_above_cut=MARGINS,
        detector_votes="1, 2 or 3 of explicit odds path, raw path and last-15 epoch average",
        validation="Q2–Q4 2025, cutoffs use earlier resolved 2025 dates; preserve all original true dates and cap FP",
        selection="separately preserve every old true date or every old first episode date; same original false warning ceiling",
        notes="No change to underlying score ranking for alert rules; alternate candidates chosen by 2025 only.",
    )
    (OUT/"protocol.json").write_text(json.dumps(cfg,indent=2),encoding="utf-8")
    folds=[]
    for begin,end in zip(common.FOLDS[1:-1],common.FOLDS[2:],strict=True):
        a=np.flatnonzero(valid.resolved_at.lt(begin))
        b=np.flatnonzero(valid[DATE].ge(begin)&valid[DATE].lt(end))
        folds.append(make_signals(valid.iloc[a],valid.iloc[b],{k:z[a] for k,z in x.items()},{k:z[b] for k,z in x.items()}))
    options=[(m,0.,0.,0) for m in REMOVALS]+list(product(REMOVALS,SUPPORT,MARGINS,(1,2,3)))
    roster={name(c):c for c in options}
    stats=[]
    for policy,setting in roster.items():
        outcome=[measure(evaluate_set(q,setting)) for q in folds]
        stats.append(dict(candidate=policy,mean_f1=np.mean([m["f1"] for m in outcome]),
                          **{col:sum(m[col] for m in outcome) for col in ("tp","fp","detected","lost_tp","removed_fp","lost_episode","first_delayed")}))
    board=pd.DataFrame(stats)
    board.to_csv(OUT/"screen_2025.csv",index=False)
    baseline=board.loc[board.candidate.eq(name(options[0]))].iloc[0]
    eligible=board.loc[board.fp.le(baseline.fp)]
    result={}
    for role,eligible_part,col in (
        ("control",board.loc[board.candidate.eq(baseline.candidate)],"mean_f1"),
        ("all_old_dates",eligible.loc[eligible.lost_tp.eq(0)],"mean_f1"),
        ("all_old_first_dates",eligible.loc[eligible.lost_episode.eq(0)&eligible.first_delayed.eq(0)],"detected"),
        ("allow_one_old_date",eligible.loc[eligible.lost_tp.le(1)],"mean_f1"),
    ):
        candidate=eligible_part.sort_values([col,"fp","candidate"],ascending=[False,True,True]).iloc[0].candidate
        result.setdefault(candidate,[]).append(role)
    (OUT/"selection_2025.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    test,z=read_scores(SEEDS,"test",MODELS)
    final_base=pd.read_csv(SOURCE/"test_scores.csv",parse_dates=KEYS[1:])
    test=augment(test,final_base,"2026")
    evidence=make_signals(valid,test,x,z)
    findings=[]
    for candidate in result:
        saved=evaluate_set(evidence,roster[candidate])
        findings.append(dict(candidate=candidate,**measure(saved)))
        saved.to_csv(OUT/f"test_{candidate}.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(findings).to_csv(OUT/"test_metrics.csv",index=False,encoding="utf-8-sig")
    print(f"{len(board)} validation rules, {len(result)} frozen test rules",flush=True)


if __name__=="__main__":
    main()

