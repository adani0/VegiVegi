"""Validate small rank and probability corrections around the NeuralProphet warning boundary."""

from itertools import product
import json

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

import evaluate_fv2_next_distribution_rank as common
from evaluate_fv2_next_distribution_rank import DATE, FOLDS, KEYS, ROOT
from evaluate_fv2_next_logit_path_mixture import SOURCE, annual as load_np_annual, probabilities


OUT = ROOT / "model_results/fv2_next_blend_corrections"
FIELDS = KEYS + ["spike_label","run_id"]
PRIMARY = {
    "np_base": ("seed_first","all","bce_control"),
    "np_odds": ("seed_first","all","odds_mean"),
    "np_ridge": ("seed_first","higher","raw_mean"),
}
COMPANIONS = {
    "lgb":("lgb","shape_both_volume"),
    "hurdle":("hurdle","shape_both_volume"),
    "forest":("return_forest","shape_both"),
    "logistic":("logistic","shape_both"),
}
WEIGHTS = (.08,.16,.30,.50)
VARIANTS = ("raw_logits","relative_margin","downweight_only")
SETTINGS = [(primary,"alone","control",0.) for primary in PRIMARY] + list(
    product(PRIMARY, [*COMPANIONS,"all"], VARIANTS, WEIGHTS)
)


def assemble(panel, cols, frame, np_scores, cutoff):
    query=frame[FIELDS].sort_values(KEYS,ignore_index=True)
    np_scores=np_scores.sort_values(KEYS,ignore_index=True)
    pd.testing.assert_frame_equal(query[FIELDS],np_scores[FIELDS],check_dtype=False)
    for name, recipe in PRIMARY.items():
        query[name]=probabilities(np_scores,*recipe)
    for name,(method,arm) in COMPANIONS.items():
        result=common.fit_score(method,panel,frame,cols[arm],cutoff).sort_values(KEYS,ignore_index=True)
        pd.testing.assert_frame_equal(query[FIELDS],result[FIELDS],check_dtype=False)
        query[name]=result.score
    query["all"]=expit(np.mean(logit(query[list(COMPANIONS)].clip(.0001,.9999)),axis=1))
    return query


def score(frame, prior, setting):
    base, support, method, factor = setting
    raw = logit(frame[base].clip(.0001,.9999).to_numpy())
    if method == "control":
        return frame[base].to_numpy()
    another = logit(frame[support].clip(.0001,.9999).to_numpy())
    if method == "raw_logits":
        return expit((1-factor)*raw + factor*another)
    result=np.zeros(len(frame))
    for crop, idx in frame.groupby("item").indices.items():
        negatives=prior.loc[prior.item.eq(crop)&prior.spike_label.eq(0),[base,support]].to_numpy()
        logits=logit(negatives.clip(.0001,.9999))
        cut=np.sort(logits,axis=0)[::-1][int(.10*len(logits))]
        spread=np.maximum(.25,np.subtract(*np.quantile(logits,[.75,.25],axis=0)))
        a = (raw[idx]-cut[0])/spread[0]
        b = (another[idx]-cut[1])/spread[1]
        delta = np.tanh(b-a)
        if method == "downweight_only":
            delta = np.minimum(delta,0.)
        result[idx] = expit(raw[idx]+factor*spread[0]*delta)
    return result


def decisions(current, bridge, setting):
    reference=bridge.assign(score=score(bridge,bridge,setting))
    frame=current.assign(score=score(current,bridge,setting))
    alarm=frame.score.gt(frame.item.map(common.cuts(reference))).to_numpy()
    return frame,alarm


def episodes(frame, alert):
    return set(map(tuple,frame.loc[frame.spike_label.eq(1)&alert,["item","run_id"]].drop_duplicates().to_numpy()))


def validated(annual, all_folds, setting):
    reference=(setting[0],"alone","control",0.)
    results=[]
    lost=0
    for start,part in all_folds:
        allowed=annual.loc[annual.resolved_at.lt(start)]
        assert allowed.resolved_at.max()<part[DATE].min()
        before, prior=decisions(part,allowed,reference)
        candidate, alarm=decisions(part,allowed,setting)
        lost+=len(episodes(before,prior)-episodes(candidate,alarm))
        results.append(common.summarize(candidate,alarm))
    candidate="__".join((setting[0],setting[1],setting[2],f"{setting[3]:.2f}"))
    return dict(candidate=candidate,base=setting[0],method=setting[2],lost=lost,
                mean_ap=np.mean([r["ap"] for r in results]),mean_f1=np.mean([r["f1"] for r in results]),
                tp=sum(r["tp"] for r in results), fp=sum(r["fp"] for r in results),detected=sum(r["detected"] for r in results))


@threadpool_limits.wrap(limits=2)
def main():
    OUT.mkdir(exist_ok=True)
    common.OUT=OUT
    panel,cols,digest=common.input_panel()
    protocol=dict(
        input_sha256=digest, target="fixed fv2 exact +7 and +20%",
        bases=PRIMARY, controls=COMPANIONS, methods=VARIANTS, correction_weights=WEIGHTS,
        folds="train on observations with resolved label before each cutoff; choose using Q2–Q4 2025 only",
        relative_score="tanh of score disagreement standardized on earlier 2025 non-event logit margin",
        selection="per base max AP, max F1 with no more FP, max F1 with no more FP and all existing episodes retained",
        fixed="whole 2025 for final score transforms/cutoff; 29 per crop is diagnostic quota only",
    )
    (OUT/"protocol.json").write_text(json.dumps(protocol,indent=2),encoding="utf-8")
    valid=common.held("validation",panel)
    np_roll=pd.read_csv(SOURCE/"validation_rolling_scores.csv",parse_dates=KEYS[1:])
    annual=assemble(panel,cols,valid,load_np_annual(),FOLDS[0])
    qpart=[]
    for start,stop in zip(FOLDS[1:-1],FOLDS[2:],strict=True):
        observed=valid.loc[valid[DATE].ge(start)&valid[DATE].lt(stop)]
        predicted=np_roll.loc[np_roll[DATE].ge(start)&np_roll[DATE].lt(stop)]
        qpart.append((start,assemble(panel,cols,observed,predicted,start)))
    archive=OUT/"validation_forecasts"
    archive.mkdir(exist_ok=True)
    annual.to_csv(archive/"annual.csv",index=False)
    for start,part in qpart:
        part.to_csv(archive/f"{start:%Y%m%d}.csv",index=False)
    records=[validated(annual,qpart,setting) for setting in SETTINGS]
    board=pd.DataFrame(records)
    setup=dict(zip(board.candidate,SETTINGS,strict=True))
    selection={}
    for base, part in board.groupby("base"):
        ref=part.loc[part.method.eq("control")].iloc[0]
        feasible=part.loc[part.fp.le(ref.fp)]
        steady=feasible.loc[feasible.lost.eq(0)]
        by_rank=part.sort_values(["mean_ap","candidate"],ascending=[False,True])
        by_ops=feasible.sort_values(["mean_f1","fp","candidate"],ascending=[False,True,True])
        by_safe=steady.sort_values(["mean_f1","fp","candidate"],ascending=[False,True,True])
        for tag, choice in [("control",ref.candidate),("AP",by_rank.candidate.iloc[0]),
                            ("operation",by_ops.candidate.iloc[0]),("retain_all_validation_episodes",by_safe.candidate.iloc[0])]:
            selection.setdefault(choice,[]).append(tag)
    board.to_csv(OUT/"screen_2025.csv",index=False)
    (OUT/"selection_2025.json").write_text(json.dumps(selection,indent=2),encoding="utf-8")
    print(f"{len(board)} validation procedures; {len(selection)} frozen predictions",flush=True)
    target=pd.read_csv(SOURCE/"test_scores.csv",parse_dates=KEYS[1:])
    holdout=assemble(panel,cols,common.held("test",panel),target,FOLDS[-1])
    result,cuts=[],{}
    for name in selection:
        setting=setup[name]
        before=annual.assign(score=score(annual,annual,setting))
        after=holdout.assign(score=score(holdout,annual,setting))
        rows,cuts[name]=common.evaluate(name,before,after)
        result.extend(rows)
    pd.DataFrame(result).to_csv(OUT/"test_metrics.csv",index=False,encoding="utf-8-sig")
    (OUT/"thresholds_2025.json").write_text(json.dumps(cuts,ensure_ascii=False,indent=2),encoding="utf-8")


if __name__=="__main__":
    main()

