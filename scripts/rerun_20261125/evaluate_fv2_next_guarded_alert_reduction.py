"""Select conservative post-alert vetoes from 2025, preserving calibration true alerts when possible."""

from itertools import product
import json

import numpy as np
import pandas as pd
from scipy.special import logit
from threadpoolctl import threadpool_limits

import evaluate_fv2_next_distribution_rank as common
from evaluate_fv2_next_logit_path_mixture import SOURCE, annual as np_annual
from evaluate_fv2_next_np_seed_pool import MODELS, SEEDS, read_scores


OUT=common.ROOT/"model_results/fv2_next_guarded_alert_reduction"
DATE=common.DATE
KEYS=common.KEYS
MARGINS=(.15,.30,.55,.85,5.)
SUPPORT=(.05,.10,.20,.30,.40,.50)
BASE="penalty_000_seed_first"
PASS=("none",0.,0.)


def decisions(prior,cases,chosen,zprior,zcase):
    start=cases.copy()
    margins=np.zeros(len(start))
    for crop,idx in start.groupby("item").indices.items():
        training=prior.loc[prior.item.eq(crop)&prior.spike_label.eq(0)]
        qt=float(np.sort(training[BASE].to_numpy())[::-1][int(.1*len(training))])
        margins[idx]=logit(start.iloc[idx][BASE].clip(.0001,.9999))-logit(np.clip(qt,.0001,.9999))
    start["score"]=start[BASE]
    start["baseline"]=margins>0.
    start["original_margin"]=margins
    base, cap, threshold=chosen
    if base=="none":
        start["agreeing_fraction"]=1.
        start["alert"]=start.baseline
        return start
    support=np.zeros(len(start))
    for crop,ii in start.groupby("item").indices.items():
        known=prior.item.eq(crop)&prior.spike_label.eq(0)
        a=zprior[base][known]
        border=np.sort(a,axis=0)[::-1][int(.1*len(a))]
        b=zcase[base][ii]
        support[ii]=(b>border).mean(axis=1)
    start["agreeing_fraction"]=support
    start["alert"]=start.baseline&~((margins<=cap)&(support<=threshold))
    return start


def hit_days(ledger,column):
    f=ledger.loc[ledger.spike_label.eq(1)&ledger[column]]
    return f.groupby(["item","run_id"])[DATE].min()


def measure(ans):
    before=hit_days(ans,"baseline")
    after=hit_days(ans,"alert")
    share=before.index.intersection(after.index)
    v=common.summarize(ans,ans.alert.to_numpy())
    return dict(
        **v, lost_tp=int((ans.baseline&~ans.alert&ans.spike_label.eq(1)).sum()),
        removed_fp=int((ans.baseline&~ans.alert&ans.spike_label.eq(0)).sum()),
        lost_episode=len(before.index.difference(after.index)),
        first_delayed=int((after.loc[share]>before.loc[share]).sum()),
    )


def label(spec):
    group,cap,threshold=spec
    return f"{group}__margin{cap:.2f}__agree{threshold:.2f}"


@threadpool_limits.wrap(limits=2)
def main():
    OUT.mkdir(exist_ok=True)
    common.OUT=OUT
    valid,x=read_scores(SEEDS,"validation",MODELS)
    reference=np_annual()
    valid=valid.merge(reference[KEYS+[BASE]],on=KEYS,how="left",validate="one_to_one")
    protocol=dict(
        target="+20% on the observed price seven calendar days after issue",
        original_score="existing exact7 NeuralProphet seed, full data, price/weather/differences",
        rule="veto only original alarms close to the cutoff when a small fraction of the 40 models also announce",
        models=MODELS,seeds=SEEDS,grid_margin=MARGINS,grid_support=SUPPORT,
        selection="max false-warning reduction in chronological 2025 Q2–Q4 under separately fixed preservation requirements",
        past="each earlier quarter's resolved labels for cutoffs; all 2025 resolved for 2026 cutoffs",
        note="score is unchanged; analyze as an alert action with native warning counts, including 2025 F1 and retention",
    )
    (OUT/"protocol.json").write_text(json.dumps(protocol,indent=2),encoding="utf-8")
    date=valid[DATE]
    spectra=(PASS,*product(MODELS,MARGINS,SUPPORT))
    side={}
    score=[]
    for spec in spectra:
        rows=[]
        for start,stop in zip(common.FOLDS[1:-1],common.FOLDS[2:],strict=True):
            ready=np.flatnonzero(valid.resolved_at.lt(start))
            cut=np.flatnonzero(date.ge(start)&date.lt(stop))
            out=decisions(valid.iloc[ready],valid.iloc[cut],spec,
                          {k:v[ready] for k,v in x.items()},{k:v[cut] for k,v in x.items()})
            rows.append(measure(out))
        model=label(spec)
        score.append(dict(candidate=model,mean_f1=np.mean([q["f1"] for q in rows]),
                          **{term:sum(q[term] for q in rows) for term in ("tp","fp","lost_tp","removed_fp","lost_episode","first_delayed")}))
        side[model]=spec
    ledger=pd.DataFrame(score)
    ledger.to_csv(OUT/"screen_2025.csv",index=False)
    stages={}
    for rule,cond in (
        ("control",ledger.candidate.eq(label(PASS))),
        ("keep_all_true_alert_dates",ledger.lost_tp.eq(0)),
        ("keep_first_episode_dates",ledger.lost_episode.eq(0)&ledger.first_delayed.eq(0)),
        ("keep_at_least_all_but_one_true",ledger.lost_tp.le(1)),
    ):
        winner=ledger.loc[cond].sort_values(["removed_fp","mean_f1","candidate"],ascending=[False,False,True]).iloc[0].candidate
        stages.setdefault(winner,[]).append(rule)
    (OUT/"selection_2025.json").write_text(json.dumps(stages,indent=2),encoding="utf-8")
    test,z=read_scores(SEEDS,"test",MODELS)
    ref=pd.read_csv(SOURCE/"test_scores.csv",parse_dates=KEYS[1:])
    test=test.merge(ref[KEYS+[BASE]],on=KEYS,how="left",validate="one_to_one")
    report=[]
    for m in stages:
        out=decisions(valid,test,side[m],x,z)
        report.append(dict(candidate=m,policy="operating",**measure(out)))
        out.to_csv(OUT/f"test_{m}.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(report).to_csv(OUT/"test_metrics.csv",index=False,encoding="utf-8-sig")
    print(f"{len(spectra)} 2025 rules; {len(stages)} frozen comparisons",flush=True)


if __name__=="__main__":
    main()

