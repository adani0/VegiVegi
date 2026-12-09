"""Nested time-ordered comparison of NeuralProphet regression and calendar components."""

from datetime import datetime, timezone
from itertools import product
import json

from neuralprophet import set_log_level
import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits
import torch

from build_exact7_price_diff_panel import load_diff_panel
from evaluate_exact7_distribution import cohorts
from evaluate_fv2_neuralprophet_fit_protocol import DATE, HISTORICAL_LOCK, KEYS, LABELS, ROOT, model_rows
import evaluate_fv2_next_distribution_rank as common
from evaluate_fv2_next_logit_path_mixture import SOURCE, annual as bce_annual
from evaluate_fv2_next_np_tail_objectives import fit, validate


OUT=ROOT/"model_results/fv2_next_np_architecture_grid"
REFERENCE="penalty_000_seed_first"
SEED=20261204
STAGE1_END=datetime.fromisoformat("2026-12-09T14:10:00+00:00")
STAGE2_END=datetime.fromisoformat("2026-12-09T14:45:00+00:00")
BASE=("shared_neural_nets",6,3,16,"bce")
ARCH=(*product(("linear","neural_nets","shared_neural_nets"),(3,6,12),(0,3),(16,),("bce","ridge_02")),
      *product(("shared_neural_nets",),(6,),(3,),(8,32,64),("bce","ridge_02")))


def name(spec):
    reg,annual,weekly,width,loss=spec
    return f"{reg}__annual{annual}__weekly{weekly}__width{width}__{loss}"


def calculate(known, held, cutoff, spec, control_scores=None):
    query = held.sort_values(KEYS,ignore_index=True)
    if spec == BASE and control_scores is not None:
        return query[LABELS].merge(control_scores[KEYS+[REFERENCE]].rename(columns={REFERENCE:"score"}),
                                   on=KEYS,how="left",validate="one_to_one")
    folder=OUT/"scores"/name(spec)
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/f"{cutoff:%Y%m%d}.csv"
    if path.exists():
        archived=pd.read_csv(path,parse_dates=KEYS[1:],float_precision="round_trip")
        pd.testing.assert_frame_equal(query[LABELS],archived[LABELS],check_exact=False,rtol=1e-12,atol=1e-12)
        return archived
    layer,annual,weekly,width,loss=spec
    options={"growth":"off","yearly_seasonality":annual,"weekly_seasonality":weekly or False,
             "future_regressors_model":layer,"future_regressors_d_hidden":width}
    collection=[]
    for crop,rows in query.groupby("item",sort=True):
        learn=known.loc[known.item.eq(crop)&known.resolved_at.lt(cutoff)]
        assert learn.resolved_at.max()<cutoff<=rows[DATE].min()
        values=fit(learn,rows,SEED,loss,options=options)
        collection.append(rows[LABELS].assign(score=expit(values)))
    result=pd.concat(collection,ignore_index=True).sort_values(KEYS,ignore_index=True)
    partial=path.with_suffix(".part")
    result.to_csv(partial,index=False,encoding="utf-8-sig")
    partial.replace(path)
    print(f"{cutoff:%Y-%m-%d} {name(spec)}",flush=True)
    return result


def historical_query():
    prior = pd.read_csv(HISTORICAL_LOCK,parse_dates=KEYS[1:],usecols=LABELS[:-1],float_precision="round_trip")
    return prior.loc[prior[DATE].dt.year.isin((2023,2024))&prior[DATE].dt.year.eq(prior.resolved_at.dt.year)].assign(
        split="historical").sort_values(KEYS,ignore_index=True)


def compare_years(known, prior, spec):
    metrics={}
    for year, rows in prior.groupby(prior[DATE].dt.year,sort=True):
        pred=calculate(known,rows,pd.Timestamp(year=year,month=1,day=1),spec)
        score=common.summarize(pred,common.budget(pred,29))
        score["macro_ap"]=np.mean([common.summarize(group,common.budget(group,29))["ap"] for _,group in pred.groupby("item")])
        metrics[year]=score
    values={label:[result[label] for result in metrics.values()] for label in ("macro_ap","ap","tp","detected")}
    return {f"{metric}_{year}":score for metric,seq in values.items() for year,score in zip(metrics,seq,strict=True)}


@threadpool_limits.wrap(limits=2)
def main():
    torch.set_num_threads(2)
    set_log_level("ERROR")
    OUT.mkdir(exist_ok=True)
    common.OUT=OUT
    frozen, manifest=load_diff_panel()
    protocol={
        "panel_sha256":manifest["sha256"],"seed":SEED,"reference":BASE,"architecture_grid":ARCH,
        "target":"observed +7 calendar days; +20% national price",
        "fit":"matched input, rows, 30 epochs and same initial seed; regression head, Fourier terms, or output loss vary",
        "screen":"fixed annual 2023/24 fits, choose within head type using mean macro AP and 29/crop hit counts",
        "final_choice":"Q2–Q4 2025 expanding validation, choose max AP and highest F1 no more FP than BCE control",
        "deployment":"same 2025 empirical FPR threshold, fixed 116 is a diagnostic",
    }
    (OUT/"protocol.json").write_text(json.dumps(protocol,indent=2),encoding="utf-8")
    known, query=model_rows(frozen,cohorts())
    _, old=model_rows(frozen,historical_query())
    cfg={name(spec):spec for spec in ARCH}
    record=[]
    for spec in (BASE,*[s for s in ARCH if s!=BASE]):
        if datetime.now(timezone.utc)>=STAGE1_END and record:
            break
        record.append(dict(candidate=name(spec),head=spec[0],**compare_years(known,old,spec)))
        pd.DataFrame(record).to_csv(OUT/"screen_2023_2024.csv",index=False)
    board=pd.DataFrame(record)
    board["hist_ap"]=.65*board[["macro_ap_2023","macro_ap_2024"]].mean(axis=1)+.35*board[["macro_ap_2023","macro_ap_2024"]].min(axis=1)
    board["hist_tp"]=board[["tp_2023","tp_2024"]].mean(axis=1)
    selected=[name(BASE)]
    for _, group in board.groupby("head",sort=True):
        for score in ("hist_tp","hist_ap"):
            selected.extend(group.sort_values([score,"candidate"],ascending=[False,True]).candidate.head(2))
    valid=query.loc[query.split.eq("validation")]
    initial=bce_annual()
    prior_oof=pd.read_csv(SOURCE/"validation_rolling_scores.csv",parse_dates=KEYS[1:])
    considered, validation = [], {}
    for cand in dict.fromkeys(selected):
        if datetime.now(timezone.utc)>=STAGE2_END and considered:
            break
        spec=cfg[cand]
        validation[cand]=calculate(known,valid,common.FOLDS[0],spec,initial)
        parts=[calculate(known,valid.loc[valid[DATE].ge(a)&valid[DATE].lt(b)],a,spec,prior_oof)
               for a,b in zip(common.FOLDS[1:-1],common.FOLDS[2:],strict=True)]
        considered.append(dict(candidate=cand,head=spec[0],**validate(validation[cand],parts,"score")))
        pd.DataFrame(considered).to_csv(OUT/"screen_2025.csv",index=False)
    narrowed=pd.DataFrame(considered)
    reference=narrowed.loc[narrowed.candidate.eq(name(BASE))].iloc[0]
    picks={name(BASE):["control"]}
    objective=(
        ("2025_AP",narrowed,"mean_ap"),
        ("2025_F1_no_more_FP",narrowed.loc[narrowed.fp.le(reference.fp)],"mean_f1"),
    )
    for tag, pop, goal in objective:
        current=pop.sort_values([goal,"fp","candidate"],ascending=[False,True,True]).candidate.iloc[0]
        picks.setdefault(current,[]).append(tag)
    (OUT/"selection_2025.json").write_text(json.dumps(picks,indent=2),encoding="utf-8")
    test=query.loc[query.split.eq("test")]
    original=pd.read_csv(SOURCE/"test_scores.csv",parse_dates=KEYS[1:])
    metrics, thresholds=[],{}
    for candidate in picks:
        forecast=calculate(known,test,common.FOLDS[-1],cfg[candidate],original)
        stats,thresholds[candidate]=common.evaluate(candidate,validation[candidate],forecast)
        metrics.extend(stats)
    pd.DataFrame(metrics).to_csv(OUT/"test_metrics.csv",index=False,encoding="utf-8-sig")
    (OUT/"thresholds_2025.json").write_text(json.dumps(thresholds,ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"{len(record)} early comparisons; {len(considered)} validation finalists; test {picks}",flush=True)


if __name__=="__main__":
    main()

