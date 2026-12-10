"""Compare training-history lengths and recent-sample weights using matched NeuralProphet fits."""

import argparse
from datetime import datetime, timezone
from itertools import product
import json

from neuralprophet import set_log_level
import numpy as np
import pandas as pd
from pytorch_lightning import callbacks as pl_callbacks
from scipy.special import expit
from threadpoolctl import threadpool_limits
import torch

from build_exact7_price_diff_panel import load_diff_panel
from evaluate_exact7_distribution import cohorts
from evaluate_fv2_neuralprophet_fit_protocol import DATE, KEYS, LABELS, ROOT, model_rows
from evaluate_fv2_next_np_epoch_average import EpochRecorder, average, replace
from evaluate_fv2_next_np_tail_objectives import forecast_logits, train_forecaster, validate
import evaluate_fv2_next_distribution_rank as common


OUT=ROOT/"model_results/fv2_next_np_recent_fit"
STOP=datetime.fromisoformat("2026-12-09T14:46:00+00:00")
FINISH=datetime.fromisoformat("2026-12-09T14:57:30+00:00")
SCHEDULE={
    "full":(None,1.),
    "last8":(8,1.),
    "last6":(6,1.),
    "last4":(4,1.),
    "last3":(3,1.),
    "taper125":(None,1.25),
    "taper200":(None,2.),
}
SEEDS=(20261204,*range(61301,61308))
LOSSES=("bce","ridge_02")
MODES=("last","last15")
POOLED=("initial","mean8")


def get_path(learn,query,seed,loss,weight):
    checkpoints=EpochRecorder()
    light={"enable_model_summary":False,"enable_progress_bar":False,"logger":False,"callbacks":[checkpoints]}
    options={"trainer_config":light,"newer_samples_weight":weight}
    model,inputs=train_forecaster(learn,query,seed,loss,options=options)
    assert len(checkpoints.history)==30
    last=expit(forecast_logits(model,inputs))
    replace(model.model,average(checkpoints.history[-15:]))
    middle=expit(forecast_logits(model,inputs))
    return np.column_stack([last,middle])


def score(known,sample,cutoff,mode,loss,deadline):
    period,weight=SCHEDULE[mode]
    used=known.loc[known.resolved_at.lt(cutoff)]
    if period is not None:
        used=used.loc[used[DATE].ge(cutoff-pd.DateOffset(years=period))]
    assert used.resolved_at.max()<cutoff<=sample[DATE].min()
    root=OUT/"scores"/f"{mode}__{loss}"/f"{cutoff:%Y%m%d}"
    root.mkdir(parents=True,exist_ok=True)
    out=[]
    for crop,test in sample.groupby("item",sort=True):
        train=used.loc[used.item.eq(crop)]
        test=test.sort_values(KEYS,ignore_index=True)
        fitted=[]
        for seed in SEEDS:
            file=root/f"{crop}_{seed}.csv"
            if file.exists():
                saved=pd.read_csv(file,parse_dates=KEYS[1:],float_precision="round_trip")
                pd.testing.assert_frame_equal(saved[KEYS],test[KEYS])
                values=saved[list(MODES)].to_numpy()
            else:
                if datetime.now(timezone.utc)>=deadline:
                    return None
                values=get_path(train,test,seed,loss,weight)
                row=test[KEYS].assign(last=values[:,0],last15=values[:,1],train_rows=len(train))
                scratch=file.with_suffix(".part")
                row.to_csv(scratch,index=False,encoding="utf-8-sig")
                scratch.replace(file)
            fitted.append(values)
        tensor=np.stack(fitted)
        matrix=np.column_stack([tensor[0],tensor.mean(axis=0)])
        labels=[f"{first}__{second}" for first,second in product(POOLED,MODES)]
        out.append(test[LABELS].assign(**dict(zip(labels,matrix.T,strict=True))))
    return pd.concat(out,ignore_index=True).sort_values(KEYS,ignore_index=True)


@threadpool_limits.wrap(limits=2)
def main():
    global OUT, STOP, FINISH
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=type(OUT), default=OUT)
    parser.add_argument("--screen-until", type=datetime.fromisoformat, default=STOP)
    parser.add_argument("--test-until", type=datetime.fromisoformat, default=FINISH)
    args = parser.parse_args()
    if args.screen_until.tzinfo is None or args.test_until.tzinfo is None:
        parser.error("Both deadlines must include a timezone.")
    if args.screen_until >= args.test_until:
        parser.error("The validation deadline must precede the test deadline.")
    OUT, STOP, FINISH = args.output.resolve(), args.screen_until, args.test_until
    OUT.mkdir(exist_ok=True)
    common.OUT=OUT
    set_log_level("ERROR")
    torch.set_num_threads(2)
    if not hasattr(pl_callbacks,"ProgressBarBase"):
        pl_callbacks.ProgressBarBase=pl_callbacks.ProgressBar
    panel,digest=load_diff_panel()
    known,query=model_rows(panel,cohorts())
    protocol=dict(
        panel= digest["sha256"],time_regime=SCHEDULE,seed_members=SEEDS,losses=LOSSES,
        fixed_rows="exact observed seven calendar days later ≥20 percent; 1191/1099",
        scope="same inputs, order of dates and architecture; training-history truncation or known date weights only",
        final_averages=MODES,phase="complete date/seed/crop setting first; stop fits before the deadline, choose on 2025 only",
        latest_new_validation_training=STOP.isoformat(), latest_new_test_training=FINISH.isoformat(),
        selector="Q2-Q4 2025 AP or maximum F1 with total FP no higher than same-initialization full unpenalized last",
    )
    (OUT/"protocol.json").write_text(json.dumps(protocol,indent=2),encoding="utf-8")
    v=query.loc[query.split.eq("validation")]
    order=list(product(SCHEDULE,LOSSES))
    statistics={}; registry={}; training=[]
    for mode,loss in order:
        if datetime.now(timezone.utc)>=STOP:
            break
        raw=score(known,v,common.FOLDS[0],mode,loss,STOP)
        if raw is None:
            break
        outcomes=[]
        for a,b in zip(common.FOLDS[1:-1],common.FOLDS[2:],strict=True):
            period=v.loc[v[DATE].ge(a)&v[DATE].lt(b)]
            current=score(known,period,a,mode,loss,STOP)
            if current is None:
                break
            outcomes.append(current)
            print(f"{mode} {loss} {a:%Y-%m-%d} complete",flush=True)
        if len(outcomes)!=3:
            break
        statistics[mode,loss]=raw
        for g,n in product(POOLED,MODES):
            field=f"{g}__{n}"
            label=f"{mode}__{loss}__{field}"
            registry[label]=(mode,loss,field)
            training.append(dict(candidate=label,group=g,mode=mode,loss=loss,averaging=n,
                                 **validate(raw,outcomes,field)))
        pd.DataFrame(training).to_csv(OUT/"screen_2025.csv",index=False,encoding="utf-8-sig")
    table=pd.DataFrame(training)
    assert len(table)>0
    picked={}
    for group,rows in table.groupby("group"):
        control=rows.loc[rows["mode"].eq("full")&rows.loss.eq("bce")&rows.averaging.eq("last")]
        reference=control.iloc[0]
        feasible=rows.loc[rows.fp.le(reference.fp)]
        for reason,by,scenario in (("control","mean_f1",control),("AP","mean_ap",rows),("F1","mean_f1",feasible)):
            pilot=scenario.sort_values([by,"fp","candidate"],ascending=[False,True,True]).iloc[0].candidate
            picked.setdefault(pilot,[]).append(reason)
    (OUT/"selection_2025.json").write_text(json.dumps(picked,indent=2),encoding="utf-8")
    t=query.loc[query.split.eq("test")]
    outcomes=[]; limits={}; forecasts={}
    for name in picked:
        mode,loss,field=registry[name]
        key=(mode,loss)
        if key not in forecasts:
            result=score(known,t,common.FOLDS[-1],mode,loss,FINISH)
            if result is None:
                break
            forecasts[key]=result
        v0=statistics[key].assign(score=statistics[key][field])
        t0=forecasts[key].assign(score=forecasts[key][field])
        rows,limits[name]=common.evaluate(name,v0,t0)
        outcomes.extend(rows)
        pd.DataFrame(outcomes).to_csv(OUT/"test_metrics.csv",index=False,encoding="utf-8-sig")
        (OUT/"thresholds_2025.json").write_text(json.dumps(limits,ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"{len(training)} validation rules; {len(limits)}/{len(picked)} frozen tests were evaluated.",flush=True)


if __name__=="__main__":
    main()
