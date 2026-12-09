"""Compare the final NeuralProphet iterate with averaged points on the same training path."""

import json
from itertools import product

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
from evaluate_fv2_next_np_tail_objectives import forecast_logits, train_forecaster, validate
import evaluate_fv2_next_distribution_rank as common


OUT=ROOT/"model_results/fv2_next_np_epoch_average"
SEEDS=(20261204,52301,52302,52303)
LOSSES=("bce","ridge_02")
TYPES=("last","weight_last5","weight_last10","weight_last15","weight_recent","snapshot5")
GROUPS=("initial","mean_four")


class EpochRecorder(pl_callbacks.Callback):
    def __init__(self):
        self.history=[]

    def on_train_epoch_end(self, trainer, pl_module):
        self.history.append({name:value.detach().clone().cpu() for name,value in pl_module.named_parameters()})


def replace(model, checkpoint):
    with torch.no_grad():
        for name,current in model.named_parameters():
            current.copy_(checkpoint[name].to(device=current.device))


def average(history, weights=None):
    if weights is None:
        weights=np.repeat(1/len(history),len(history))
    out={}
    for name in history[0]:
        out[name]=sum(scale*epoch[name] for scale,epoch in zip(weights,history,strict=True))
    return out


def score_path(train, sample, seed, loss):
    snapshots=EpochRecorder()
    cfg={"enable_model_summary":False,"enable_progress_bar":False,"logger":False,"callbacks":[snapshots]}
    model, inputs=train_forecaster(train,sample,seed,loss,options={"trainer_config":cfg})
    assert len(snapshots.history)==30
    fitted=model.model
    result={"last":expit(forecast_logits(model,inputs))}
    for num in (5,10,15):
        replace(fitted,average(snapshots.history[-num:]))
        result[f"weight_last{num}"]=expit(forecast_logits(model,inputs))
    coeff=.85**np.arange(14,-1,-1)
    replace(fitted,average(snapshots.history[-15:],coeff/coeff.sum()))
    result["weight_recent"]=expit(forecast_logits(model,inputs))
    votes=[]
    for epoch in (10,15,20,25,30):
        replace(fitted,snapshots.history[epoch-1])
        votes.append(expit(forecast_logits(model,inputs)))
    result["snapshot5"]=np.mean(votes,axis=0)
    return result


def predict(known, held, start, loss):
    dir=OUT/"scores"/loss/f"{start:%Y%m%d}"
    dir.mkdir(parents=True,exist_ok=True)
    frames=[]
    for crop,rows in held.groupby("item",sort=True):
        rows=rows.sort_values(KEYS,ignore_index=True)
        train=known.loc[known.item.eq(crop)&known.resolved_at.lt(start)]
        assert train.resolved_at.max() < start <= rows[DATE].min()
        saved=[]
        for seed in SEEDS:
            file=dir/f"{crop}_{seed}.csv"
            if file.exists():
                cached=pd.read_csv(file,parse_dates=KEYS[1:],float_precision="round_trip")
                pd.testing.assert_frame_equal(cached[KEYS],rows[KEYS])
                values=cached[list(TYPES)].to_numpy()
            else:
                outcome=score_path(train,rows,seed,loss)
                values=np.column_stack([outcome[p] for p in TYPES])
                rows[KEYS].assign(**outcome).to_csv(file,index=False,encoding="utf-8-sig")
            saved.append(values)
        packed=np.stack(saved)
        all_scores=np.column_stack([packed[0],packed.mean(axis=0)])
        fields=["__".join((group,method)) for group,method in product(GROUPS,TYPES)]
        frames.append(rows[LABELS].assign(**dict(zip(fields,all_scores.T,strict=True))))
    return pd.concat(frames,ignore_index=True).sort_values(KEYS,ignore_index=True)


@threadpool_limits.wrap(limits=2)
def main():
    OUT.mkdir(exist_ok=True)
    common.OUT=OUT
    set_log_level("ERROR")
    # NeuralProphet 0.9 checks the old Lightning class name when callbacks are present.
    if not hasattr(pl_callbacks, "ProgressBarBase"):
        pl_callbacks.ProgressBarBase = pl_callbacks.ProgressBar
    torch.set_num_threads(2)
    panel,d=load_diff_panel()
    known,held=model_rows(panel,cohorts())
    rule=dict(
        panel_sha256=d["sha256"], loss=LOSSES,seeds=SEEDS,choices=TYPES,
        target="fixed up 20 percent seven calendar days ahead",
        note="Averaging weights along the original optimization schedule, same model, inputs and training rows",
        source="https://arxiv.org/abs/1803.05407",
        validation="Q2–Q4 2025 expanding; AP winner and operating F1 at no more FP than same-group last-epoch BCE",
    )
    (OUT/"protocol.json").write_text(json.dumps(rule,indent=2),encoding="utf-8")
    v=held.loc[held.split.eq("validation")]
    annual={}; cases={}; board=[]
    for loss in LOSSES:
        annual[loss]=predict(known,v,common.FOLDS[0],loss)
        quarters=[]
        for a,b in zip(common.FOLDS[1:-1],common.FOLDS[2:],strict=True):
            quarters.append(predict(known,v.loc[v[DATE].ge(a)&v[DATE].lt(b)],a,loss))
            print(f"{loss} scored {a:%Y-%m-%d}",flush=True)
        for group,method in product(GROUPS,TYPES):
            style=f"{group}__{method}"
            name=f"{loss}__{style}"
            cases[name]=(loss,style)
            board.append(dict(candidate=name,loss=loss,group=group,method=method,**validate(annual[loss],quarters,style)))
        pd.DataFrame(board).to_csv(OUT/"screen_2025.csv",index=False)
    findings=pd.DataFrame(board)
    choices={}
    for group,part in findings.groupby("group"):
        controls=part.loc[part.method.eq("last")&part.loss.eq("bce")]
        options=part.loc[part.fp.le(controls.fp.iloc[0])]
        for role,col,rows in (("control","mean_ap",controls),("AP","mean_ap",part),("F1","mean_f1",options)):
            best=rows.sort_values([col,"fp","candidate"],ascending=[False,True,True]).iloc[0].candidate
            choices.setdefault(best,[]).append(role)
    (OUT/"selection_2025.json").write_text(json.dumps(choices,indent=2),encoding="utf-8")
    t=held.loc[held.split.eq("test")]
    test={}; stats=[]; limits={}
    for name in choices:
        loss,field=cases[name]
        if loss not in test:
            test[loss]=predict(known,t,common.FOLDS[-1],loss)
        old=annual[loss].assign(score=annual[loss][field])
        new=test[loss].assign(score=test[loss][field])
        report,limits[name]=common.evaluate(name,old,new)
        stats.extend(report)
    pd.DataFrame(stats).to_csv(OUT/"test_metrics.csv",index=False,encoding="utf-8-sig")
    (OUT/"thresholds_2025.json").write_text(json.dumps(limits,ensure_ascii=False,indent=2),encoding="utf-8")


if __name__=="__main__":
    main()
