"""Train a same-day classifier with earlier-known multiple-horizon price auxiliaries."""

from itertools import product
import json

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as fn

import evaluate_fv2_next_distribution_rank as common
from evaluate_fv2_next_distribution_rank import DATA, DATE, FOLDS, KEYS, PRICE, ROOT
import evaluate_fv2_next_sequence_architectures as seq
from evaluate_fv2_next_fno_controlled import FourierBlock


OUT=ROOT/"model_results/fv2_next_horizon_multitask"
MODELS=("mlp","fno4","fno8")
INPUTS=("fv2_both","dynamic_weather_volume")
OBJECTIVES=("binary","return7","multi_return","multi_event","multi_joint","multi_smooth")
HORIZONS=np.array([1,3,5,7,9,11,14])
SEED=1905
H7=int(np.flatnonzero(HORIZONS==7)[0])
OUT_SIZE=1+2*len(HORIZONS)
EPOCHS=24


class MultiHead(nn.Module):
    def __init__(self,name,channels,statics):
        super().__init__()
        self.spectral=name.startswith("fno")
        if self.spectral:
            self.project=nn.Linear(channels,32)
            self.flow=nn.Sequential(FourierBlock(int(name[3:])),FourierBlock(int(name[3:])))
            size=64+statics
        else:
            size=seq.WINDOW*channels+statics
        self.regressor=nn.Sequential(nn.Linear(size,64),nn.LayerNorm(64),nn.SiLU(),nn.Dropout(.1),
                                     nn.Linear(64,32),nn.SiLU(),nn.Linear(32,OUT_SIZE))

    def forward(self,x,context):
        if self.spectral:
            window=self.flow(self.project(x))
            x=torch.cat([window[:,-1],window.mean(dim=1)],dim=1)
        else:
            x=x.flatten(1)
        return self.regressor(torch.cat([x,context],dim=1))


def load_panel():
    panel,matrix,digest=seq.make_data()
    spec=json.loads((DATA/"manifest.json").read_text(encoding="utf-8"))
    raw=pd.read_csv(DATA/spec["panel"],usecols=KEYS[:2]+[PRICE],parse_dates=[DATE],float_precision="round_trip")
    daily=raw.set_index(KEYS[:2])[PRICE]
    assert daily.index.is_unique
    outcome=[]
    for days in HORIZONS:
        target=panel[KEYS[:2]].assign(**{DATE:panel[DATE]+pd.to_timedelta(days,unit="D")})
        actual=daily.reindex(pd.MultiIndex.from_frame(target)).to_numpy(float)
        outcome.append(np.log(actual/panel.origin_price.to_numpy()))
    trajectory=np.column_stack(outcome)
    np.testing.assert_allclose(trajectory[:,H7],panel.log_return.to_numpy(),atol=1e-12,rtol=1e-12)
    return panel.assign(trajectory_id=np.arange(len(panel))),matrix,trajectory,digest


def standardize(training, testing, axis, device):
    loc=np.nanmean(training,axis=axis)
    sd=np.nanstd(training,axis=axis).clip(1e-5)
    def as_tensor(values):
        return torch.tensor(np.nan_to_num(((values-loc)/sd).clip(-8,8)),dtype=torch.float32,device=device)
    return as_tensor(training),as_tensor(testing)


def fit(name,objective,panel,query,inputs,trajectory,cutoff,device):
    train=panel.loc[panel.resolved_at.lt(cutoff)]
    assert train.resolved_at.max()<cutoff<=query[DATE].min()
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    sequence,context=inputs
    it,iq=train.seq_id.to_numpy(),query.seq_id.to_numpy()
    x,z=standardize(sequence[it],sequence[iq],(0,1),device)
    u,w=standardize(context[it],context[iq],0,device)
    valid_time=train[DATE].to_numpy(dtype="datetime64[D]")[:,None]+HORIZONS.astype("timedelta64[D]")
    future=trajectory[train.trajectory_id.to_numpy()]
    available=(valid_time<cutoff.to_datetime64())&np.isfinite(future)
    assert available[:,H7].all()
    labels=torch.tensor(train.spike_label.to_numpy(),dtype=torch.float32,device=device)
    y_return=torch.tensor(np.where(available,future,0.),dtype=torch.float32,device=device)
    y_spike=(y_return>=np.log1p(.20)).float()
    zmask=torch.tensor(available,dtype=torch.bool,device=device)
    variance=y_return[zmask].std().clamp(.05)
    net=MultiHead(name,sequence.shape[-1],context.shape[-1]).to(device)
    step=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.015)
    net.train()
    for _ in range(EPOCHS):
        for b in torch.randperm(len(x),device=device).split(384):
            output=net(x[b],u[b])
            risk, q_return, q_spike=output[:,0],output[:,1:1+len(HORIZONS)],output[:,1+len(HORIZONS):]
            loss=fn.binary_cross_entropy_with_logits(risk,labels[b])
            if objective=="return7":
                loss=loss+.35*fn.smooth_l1_loss(q_return[:,H7],y_return[b,H7]/variance)
            if objective in ("multi_return","multi_joint","multi_smooth"):
                loss=loss+.35*fn.smooth_l1_loss(q_return[zmask[b]],(y_return[b]/variance)[zmask[b]])
            if objective in ("multi_event","multi_joint","multi_smooth"):
                aux_mask=zmask[b].clone()
                aux_mask[:,H7]=False
                loss=loss+.35*fn.binary_cross_entropy_with_logits(q_spike[aux_mask],y_spike[b][aux_mask])
            if objective=="multi_smooth":
                loss=loss+.04*q_return.diff(n=2,dim=1).square().mean()
            step.zero_grad(set_to_none=True)
            loss.backward()
            step.step()
    net.eval()
    with torch.inference_mode():
        score=torch.sigmoid(net(z,w)[:,0]).cpu().numpy().astype(float)
    assert np.isfinite(score).all()
    return query[KEYS+["spike_label","run_id"]].assign(score=score)


def predict(panel,held,inputs,trajectory,cut,device,settings):
    model,arm,loss=settings
    return fit(model,loss,panel,held,inputs[arm],trajectory,cut,device)


def main():
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    device="cuda" if torch.cuda.is_available() else "cpu"
    OUT.mkdir(exist_ok=True)
    common.OUT=OUT
    panel,inputs,mechanism,digest=load_panel()
    record=dict(
        dataset_sha256=digest,target="observed exactly +7 calendar days >= +20%", horizons=HORIZONS.tolist(),
        objectives=OBJECTIVES,models=MODELS,inputs=INPUTS,device=device,epochs=EPOCHS,seed=SEED,
        target_availability="each auxiliary cell must have traded at that horizon with last day strictly before fold",
        controls="same training row, input, network size, random order and main BCE loss with or without other horizons",
        rule_2025={"selection":"quarter AP or operating F1 constrained by same model and input control FP",
                   "threshold":"separate Jan 2025 fit, 10% of 2025 negatives per item"},
    )
    (OUT/"protocol.json").write_text(json.dumps(record,indent=2),encoding="utf-8")
    valid=common.held("validation",panel)
    registry, ledger, selected = {},[],{}
    cache=OUT/"validation"
    cache.mkdir(exist_ok=True)
    schedule=list(product(MODELS,INPUTS,OBJECTIVES))
    for setting in schedule:
        name="__".join(setting)
        registry[name]=setting
        scores=[]
        for a,b in zip(FOLDS[:-1],FOLDS[1:],strict=True):
            path=cache/f"{name}_{a:%Y%m%d}.csv"
            sample=valid.loc[valid[DATE].ge(a)&valid[DATE].lt(b)]
            if path.exists():
                p=pd.read_csv(path,parse_dates=KEYS[1:])
                pd.testing.assert_frame_equal(p[KEYS],sample[KEYS].reset_index(drop=True),check_dtype=False)
            else:
                p=predict(panel,sample,inputs,mechanism,a,device,setting)
                p.to_csv(path,index=False)
            scores.append(p)
        stats,_=common.screen(scores)
        family,arm,obj=setting
        ledger.append(dict(candidate=name,model=family,arm=arm,objective=obj,**stats))
        pd.DataFrame(ledger).to_csv(OUT/"screen_2025.csv",index=False)
        print(f"{len(ledger)}/{len(schedule)} {name} mean AP {stats['quarter_mean_ap']:.4f}",flush=True)
    board=pd.DataFrame(ledger)
    for _,g in board.groupby(["model","arm"]):
        baseline=g.loc[g.objective.eq("binary")].iloc[0]
        eligible=g.loc[g.forward_cut_fp.le(baseline.forward_cut_fp)]
        for subset,measure in ((g,"quarter_mean_ap"),(eligible,"forward_cut_f1"),(g,"quarter_budget_tp")):
            best=subset.sort_values([measure,"candidate"],ascending=[False,True]).iloc[0].candidate
            selected.setdefault(best,[]).append(measure)
        selected.setdefault(baseline.candidate,[]).append("control")
    (OUT/"selection_2025.json").write_text(json.dumps(selected,indent=2),encoding="utf-8")
    held=common.held("test",panel)
    score, thresholds = [],{}
    for candidate in selected:
        setting=registry[candidate]
        v=predict(panel,valid,inputs,mechanism,FOLDS[0],device,setting)
        t=predict(panel,held,inputs,mechanism,FOLDS[-1],device,setting)
        rows,thresholds[candidate]=common.evaluate(candidate,v,t)
        score.extend(rows)
    pd.DataFrame(score).to_csv(OUT/"test_metrics.csv",index=False,encoding="utf-8-sig")
    (OUT/"thresholds_2025.json").write_text(json.dumps(thresholds,ensure_ascii=False,indent=2),encoding="utf-8")


if __name__=="__main__":
    main()

