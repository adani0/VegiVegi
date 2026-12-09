"""Compare residual-basis and temporal mixer adaptations with a plain matched MLP."""

from itertools import product
import json
import math

import pandas as pd
import torch
from torch import nn
from torch.nn import functional as fn

import evaluate_fv2_next_distribution_rank as common
import evaluate_fv2_next_sequence_architectures as seq


ROOT=common.ROOT
OUT=ROOT/"model_results/fv2_next_multiscale_basis"
MODELS=("mlp","residual_basis","coarse_reconstruction","temporal_mixer")
INPUTS=("price","fv2_both","dynamic_weather_volume")
LOSSES=("bce","joint_return")
BASIC=seq.Encoder
LENGTH=seq.WINDOW


class MixingBlock(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.normalize=nn.LayerNorm(width)
        self.time=nn.Sequential(nn.Linear(LENGTH,LENGTH),nn.GELU(),nn.Dropout(.10),nn.Linear(LENGTH,LENGTH))
        self.features=nn.Sequential(nn.Linear(width,2*width),nn.SiLU(),nn.Dropout(.10),nn.Linear(2*width,width))

    def forward(self,x):
        ordered=self.normalize(x).transpose(1,2)
        first=x+self.time(ordered).transpose(1,2)
        return first+self.features(self.normalize(first))


class ResidualBlock(nn.Module):
    def __init__(self,channels,static,kernel,kind):
        super().__init__()
        self.kernel=kernel
        self.kind=kind
        self.channels=channels
        pieces=LENGTH//kernel
        if kind=="residual_basis":
            x=torch.linspace(-1,0,LENGTH)
            bases=torch.stack((torch.ones_like(x),x,x.square(),x.pow(3),torch.sin(2*math.pi*x),
                               torch.cos(2*math.pi*x),torch.sin(4*math.pi*x),torch.cos(4*math.pi*x)))
            self.register_buffer("basis",bases)
            knots=len(bases)
        else:
            knots=pieces
        self.paths=nn.Sequential(nn.Linear(channels*pieces+static,48),nn.LayerNorm(48),nn.SiLU(),
                                 nn.Dropout(.1),nn.Linear(48,48),nn.SiLU())
        self.support=nn.Linear(48,knots*channels)
        self.vote=nn.Linear(48,2)

    def forward(self, history, context):
        pool=fn.avg_pool1d(history.transpose(1,2),kernel_size=self.kernel)
        fitted=self.paths(torch.cat([pool.flatten(1),context],dim=1))
        components=self.support(fitted).reshape(len(history),self.channels,-1)
        if self.kind=="residual_basis":
            back=components@self.basis
        else:
            back=fn.interpolate(components,size=LENGTH,mode="linear",align_corners=False)
        return history-back.transpose(1,2),self.vote(fitted)


class Classifier(nn.Module):
    def __init__(self,mode,channels,context_dim):
        super().__init__()
        self.mode=mode
        if mode=="mlp":
            self.simple=BASIC("mlp",channels,context_dim)
        elif mode=="temporal_mixer":
            self.inp=nn.Linear(channels,24)
            self.mixes=nn.Sequential(MixingBlock(24),MixingBlock(24))
            self.combine=nn.Sequential(nn.Linear(context_dim+48,48),nn.LayerNorm(48),
                                       nn.SiLU(),nn.Dropout(.1),nn.Linear(48,2))
        else:
            scales=(1,1,1) if mode=="residual_basis" else (7,4,1)
            self.stack=nn.ModuleList(ResidualBlock(channels,context_dim,unit,mode) for unit in scales)

    def forward(self,x,context):
        if self.mode=="mlp":
            return self.simple(x,context)
        if self.mode=="temporal_mixer":
            seq_matrix=self.mixes(self.inp(x))
            return self.combine(torch.cat([seq_matrix[:,-1],seq_matrix.mean(dim=1),context],dim=1))
        signals=[]
        for module in self.stack:
            x,contribution=module(x,context)
            signals.append(contribution)
        return torch.stack(signals,dim=0).sum(dim=0)


def main():
    OUT.mkdir(exist_ok=True)
    common.OUT=OUT
    seq.Encoder=Classifier
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    device="cuda" if torch.cuda.is_available() else "cpu"
    panel,x,digest=seq.make_data()
    v=common.held("validation",panel)
    config={
        "dataset_sha256":digest,"label":"fixed 7 calendar days >=20% observed price",
        "target_adaptations":MODELS,"input_arms":INPUTS,"objectives":LOSSES,"device":device,
        "comparability":"same 28 observed inputs, model-independent folds, normalized on fitted rows, epochs/seed matched",
        "references":["https://arxiv.org/abs/1905.10437","https://arxiv.org/abs/2201.12886","https://arxiv.org/abs/2303.06053"],
        "note":"architectural ideas adapted to binary warning and auxiliary return, not replication of forecast methods",
        "selection":"2025 expanding quarters by AP, quota TP or forward-cut F1, own 2025 cutoff in 2026",
    }
    (OUT/"protocol.json").write_text(json.dumps(config,indent=2),encoding="utf-8")
    choices={}; cache=OUT/"validation"; cache.mkdir(exist_ok=True); metrics=[]
    configs=list(product(MODELS,INPUTS,LOSSES))
    for mode,arm,obj in configs:
        name=f"{mode}__{arm}__{obj}"
        choices[name]=(mode,arm,obj)
        dates=[]
        for a,b in zip(common.FOLDS[:-1],common.FOLDS[1:],strict=True):
            p=cache/f"{name}_{a:%Y%m%d}.csv"
            if p.exists():
                pred=pd.read_csv(p,parse_dates=common.KEYS[1:])
            else:
                section=v.loc[v[common.DATE].ge(a)&v[common.DATE].lt(b)]
                pred=seq.fitted(mode,obj,panel,section,x[arm],a,device,seq.SEEDS[:1])
                pred.to_csv(p,index=False)
            dates.append(pred)
        checks,_=common.screen(dates)
        metrics.append(dict(candidate=name,model=mode,arm=arm,objective=obj,**checks))
        pd.DataFrame(metrics).to_csv(OUT/"screen_2025.csv",index=False)
        print(f"{len(metrics)}/{len(configs)} {name} AP {checks['quarter_mean_ap']:.4f}",flush=True)
    table=pd.DataFrame(metrics)
    locked={}
    for _,frame in table.groupby("model"):
        for metric in ("quarter_mean_ap","quarter_budget_tp","forward_cut_f1"):
            best=frame.sort_values([metric,"candidate"],ascending=[False,True]).iloc[0].candidate
            locked.setdefault(best,[]).append(metric)
    (OUT/"selection_2025.json").write_text(json.dumps(locked,indent=2),encoding="utf-8")
    test=common.held("test",panel)
    scores={}; summary=[]
    for name in locked:
        mode,arm,obj=choices[name]
        va=seq.fitted(mode,obj,panel,v,x[arm],common.FOLDS[0],device,seq.SEEDS[:1])
        te=seq.fitted(mode,obj,panel,test,x[arm],common.FOLDS[-1],device,seq.SEEDS[:1])
        data,scores[name]=common.evaluate(name,va,te)
        summary.extend(data)
    pd.DataFrame(summary).to_csv(OUT/"test_metrics.csv",index=False,encoding="utf-8-sig")
    (OUT/"thresholds_2025.json").write_text(json.dumps(scores,ensure_ascii=False,indent=2),encoding="utf-8")


if __name__=="__main__":
    main()

