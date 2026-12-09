"""Re-test spectral forecast encoders under the same current fv2 design."""
from __future__ import annotations
from itertools import product
import json

import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F

import evaluate_fv2_next_distribution_rank as shared
from evaluate_fv2_next_distribution_rank import DATE,FOLDS,KEYS,ROOT
import evaluate_fv2_next_sequence_architectures as seq

OUT = ROOT / "model_results/fv2_next_fno_controlled"
ENCODERS = ("fourier_4","fourier_8","fourier_12")
ARMS = ("price","fv2_both","dynamic_weather_volume")
OBJECTIVES = ("bce","joint_return","balanced")
WIDTH = 32
SEEDS = (1905,2987,7119)


class FourierBlock(nn.Module):
    def __init__(self,modes):
        super().__init__()
        self.spectral = nn.Parameter(.045 * torch.randn(WIDTH,WIDTH,modes,dtype=torch.cfloat))
        self.local = nn.Conv1d(WIDTH,WIDTH,1)
        self.norm = nn.LayerNorm(WIDTH)

    def forward(self,x):
        raw = x.transpose(1,2)
        frequency = torch.fft.rfft(raw,dim=-1)
        retained = self.spectral.shape[-1]
        update = torch.einsum("bif,iof->bof",frequency[:,:,:retained],self.spectral)
        padded = F.pad(update,(0,frequency.shape[-1]-retained))
        transformed = torch.fft.irfft(padded,n=raw.shape[-1],dim=-1)
        return self.norm(x+F.silu(transformed+self.local(raw)).transpose(1,2))


class FourierDecision(nn.Module):
    def __init__(self, family, channels, static_dim):
        super().__init__()
        modes = int(family.split("_")[-1])
        self.initial = nn.Linear(channels,WIDTH)
        self.blocks = nn.ModuleList(FourierBlock(modes) for _ in range(2))
        self.head = nn.Sequential(nn.Linear(2*WIDTH+static_dim,WIDTH),nn.LayerNorm(WIDTH),
                                  nn.SiLU(),nn.Dropout(.1),nn.Linear(WIDTH,2))

    def forward(self, windows, context):
        x = self.initial(windows)
        for layer in self.blocks:
            x = layer(x)
        return self.head(torch.cat([x[:,-1],x.mean(dim=1),context],dim=1))


def main():
    OUT.mkdir(exist_ok=True)
    shared.OUT = OUT
    seq.Encoder = FourierDecision
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    device="cuda" if torch.cuda.is_available() else "cpu"
    panel,inputs,digest=seq.make_data()
    val=shared.held("validation",panel)
    protocol = {"data_sha256":digest,"target":"fixed fv2 +7 calendar days +20%",
                "source":"https://arxiv.org/abs/2010.08895","comparison":"same three inputs and three objectives as matched sequence study",
                "training":"known t+7 labels strictly prior fold; two spectral blocks; fixed seed/epochs",
                "epochs":seq.EPOCHS,"modes":ENCODERS,"device":device,
                "selectors":["quarter_mean_ap","quarter_budget_tp","forward_cut_f1"]}
    (OUT / "protocol.json").write_text(json.dumps(protocol,indent=2),encoding="utf-8")
    cache=OUT / "validation"
    cache.mkdir(exist_ok=True)
    present={f.name for f in cache.iterdir()}
    rows=[]
    for family,arm,objective in product(ENCODERS,ARMS,OBJECTIVES):
        name="__".join((family,arm,objective))
        folds=[]
        for a,b in zip(FOLDS[:-1],FOLDS[1:],strict=True):
            p=cache/f"{name}_{a:%Y%m%d}.csv"
            if p.name in present:
                frames=pd.read_csv(p,parse_dates=KEYS[1:])
            else:
                query=val.loc[val[DATE].ge(a)&val[DATE].lt(b)]
                frames=seq.fitted(family,objective,panel,query,inputs[arm],a,device,SEEDS[:1])
                frames.to_csv(p,index=False)
            folds.append(frames)
        info,_=shared.screen(folds)
        rows.append({"candidate":name,"family":family,"input":arm,"objective":objective,**info})
        pd.DataFrame(rows).to_csv(OUT / "screen_2025.csv",index=False)
        print(f"{len(rows)}/27 {name} AP={info['quarter_mean_ap']:.4f}",flush=True)
    data=pd.DataFrame(rows)
    chosen=set()
    for _,part in data.groupby("family"):
        for rule in protocol["selectors"]:
            chosen.add(part.sort_values([rule,"candidate"],ascending=[False,True]).iloc[0].candidate)
    best = data.sort_values(["quarter_mean_ap","candidate"],ascending=[False,True]).iloc[0].candidate
    chosen.add(best+"__three_seeds")
    (OUT / "selection_2025.json").write_text(json.dumps(sorted(chosen),indent=2),encoding="utf-8")
    test=shared.held("test",panel)
    stats,limits=[],{}
    for name in sorted(chosen):
        family,arm,objective=name.split("__")[:3]
        seeds=SEEDS if name.endswith("__three_seeds") else SEEDS[:1]
        v=seq.fitted(family,objective,panel,val,inputs[arm],FOLDS[0],device,seeds)
        t=seq.fitted(family,objective,panel,test,inputs[arm],FOLDS[-1],device,seeds)
        result,limits[name]=shared.evaluate(name,v,t)
        stats.extend(result)
    pd.DataFrame(stats).to_csv(OUT/"test_metrics.csv",index=False,encoding="utf-8-sig")
    (OUT/"thresholds_2025.json").write_text(json.dumps(limits,ensure_ascii=False,indent=2),encoding="utf-8")


if __name__ == "__main__":
    main()

