"""Compare matched direct classifiers with historical-only masked pretraining."""
from __future__ import annotations
from itertools import product
import json

import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F

import evaluate_fv2_next_distribution_rank as shared
from evaluate_fv2_next_distribution_rank import DATE,FOLDS,KEYS,ROOT
from evaluate_fv2_next_sequence_architectures import make_data

OUT = ROOT / "model_results/fv2_next_representation"
FIT = ("scratch","masked_finetune","masked_frozen","return_pretrain","contrastive_finetune")
INPUTS = ("price","fv2_both","dynamic_weather_volume")
TRUNKS = ("attention","gru")
SEEDS = (241,)
HIDDEN = 32
PRE_EPOCHS = 18
CLASS_EPOCHS = 20


class Backbone(nn.Module):
    def __init__(self, kind, variables, static):
        super().__init__()
        self.kind = kind
        self.stem = nn.Linear(variables + 1,HIDDEN)
        self.pos = nn.Parameter(torch.zeros(28,HIDDEN))
        if kind == "gru":
            self.encoder = nn.GRU(HIDDEN,HIDDEN,batch_first=True)
        else:
            layer = nn.TransformerEncoderLayer(HIDDEN,4,2*HIDDEN,.1,batch_first=True,
                                               norm_first=True,activation="gelu")
            self.encoder = nn.TransformerEncoder(layer,2,enable_nested_tensor=False)
        self.loc = nn.Sequential(nn.Linear(2*HIDDEN + static,HIDDEN),nn.SiLU(),nn.Linear(HIDDEN,1))
        self.project = nn.Linear(2*HIDDEN, 24)
        self.reconstruct = nn.Linear(HIDDEN,variables)
        self.head = nn.Sequential(nn.Linear(2*HIDDEN+static,HIDDEN),nn.LayerNorm(HIDDEN),
                                  nn.SiLU(),nn.Dropout(.10),nn.Linear(HIDDEN,1))

    def sequence(self, x, mask=None):
        if mask is None:
            mask = torch.zeros(x.shape[:2],dtype=torch.bool,device=x.device)
        y = torch.cat([x.masked_fill(mask.unsqueeze(-1),0),mask.unsqueeze(-1).float()],dim=-1)
        code = self.encoder(self.stem(y)+self.pos)
        return code[0] if self.kind=="gru" else code

    def pooled(self, code):
        return torch.cat([code[:,-1],code.mean(dim=1)],dim=-1)

    def predict(self,x,s):
        return self.head(torch.cat([self.pooled(self.sequence(x)),s],dim=-1)).squeeze(-1)


def hide(x):
    start = torch.rand(x.shape[:2],device=x.device) < .11
    result = start | torch.roll(start,1,dims=1) | torch.roll(start,2,dims=1)
    return result


def prep(array, train_x, device):
    mean = np.nanmean(train_x,axis=tuple(range(train_x.ndim - 1)))
    std = np.nanstd(train_x,axis=tuple(range(train_x.ndim - 1))).clip(1e-5)
    x = np.nan_to_num(((array-mean)/std).clip(-8,8))
    return torch.tensor(x,dtype=torch.float32,device=device)


def fit_predict(study,kind,train,query,inputs,device,seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    seq, context = inputs
    it,iq = train.seq_id.to_numpy(),query.seq_id.to_numpy()
    x = prep(seq[it],seq[it],device)
    z = prep(seq[iq],seq[it],device)
    a = prep(context[it],context[it],device)
    b = prep(context[iq],context[it],device)
    r = torch.tensor(train.log_return.to_numpy(copy=True),dtype=torch.float32,device=device)
    r = r/r.std().clamp_min(.05)
    y = torch.tensor(train.spike_label.to_numpy(copy=True),dtype=torch.float32,device=device)
    network = Backbone(kind,x.shape[-1],a.shape[-1]).to(device)
    if study != "scratch":
        pre_optimizer = torch.optim.AdamW(network.parameters(),lr=.002,weight_decay=.012)
        for _ in range(PRE_EPOCHS):
            for group in torch.randperm(len(x),device=device).split(256):
                v, c = x[group],a[group]
                if study.startswith("masked"):
                    mask = hide(v)
                    code = network.sequence(v,mask)
                    decoded = network.reconstruct(code)
                    loss = F.smooth_l1_loss(decoded[mask],v[mask])
                elif study=="return_pretrain":
                    code = network.pooled(network.sequence(v))
                    loss = F.smooth_l1_loss(network.loc(torch.cat([code,c],dim=1)).squeeze(1),r[group])
                else:
                    mask_1, mask_2 = hide(v),hide(v)
                    h = network.project(network.pooled(network.sequence(v,mask_1)))
                    j = network.project(network.pooled(network.sequence(v,mask_2)))
                    sim = F.normalize(h,dim=1) @ F.normalize(j,dim=1).T / .2
                    targets = torch.arange(len(v),device=device)
                    loss = .5*(F.cross_entropy(sim,targets)+F.cross_entropy(sim.T,targets))
                pre_optimizer.zero_grad(set_to_none=True)
                loss.backward()
                pre_optimizer.step()

    if study == "masked_frozen":
        network.eval()
        with torch.no_grad():
            x = torch.cat([network.pooled(network.sequence(chunk)) for chunk in x.split(512)])
            z = torch.cat([network.pooled(network.sequence(chunk)) for chunk in z.split(512)])
        parameters = network.head.parameters()
    else:
        parameters = network.parameters()
    optimizer = torch.optim.AdamW(parameters,lr=.0015,weight_decay=.014)
    network.train()
    for _ in range(CLASS_EPOCHS):
        for rows in torch.randperm(len(y),device=device).split(384):
            if study == "masked_frozen":
                logits = network.head(torch.cat([x[rows],a[rows]],dim=1)).squeeze(-1)
            else:
                logits = network.predict(x[rows],a[rows])
            loss = F.binary_cross_entropy_with_logits(logits,y[rows])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
    network.eval()
    with torch.no_grad():
        logits = network.head(torch.cat([z,b],dim=1)).squeeze(-1) if study=="masked_frozen" else network.predict(z,b)
        output = torch.sigmoid(logits).detach().cpu().numpy().astype(float)
    assert np.isfinite(output).all()
    return output


def infer(study,kind,panel,query,features,date,device,seeds):
    train = panel.loc[panel.resolved_at.lt(date)]
    assert train.resolved_at.max() < date <= query[DATE].min()
    probs = [fit_predict(study,kind,train,query,features,device,seed) for seed in seeds]
    return query[KEYS+["spike_label","run_id"]].assign(score=np.mean(probs,axis=0))


def main():
    OUT.mkdir(exist_ok=True)
    shared.OUT = OUT
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    panel, inputs, digest = make_data()
    valid = shared.held("validation",panel)
    protocol = {"data_sha256":digest,"source":"https://arxiv.org/abs/2303.00320",
                "focus":"small matched pretraining ablation; not exact TimeMAE reproduction",
                "historical_feature_cut":"only labelled training cohort with outcomes resolved before cutoff",
                "target":"original fv2 exact 7 days +20%",
                "pre_epochs":PRE_EPOCHS,"class_epochs":CLASS_EPOCHS,"seeds":SEEDS,
                "methods":FIT,"architectures":TRUNKS,"inputs":INPUTS,"device":device,
                "selection":["quarter_mean_ap","quarter_budget_tp","forward_cut_f1"]}
    (OUT / "protocol.json").write_text(json.dumps(protocol,indent=2),encoding="utf-8")
    cache = OUT / "validation"
    cache.mkdir(exist_ok=True)
    done = {p.name for p in cache.iterdir()}
    rows = []
    for kind,mode,arm in product(TRUNKS,FIT,INPUTS):
        name = "__".join((kind,mode,arm))
        frames = []
        for start,end in zip(FOLDS[:-1],FOLDS[1:],strict=True):
            path = cache / f"{name}_{start:%Y%m%d}.csv"
            if path.name in done:
                frame = pd.read_csv(path,parse_dates=KEYS[1:])
            else:
                subset = valid.loc[valid[DATE].ge(start) & valid[DATE].lt(end)]
                frame = infer(mode,kind,panel,subset,inputs[arm],start,device,SEEDS[:1])
                frame.to_csv(path,index=False)
            frames.append(frame)
        summary,_ = shared.screen(frames)
        rows.append(dict(candidate=name,architecture=kind,pretraining=mode,input=arm,**summary))
        pd.DataFrame(rows).to_csv(OUT / "screen_2025.csv",index=False)
        print(f"{len(rows)}/30 {name} AP={summary['quarter_mean_ap']:.4f}",flush=True)
    board = pd.DataFrame(rows)
    nominations = set()
    for _, grouped in board.groupby("pretraining"):
        best = grouped.sort_values(["quarter_mean_ap","candidate"],ascending=[False,True]).iloc[0].candidate
        nominations.add(best)
    for crit in protocol["selection"]:
        nominations.add(board.sort_values([crit,"candidate"],ascending=[False,True]).iloc[0].candidate)
    nominees = [name.split("__") for name in list(nominations)]
    nominations.update(f"{kind}__scratch__{arm}" for kind,_,arm in nominees)
    (OUT / "selection_2025.json").write_text(json.dumps(sorted(nominations),indent=2),encoding="utf-8")
    test = shared.held("test",panel)
    output, cutoffs = [],{}
    for name in sorted(nominations):
        kind,mode,arm = name.split("__")
        v = infer(mode,kind,panel,valid,inputs[arm],FOLDS[0],device,SEEDS[:1])
        t = infer(mode,kind,panel,test,inputs[arm],FOLDS[-1],device,SEEDS[:1])
        result,cutoffs[name] = shared.evaluate(name,v,t)
        output.extend(result)
    pd.DataFrame(output).to_csv(OUT / "test_metrics.csv",index=False,encoding="utf-8-sig")
    (OUT / "thresholds_2025.json").write_text(json.dumps(cutoffs,ensure_ascii=False,indent=2),encoding="utf-8")


if __name__ == "__main__":
    main()

