"""Compare fixed random convolution features with raw-window controls."""
from __future__ import annotations

from itertools import product
import json

from lightgbm import LGBMClassifier
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn.functional as F

import evaluate_fv2_next_distribution_rank as shared
from evaluate_fv2_next_distribution_rank import DATE, FOLDS, KEYS, ROOT, TREE
from evaluate_fv2_next_sequence_architectures import make_data

OUT = ROOT / "model_results/fv2_next_rocket"
MODES = ("raw_window", "ppv_max", "ppv_max_diff")
METHODS = ("logistic_low", "logistic_mid", "logistic_high", "lgb")
ARMS = ("price", "fv2_both", "dynamic_weather_volume")
FILTER_SPEC = ((3,1),(5,1),(7,1),(9,1),(3,3),(5,3),(7,3),(9,3))
FILTERS = 24
SEED = 483729


def transformed(seq, cutoff_indices, device, include_diff):
    gen = np.random.default_rng(SEED)
    base_x = seq if not include_diff else np.concatenate(
        [seq, np.diff(seq, axis=1, prepend=seq[:, :1])], axis=2)
    means = np.nanmean(base_x[cutoff_indices], axis=(0,1))
    scales = np.nanstd(base_x[cutoff_indices], axis=(0,1)).clip(1e-5)
    normalized = np.nan_to_num(((base_x-means)/scales).clip(-8,8))
    x = torch.tensor(normalized.transpose(0,2,1).copy(), dtype=torch.float32, device=device)
    out = []
    for width, dilation in FILTER_SPEC:
        filters = np.zeros((FILTERS, x.shape[1], width),dtype=np.float32)
        for j in range(FILTERS):
            channel_count = min(x.shape[1], int(gen.integers(1,4)))
            active = gen.choice(x.shape[1],size=channel_count,replace=False)
            chosen = gen.normal(size=(len(active),width))
            chosen -= chosen.mean(axis=1,keepdims=True)
            filters[j,active] = chosen / max(np.linalg.norm(chosen),1e-5)
        weights = torch.as_tensor(filters,device=device)
        context = gen.choice(cutoff_indices, min(len(cutoff_indices),360), replace=False)
        with torch.inference_mode():
            train_z = F.conv1d(x[context],weights,dilation=dilation)
            train_z = train_z.transpose(0,1).flatten(1)
            bias = torch.quantile(train_z,torch.tensor([.25,.50,.75],device=device),dim=1).T
            features = []
            for batch in x.split(192):
                activations = F.conv1d(batch,weights,dilation=dilation)
                ppv = (activations.unsqueeze(-1) > bias[None,:,None,:]).float().mean(dim=2)
                maximum = activations.amax(dim=2).unsqueeze(-1)
                features.append(torch.cat([ppv,maximum],dim=-1).flatten(1).cpu().numpy())
            out.append(np.concatenate(features))
    return np.column_stack(out)


def design(mode, seq, context, it, device):
    if mode == "raw_window":
        return np.column_stack([context,seq.reshape(len(seq),-1)])
    return np.column_stack([context,seq[:,-1],transformed(seq,it,device,mode=="ppv_max_diff")])


def score(method, x_train, y, x_query):
    if method == "lgb":
        return LGBMClassifier(**TREE).fit(x_train,y).predict_proba(x_query)[:,1]
    penalty = {"logistic_low":.005,"logistic_mid":.03,"logistic_high":.10}[method]
    scaler = StandardScaler().fit(x_train)
    train_z, test_z = scaler.transform(x_train),scaler.transform(x_query)
    model = LogisticRegression(C=penalty,max_iter=750).fit(train_z,y)
    return model.predict_proba(test_z)[:,1]


def pack(panel, query, seq, context, mode, cutoff, device):
    train = panel.loc[panel.resolved_at.lt(cutoff)]
    assert train.resolved_at.max() < cutoff <= query[DATE].min()
    it, iq = train.seq_id.to_numpy(), query.seq_id.to_numpy()
    combo = np.r_[it,iq]
    # Build pooled features only for rows actually used in the fit or evaluation.
    features = design(mode,seq[combo],context[combo],np.arange(len(it)),device)
    x,z = features[:len(it)],features[len(it):]
    return x,train.spike_label.to_numpy(),z


def main():
    OUT.mkdir(exist_ok=True)
    shared.OUT = OUT
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    panel, inputs, digest = make_data()
    valid = shared.held("validation",panel)
    rules = ["quarter_mean_ap","quarter_budget_tp","forward_cut_f1"]
    protocol = {"data_sha256":digest,"target":"exact 7 days +20%, original fv2",
                "architectures":"raw and fixed random conv transformation inspired by ROCKET/MultiRocket",
                "refs":["https://arxiv.org/abs/1910.13051","https://doi.org/10.1007/s10618-022-00844-1"],
                "random_seed":SEED,"filters":FILTERS,"kernel_dilation":FILTER_SPEC,
                "pooling":"maximum and proportion exceeding split-training quartile; optional differences",
                "calibration":"fixed-2024 fit on 2025, threshold per crop",
                "selection":rules,"device":device}
    (OUT / "protocol.json").write_text(json.dumps(protocol,indent=2),encoding="utf-8")
    records = []
    for arm, mode in product(ARMS,MODES):
        seq, context = inputs[arm]
        fold = {name:[] for name in METHODS}
        for a,b in zip(FOLDS[:-1],FOLDS[1:],strict=True):
            q = valid.loc[valid[DATE].ge(a) & valid[DATE].lt(b)]
            x,y,z = pack(panel,q,seq,context,mode,a,device)
            for name in METHODS:
                p = score(name,x,y,z)
                fold[name].append(q[KEYS+["spike_label","run_id"]].assign(score=p))
        for name in METHODS:
            stats,_ = shared.screen(fold[name])
            records.append({"candidate":"__".join((arm,mode,name)),"arm":arm,"mode":mode,"method":name,**stats})
        pd.DataFrame(records).to_csv(OUT / "screen_2025.csv",index=False)
        print(f"{arm}/{mode} 2025 models finished ({len(records)}/36)",flush=True)
    results = pd.DataFrame(records)
    chosen = set()
    for _,group in results.groupby("mode"):
        for metric in rules:
            chosen.add(group.sort_values([metric,"candidate"],ascending=[False,True]).iloc[0].candidate)
    chosen.update(f"{arm}__raw_window__{method}" for arm,_,method in (c.split("__") for c in list(chosen)))
    (OUT / "selection_2025.json").write_text(json.dumps(sorted(chosen),indent=2),encoding="utf-8")
    test = shared.held("test",panel)
    report, limits = [], {}
    for arm,mode in sorted({tuple(n.split("__")[:2]) for n in chosen}):
        seq,context = inputs[arm]
        xv,yv,zv = pack(panel,valid,seq,context,mode,FOLDS[0],device)
        xt,yt,zt = pack(panel,test,seq,context,mode,FOLDS[-1],device)
        for n in sorted(name for name in chosen if name.startswith(f"{arm}__{mode}__")):
            method = n.split("__")[-1]
            v = valid[KEYS+["spike_label","run_id"]].assign(score=score(method,xv,yv,zv))
            t = test[KEYS+["spike_label","run_id"]].assign(score=score(method,xt,yt,zt))
            items, limits[n] = shared.evaluate(n,v,t)
            report.extend(items)
    pd.DataFrame(report).to_csv(OUT / "test_metrics.csv",index=False,encoding="utf-8-sig")
    (OUT / "thresholds_2025.json").write_text(json.dumps(limits,ensure_ascii=False,indent=2),encoding="utf-8")


if __name__ == "__main__":
    main()

