"""Direct binary counterpart to the locked 56-cell price ablation."""
import argparse
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch

from build_exact7_price_diff_panel import PRICE, load_diff_panel
from evaluate_exact7_distribution import cohorts
from evaluate_exact7_factorial import (
    ARMS, DATE, KEYS, MODELS, OUT as PRICE_OUT, SPLITS, STARTS, prepare, qwen_inputs,
)
from freeze_exact7_weather_panel import ROOT
from summarize_direct_spike_2026 import metrics, select_alerts

OUT = ROOT / "model_results/four_crop_exact7_factorial_direct_v01"


def statistical(model, source, train, query, fields, cutoff):
    from evaluate_direct_spike_arima import fit_model
    from evaluate_price_diffs_arima import ORDERS

    observed = source.set_index(DATE).sort_index()
    days = pd.date_range(observed.index.min(), query.resolved_at.max())
    available = source.loc[source.target_price.notna()].set_index("resolved_at")
    y = available.spike_label.reindex(days).astype(float)
    # Training uses exactly the prior-fold eligible rows. During the evaluation
    # season the filter sees a label only on its actual resolution date.
    prior = days[days < cutoff]
    y.loc[prior] = train.set_index("resolved_at").spike_label.reindex(prior)
    first = y.first_valid_index()
    if fields:
        x = observed[fields].reindex(days).ffill().shift(7)
        first = max(first, x.dropna().index.min())
        x = x.loc[first:]
        fit_index = y.loc[first:cutoff-pd.Timedelta(days=1)].dropna().index
        if not np.isfinite(x.to_numpy()).all():
            raise ValueError("A causal external regressor is missing")
        x = (x - x.loc[fit_index].mean()) / x.loc[fit_index].std().replace(0, 1)
    else:
        x = None
    training = y.loc[(y.index >= first) & (y.index < cutoff)]
    assert training.count() == len(train)
    fit, _ = fit_model(training, None if x is None else x.loc[training.index], ORDERS[model])
    last = training.index[-1]
    scores = []
    for issue in query[DATE]:
        seen = y.loc[last+pd.Timedelta(days=1):issue]
        if len(seen):
            fit = fit.extend(seen, exog=None if x is None else x.loc[seen.index])
            last = issue
        future=None if x is None else x.loc[issue+pd.Timedelta(days=1):issue+pd.Timedelta(days=7)]
        scores.append(float(fit.forecast(7, exog=future).iloc[-1]))
    return np.asarray(scores)


def fitted_direct(name, windows, train, query, fields):
    train_idx, test_idx = train.idx.to_numpy(), query.idx.to_numpy()
    if name == "fno":
        from compare_exact7_fno_high import ARM
        from window_external_fno import fit
        return fit(windows, train_idx, test_idx, train.spike_label.to_numpy(), arm=ARM, binary=True)
    cols = [f"price_lag{lag}" for lag in reversed(range(windows.shape[1]))] + fields
    x,z = (np.column_stack([part[:,:,0],part[:,-1,1:]]) for part in (windows[train_idx],windows[test_idx]))
    if name == "xgboost":
        from evaluate_direct_spike_tabular_fno import XGB
        from xgboost import XGBClassifier
        model = XGBClassifier(**XGB).fit(x,train.spike_label)
        return model.predict_proba(z)[:,1]
    from evaluate_direct_spike_neuralprophet import predict_spikes, set_log_level
    set_log_level("ERROR")
    fit=train[[DATE,"spike_label"]].reset_index(drop=True).join(pd.DataFrame(x,columns=cols))
    score=query[[DATE]].reset_index(drop=True).join(pd.DataFrame(z,columns=cols))
    return predict_spikes(fit,score,cols)


def qwen_direct(windows, train, query, fields, checkpoint):
    from evaluate_price_diffs_qwen import attach_adapters, score
    from evaluate_spike_diffs_qwen import fit_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(52)
    torch.cuda.manual_seed_all(52)
    dev = torch.device("cuda")
    model=AutoModelForCausalLM.from_pretrained(checkpoint,local_files_only=True,dtype=torch.bfloat16,
                                              attn_implementation="sdpa").to(dev)
    tokenizer=AutoTokenizer.from_pretrained(checkpoint,local_files_only=True,padding_side="right")
    attach_adapters(torch,model,rank=8,layers=2)
    head=torch.nn.Linear(model.config.hidden_size,1,device=dev)
    torch.nn.init.zeros_(head.weight)
    torch.nn.init.zeros_(head.bias)
    def encode(rows):
        descriptions=[x["prompt"].replace("Seven-calendar-day log price change:",
                         "Will the price rise by at least 20% exactly seven calendar days later?")
                      for x in qwen_inputs(windows,rows,fields)]
        batch=tokenizer(descriptions,padding=True,pad_to_multiple_of=8,add_special_tokens=False,return_tensors="pt")
        assert batch.input_ids.shape[1] <= 512
        return batch.input_ids.to(dev),batch.attention_mask.to(dev)
    x,m=encode(train)
    z,n=encode(query)
    label=torch.as_tensor(train.spike_label.to_numpy(),dtype=torch.float32,device=dev)
    fit_model(model,head,x,m,label,SimpleNamespace(epochs=2,batch_size=48),"direct")
    with torch.inference_mode():
        model.eval()
        return torch.cat([score(model,head,a,b).sigmoid() for a,b in zip(z.split(48),n.split(48),strict=True)]).cpu().numpy()


def timesfm_direct(cache, train, test):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    def design(rows):
        return cache.loc[rows.idx].to_numpy() - np.log(rows.origin_price.to_numpy())[:,None]
    model=make_pipeline(StandardScaler(),LogisticRegression(C=0.1,max_iter=2000))
    model.fit(design(train),train.spike_label)
    return model.predict_proba(design(test))[:,1]


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("model",choices=MODELS)
    parser.add_argument("--arm",choices=ARMS)
    parser.add_argument("--checkpoint")
    args=parser.parse_args()
    torch.set_num_threads(2)
    panel, manifest=load_diff_panel()
    labeled=panel.target_price.notna()
    panel=panel.assign(spike_label=panel.target_price.ge(1.2*panel[PRICE]).astype(float).where(labeled))
    held=cohorts()
    for arm in ([args.arm] if args.arm else ARMS):
        fields=ARMS[arm]
        data,windows,query=prepare(panel,held,fields)
        rows=data.loc[data.history_start.notna() & data.target_price.notna() & data[DATE].le(query[DATE].max())]
        if args.model=="timesfm3":
            saved=np.load(PRICE_OUT/f"timesfm_pretrained_{arm}.npz")
            assert np.array_equal(saved["ids"],rows.idx.to_numpy())
            cache=pd.DataFrame(saved["output"],index=saved["ids"])
        for period,start in STARTS.items():
            folder=OUT/args.model/period/arm
            if (folder/"metrics.csv").exists():
                continue
            folder.mkdir(parents=True,exist_ok=True)
            outputs,audit=[],[]
            for split,cutoff in SPLITS.items():
                path=folder/f"{split}_raw.csv"
                train=rows.loc[rows.history_start.ge(start) & rows.resolved_at.lt(cutoff)]
                search=query.loc[query.split.eq(split)].sort_values(KEYS)
                assert train.resolved_at.max()<search[DATE].min()
                groups=[("전체",search)] if args.model=="qwen" else search.groupby("item")
                if path.exists():
                    outputs.append(pd.read_csv(path,parse_dates=[DATE,"resolved_at"]))
                    continue
                parts=[]
                for crop,q in groups:
                    fit=train if crop=="전체" else train.loc[train.item.eq(crop)]
                    assert fit.spike_label.nunique()==2
                    if args.model in {"arima","sarima"}:
                        source=data.loc[data.item.eq(crop) & data[DATE].ge(start)]
                        score=statistical(args.model,source,fit,q,fields,cutoff)
                    elif args.model=="qwen":
                        score=qwen_direct(windows,fit,q,fields,args.checkpoint)
                    elif args.model=="timesfm3":
                        score=timesfm_direct(cache,fit,q)
                    else:
                        score=fitted_direct(args.model,windows,fit,q,fields)
                    assert len(score)==len(q) and np.isfinite(score).all()
                    parts.append(q.assign(score=np.asarray(score,dtype=np.float64)))
                    audit.append(dict(split=split,crop=crop,n=len(fit),
                                      first=str(fit[DATE].min().date()),last_target=str(fit.resolved_at.max().date())))
                frame=pd.concat(parts,ignore_index=True)
                frame.to_csv(path.with_suffix(".tmp"),index=False)
                path.with_suffix(".tmp").replace(path)
                outputs.append(frame)
            val,test=outputs
            val["score"] = val.score.astype(np.float64)
            test["score"] = test.score.astype(np.float64)
            cuts=select_alerts(val,test,args.model,"direct","score","alert")
            results=[dict(model=args.model,period=period,arm=arm,item=crop,
                          **metrics(s,s.score.to_numpy(),s.alert.to_numpy(dtype=bool)))
                     for crop,s in [("전체",test),*test.groupby("item")]]
            test.to_csv(folder/"predictions.csv",index=False,encoding="utf-8-sig")
            pd.DataFrame(cuts).to_csv(folder/"thresholds.csv",index=False,encoding="utf-8-sig")
            (folder/"protocol.json").write_text(json.dumps(dict(start=str(start.date()),fields=fields,
                source_sha=manifest["sha256"],training=audit),ensure_ascii=False,indent=2),encoding="utf-8")
            pd.DataFrame(results).to_csv(folder/"metrics.csv",index=False,encoding="utf-8-sig")
            print(args.model,period,arm,results[0]["ap"],results[0]["f1"],flush=True)


if __name__=="__main__":
    main()
