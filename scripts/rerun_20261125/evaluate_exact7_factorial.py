"""Run 2 x 2 x 2 input ablations on locked exact-seven-calendar-day cohorts."""
import argparse
from pathlib import Path
from types import SimpleNamespace
import json

import numpy as np
import pandas as pd
import torch

from build_exact7_price_diff_panel import DIFF_COLUMNS, PRICE, load_diff_panel
from evaluate_common_exact7_weather import KEYS, WEATHER
from evaluate_exact7_distribution import cohorts
from freeze_exact7_weather_panel import CROPS, DATE, ROOT
from summarize_direct_spike_2026 import metrics, select_alerts

OUT = ROOT / "model_results/four_crop_exact7_factorial_v01"
MODELS = ("arima","sarima","xgboost","neuralprophet","fno","qwen","timesfm3")
ARMS = {"base": [], "weather": WEATHER, "diff": DIFF_COLUMNS, "both": WEATHER + DIFF_COLUMNS}
STARTS = {"short": pd.Timestamp("2022-01-01"), "long": pd.Timestamp("2016-01-01")}
WINDOW = 28
SPLITS = {"validation": pd.Timestamp("2025-01-01"), "test": pd.Timestamp("2026-01-01")}


def prepare(panel, held, fields):
    records, arrays = [], []
    for crop, rows in panel.groupby("item", sort=True):
        rows = rows.sort_values(DATE).copy().reset_index(drop=True)
        rows["history_start"] = rows[DATE].shift(WINDOW - 1)
        rows["resolved_at"] = rows.target_date
        rows["y"] = np.log(rows.target_price / rows[PRICE])
        rows["origin_price"] = rows[PRICE]
        rows["idx"] = np.arange(len(rows)) + sum(len(arr) for arr in arrays)
        x = np.full((len(rows), WINDOW, 1 + len(fields)), np.nan, dtype=np.float32)
        end = np.arange(WINDOW - 1, len(rows))
        x[end,:,0] = np.log(rows[PRICE].to_numpy())[end[:,None] + np.arange(1-WINDOW, 1)]
        if fields:
            x[end,:,1:] = rows[fields].to_numpy()[end,None,:]
        arrays.append(x)
        records.append(rows)
    data = pd.concat(records, ignore_index=True)
    windows = np.concatenate(arrays)
    query = held.merge(data[KEYS + ["idx","history_start"]], on=KEYS, how="left", validate="one_to_one")
    assert query.idx.notna().all()
    assert np.isfinite(windows[query.idx.to_numpy()]).all()
    return data, windows, query


def statistical(model, rows, train, query, fields, cutoff):
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    days = pd.date_range(rows[DATE].min(), query.resolved_at.max())
    index = rows.set_index(DATE).sort_index()
    y = np.log(index[PRICE].reindex(days))
    # Before the split, admit exactly the common eligible training targets.
    y.loc[y.index < cutoff] = np.log(train.set_index("resolved_at").target_price.reindex(days[days < cutoff]))
    x = None
    if fields:
        x = index[fields].reindex(days).ffill().shift(7)
        x = x.bfill() if x.loc[y.index[y.notna()][0]].notna().all() else x.dropna()
        y = y.reindex(x.index)
        train_x = x.loc[(x.index < cutoff) & y.notna()]
        x = (x - train_x.mean()) / train_x.std().replace(0, 1)
    train_y = y.loc[y.index < cutoff]
    fit_opts = dict(order=(1,1,1), seasonal_order=(1,0,0,7) if model == "sarima" else (0,0,0,0), trend="n")
    spec = SARIMAX(train_y, exog=None if x is None else x.loc[train_y.index], **fit_opts)
    for solver in ("lbfgs","powell"):
        fit = spec.fit(disp=False, method=solver, maxiter=250, cov_type="none")
        if fit.mle_retvals["converged"]:
            break
    else:
        raise RuntimeError(f"{model} failed to converge")
    last = train_y.index[-1]
    forecasts = []
    for issue in query[DATE]:
        update = y.loc[last + pd.Timedelta(days=1):issue]
        if len(update):
            fit = fit.extend(update, exog=None if x is None else x.loc[update.index])
            last = issue
        future = None if x is None else x.loc[issue + pd.Timedelta(days=1):issue + pd.Timedelta(days=7)]
        forecasts.append(np.exp(fit.forecast(7, exog=future).iloc[-1]))
    return forecasts


def classic_ml(model, train, query, windows, fields, data):
    x, z = (windows[rows.idx.to_numpy()] for rows in (train, query))
    if model == "fno":
        import compare_exact7_fno_high as fno

        tx, qx = fno.normalized(windows, train.idx.to_numpy(), query.idx.to_numpy())
        _, q = fno.fit(tx, qx, train.y.to_numpy(), np.full(len(query), np.log(1.2)),
                       "quantile", return_quantiles=True)
        change = q[:, np.flatnonzero(np.isclose(fno.QUANTILES, .5)).item()]
    else:
        cols = [f"price_lag{lag}" for lag in reversed(range(WINDOW))] + fields
        x, z = (np.column_stack([array[:,:,0], array[:,-1,1:]]) for array in (x, z))
        if model == "xgboost":
            from xgboost import XGBRegressor
            from evaluate_price_diffs_nonlinear import XGBOOST_PARAMETERS

            fit = XGBRegressor(**XGBOOST_PARAMETERS).fit(x, train.y)
            change = fit.predict(z)
        else:
            from evaluate_price_diffs_neuralprophet import fit_predict, set_log_level

            set_log_level("ERROR")
            x = train[[DATE, "y", "origin_price"]].reset_index(drop=True).join(pd.DataFrame(x, columns=cols))
            z = query[[DATE, "origin_price"]].reset_index(drop=True).join(pd.DataFrame(z, columns=cols))
            return fit_predict(x, z, cols, 30)
    return query.origin_price.to_numpy() * np.exp(change)


def qwen_inputs(windows, rows, fields):
    from evaluate_price_diffs_qwen import CROPS as names

    for row, array in zip(rows.itertuples(index=False), windows[rows.idx.to_numpy()], strict=True):
        history = ",".join(f"{v:.3f}" for v in array[:,0])
        inputs = ",".join(f"{key}={value:.4g}" for key, value in zip(fields,array[-1,1:],strict=True))
        yield {"prompt": f"{names[row.item]} last 28 log prices: {history}.\n{inputs}\nSeven-calendar-day log price change:"}


def qwen_fit(windows, train, query, fields, checkpoint):
    from evaluate_price_diffs_qwen import attach_adapters, score, train_adapters
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.manual_seed(52)
    dev = torch.device("cuda")
    model = AutoModelForCausalLM.from_pretrained(checkpoint, local_files_only=True, dtype=torch.bfloat16,
                                               attn_implementation="sdpa").to(dev)
    tok = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True, padding_side="right")
    attach_adapters(torch, model, rank=8, layers=2)
    head = torch.nn.Linear(model.config.hidden_size, 1, device=dev)
    torch.nn.init.zeros_(head.weight)
    torch.nn.init.zeros_(head.bias)
    def encode(rows):
        batch = tok([row["prompt"] for row in qwen_inputs(windows, rows, fields)], padding=True,
                    pad_to_multiple_of=8, add_special_tokens=False, return_tensors="pt")
        assert batch.input_ids.shape[1] <= 512
        return batch.input_ids.to(dev), batch.attention_mask.to(dev)
    x, m = encode(train)
    sx, sm = encode(query)
    scale = float(train.y.std())
    y = torch.as_tensor(train.y.to_numpy() / scale, dtype=torch.float32, device=dev)
    train_adapters(model, head, x, m, y, SimpleNamespace(epochs=2,batch_size=48))
    with torch.inference_mode():
        model.eval()
        change = torch.cat([score(model,head,a,b) for a,b in zip(sx.split(48),sm.split(48),strict=True)]).cpu().numpy()
    return query.origin_price.to_numpy() * np.exp(scale * change)


def timesfm_outputs(windows, rows, cache, checkpoint, device):
    from timesfm3 import ModelConfig, TimesFM3Evaluator

    if cache.exists():
        saved = np.load(cache)
        assert np.array_equal(saved["ids"], rows.idx.to_numpy())
        return saved["output"]
    fm = TimesFM3Evaluator(ModelConfig(checkpoint_path=checkpoint, device=device, per_core_batch_size=32))
    out = []
    for offset in range(0, len(rows), 128):
        w = windows[rows.idx.iloc[offset:offset+128].to_numpy()]
        covs = [c[:,1:].T.copy() for c in w] if w.shape[-1] > 1 else None
        predictions = fm.predict_batch(
            [c[:,0] for c in w], horizon=7, past_only_covariates=covs, return_quantiles=True,
            use_symmetric_averaging=False, make_positive=False,
        )
        out.extend(np.asarray(pred.quantiles).reshape(7, -1)[6] for pred in predictions)
        if offset % 1024 == 0:
            print("timesfm pretrained output", min(offset+128,len(rows)), "/", len(rows), flush=True)
    output = np.stack(out)
    np.savez_compressed(cache, ids=rows.idx.to_numpy(), output=output)
    return output


def adapt_timesfm(pretrained, rows, train, query):
    """Supervised residual output layer attached to the frozen TimesFM-3 quantiles."""
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    q = pd.DataFrame(pretrained,index=rows.idx)
    def features(r):
        return q.loc[r.idx].to_numpy() - np.log(r.origin_price.to_numpy())[:,None]
    x, z = features(train), features(query)
    m = x.shape[1] // 2
    adapter = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    adapter.fit(x, train.y-x[:,m])
    return query.origin_price.to_numpy() * np.exp(z[:,m]+adapter.predict(z))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--checkpoint")
    args=parser.parse_args()
    torch.set_num_threads(2)
    panel, manifest = load_diff_panel()
    held = cohorts()
    OUT.mkdir(parents=True, exist_ok=True)
    for arm in ([args.arm] if args.arm else ARMS):
        fields=ARMS[arm]
        data, windows, query=prepare(panel, held, fields)
        rows = data.loc[data.history_start.notna() & data.target_price.notna() & data[DATE].le(query[DATE].max())]
        if args.model == "timesfm3":
            pretrained=timesfm_outputs(windows, rows, OUT / f"timesfm_pretrained_{arm}.npz",
                args.checkpoint or "google/timesfm-3.0-pytorch",args.device)
        for period, start in STARTS.items():
            folder=OUT / args.model / period / arm
            if (folder / "metrics.csv").exists():
                continue
            folder.mkdir(parents=True, exist_ok=True)
            outputs, audit = [], []
            for split, cutoff in SPLITS.items():
                path=folder / f"{split}_raw.csv"
                eligible=rows.loc[rows.history_start.ge(start) & rows.resolved_at.lt(cutoff)]
                search=query.loc[query.split.eq(split)].sort_values(KEYS)
                assert eligible.resolved_at.max()<search[DATE].min()
                if path.exists():
                    outputs.append(pd.read_csv(path,parse_dates=[DATE,"resolved_at"]))
                    continue
                parts=[]
                groups=[("전체",search)] if args.model=="qwen" else search.groupby("item")
                for crop,q in groups:
                    fit=eligible if crop=="전체" else eligible.loc[eligible.item.eq(crop)]
                    assert len(fit)>0
                    if args.model in {"arima","sarima"}:
                        source=data.loc[data.item.eq(crop) & data[DATE].ge(start)]
                        prediction=statistical(args.model,source,fit,q,fields,cutoff)
                    elif args.model=="qwen":
                        prediction=qwen_fit(windows,fit,q,fields,args.checkpoint)
                    elif args.model=="timesfm3":
                        prediction=adapt_timesfm(pretrained,rows,fit,q)
                    else:
                        prediction=classic_ml(args.model,fit,q,windows,fields,data)
                    assert len(prediction)==len(q) and np.isfinite(prediction).all() and np.all(np.asarray(prediction)>0)
                    parts.append(q.assign(forecast=prediction))
                    audit.append(dict(split=split,crop=crop,n=len(fit),first=str(fit[DATE].min().date()),
                                      last_target=str(fit.resolved_at.max().date())))
                frame=pd.concat(parts,ignore_index=True)
                frame.to_csv(path.with_suffix(".tmp"),index=False)
                path.with_suffix(".tmp").replace(path)
                outputs.append(frame)
            val,test=outputs
            for section in (val,test):
                section["score"]=section.forecast/section.origin_price-1
            cuts=select_alerts(val,test,args.model,"median_return","score","alert")
            results=[]
            for crop,subset in [("전체",test),*test.groupby("item")]:
                error=subset.forecast-subset.actual_price
                results.append(dict(model=args.model,period=period,arm=arm,item=crop,mae=error.abs().mean(),
                                    rmse=np.sqrt(error.pow(2).mean()),**metrics(subset,subset.score.to_numpy(),subset.alert.to_numpy(dtype=bool))))
            test.to_csv(folder/"predictions.csv",index=False,encoding="utf-8-sig")
            pd.DataFrame(cuts).to_csv(folder/"thresholds.csv",index=False,encoding="utf-8-sig")
            (folder/"protocol.json").write_text(json.dumps(dict(start=str(start.date()),fields=fields,
                source_sha=manifest["sha256"],training=audit),ensure_ascii=False,indent=2),encoding="utf-8")
            pd.DataFrame(results).to_csv(folder/"metrics.csv",index=False,encoding="utf-8-sig")
            print(args.model,period,arm,results[0]["mae"],results[0]["ap"],flush=True)


if __name__=="__main__":
    main()
