"""Test longer price context in trading and calendar time with identical experimental rows."""

from itertools import product
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

import evaluate_fv2_next_distribution_rank as common
from evaluate_fv2_next_distribution_rank import DATA, DATE, FOLDS, KEYS, PRICE, ROOT, VOLUME


OUT=ROOT/"model_results/fv2_next_long_context"
SPANS=(7,14,28,56,84,112)
CONFIGS=("current28","obs56","obs84","obs112","days56","days84","days112",
         "seasonal365","days84_with_age","obs112_with_volume")
LABELS=KEYS+["spike_label","run_id"]
MODELS=("logistic","lgb","hgb","extra")


def device_panel():
    panel,spec,sha=common.input_panel()
    name=json.loads((DATA/"manifest.json").read_text(encoding="utf-8"))["panel"]
    source=pd.read_csv(DATA/name,usecols=KEYS[:2]+[PRICE,VOLUME],parse_dates=[DATE]).sort_values(KEYS[:2])
    outputs=[]
    for crop,part in source.groupby("item",sort=True):
        price=part.set_index(DATE)[PRICE].pipe(np.log)
        vol=part.set_index(DATE)[VOLUME].clip(lower=0).pipe(np.log1p)
        observed=price.index
        grid=pd.date_range(observed.min(),observed.max())
        calendar=price.reindex(grid).ffill()
        volume_calendar=vol.reindex(grid).ffill()
        quote=pd.Series(observed,index=observed).reindex(grid).ffill()
        result=part[KEYS[:2]].reset_index(drop=True)
        for window in SPANS:
            obs_fields={"lag":price-price.shift(window),
                        "max":price-price.rolling(window).max(),
                        "min":price-price.rolling(window).min(),
                        "mean":price-price.rolling(window).mean(),
                        "volatility":price.diff().rolling(window-1).std()}
            clock_fields={"lag":calendar-calendar.shift(window),
                          "max":calendar-calendar.rolling(window).max(),
                          "min":calendar-calendar.rolling(window).min(),
                          "mean":calendar-calendar.rolling(window).mean(),
                          "volatility":calendar.diff().rolling(window-1).std()}
            for tag,features in [("obs",obs_fields),("days",clock_fields)]:
                for title,series in features.items():
                    result[f"{tag}_{window}_{title}"]=series.reindex(observed).to_numpy()
            age=(pd.Series(grid,index=grid)-quote.shift(window)).dt.days-window
            result[f"age_{window}"]=age.reindex(observed).to_numpy()
            result[f"obs_volume_{window}"]=(vol-vol.rolling(window).mean()).reindex(observed).to_numpy()
            result[f"days_volume_{window}"]=(volume_calendar-volume_calendar.rolling(window).mean()).reindex(observed).to_numpy()
        for year in (1,2,3):
            past=calendar.rolling(31,min_periods=15).median().shift(365*year-15).reindex(observed)
            result[f"same_season_{year}"]=price.to_numpy()-past.to_numpy()
        outputs.append(result)
    engineered=pd.concat(outputs,ignore_index=True)
    fields={}
    original=spec["shape_both"]
    for group in CONFIGS:
        if group=="current28":
            extra=[]
        elif group=="seasonal365":
            extra=[f"same_season_{year}" for year in (1,2,3)]
        elif group.startswith("obs"):
            longest=int(group[3:].split("_")[0])
            extra=[key for key in engineered if key.startswith("obs_") and key.split("_")[1].isdigit() and int(key.split("_")[1])<=longest]
            if group.endswith("volume"):
                extra+=["relative_volume"]+[f"obs_volume_{n}" for n in (28,56,84,112)]
        else:
            longest=int(group[4:].split("_")[0])
            extra=[key for key in engineered if key.startswith("days_") and key.split("_")[1].isdigit()
                   and int(key.split("_")[1])<=longest]
            if group.endswith("age"):
                extra+=[f"age_{n}" for n in (7,14,28,56,84)]
        fields[group]=original+extra
    return panel.merge(engineered,on=KEYS[:2],how="left",validate="one_to_one"), fields, sha


def fit(method, train_src, test_src, cols, cutoff):
    train=train_src.loc[train_src.resolved_at.lt(cutoff)]
    assert train.resolved_at.max()<cutoff<=test_src[DATE].min()
    med=train[cols].median().fillna(0.)
    a=train[cols].fillna(med)
    b=test_src[cols].fillna(med)
    if method in ("hgb","extra"):
        if method=="hgb":
            model=HistGradientBoostingClassifier(max_iter=130,max_leaf_nodes=15,learning_rate=.045,
                   min_samples_leaf=45,l2_regularization=2.,early_stopping=False,random_state=3017)
        else:
            model=ExtraTreesClassifier(n_estimators=120,max_features=.8,min_samples_leaf=35,
                                       max_depth=11,random_state=3017,n_jobs=2)
        values=model.fit(a,train.spike_label).predict_proba(b)[:,1]
    else:
        values=common.predict(method,train.assign(**a),test_src.assign(**b),cols,cutoff)
    return test_src[LABELS].assign(score=values)


@threadpool_limits.wrap(limits=2)
def main():
    OUT.mkdir(exist_ok=True)
    common.OUT=OUT
    panel,fields,digest=device_panel()
    manifest=dict(
        input_sha256=digest,target="exact +7 calendar days, national price 20% or more",
        predictors=fields,reconstructed_time="only prices on or before each issue date; forward carry for past calendar grid",
        imputation="candidate training-fold medians for early missing long-window values; unchanged rows",
        screen="expanding 2025 four quarters; best mean AP, equal rank budget TP, max forward F1",
        comparison="same classifiers, feature base and 2025 time cutoffs across arms",
    )
    (OUT/"protocol.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    v=common.held("validation",panel)
    board=[]
    for model,arm in product(MODELS,CONFIGS):
        runs=[fit(model,panel,v.loc[v[DATE].ge(a)&v[DATE].lt(b)],fields[arm],a)
              for a,b in zip(FOLDS[:-1],FOLDS[1:],strict=True)]
        stats,_=common.screen(runs)
        board.append(dict(model=model,arm=arm,**stats))
        pd.DataFrame(board).to_csv(OUT/"screen_2025.csv",index=False)
        print(f"{len(board)}/{len(MODELS)*len(CONFIGS)} {model} {arm} {stats['quarter_mean_ap']:.4f}",flush=True)
    trial=pd.DataFrame(board)
    choices={}
    for m,g in trial.groupby("model"):
        choices.setdefault((m,"current28"),[]).append("control")
        for rule in ("quarter_mean_ap","quarter_budget_tp","forward_cut_f1"):
            row=g.sort_values([rule,"arm"],ascending=[False,True]).iloc[0]
            choices.setdefault((m,row.arm),[]).append(rule)
    (OUT/"selection_2025.json").write_text(json.dumps({"__".join(k):p for k,p in choices.items()},indent=2),encoding="utf-8")
    t=common.held("test",panel)
    metrics,thresholds=[],{}
    for m,arm in choices:
        reference=fit(m,panel,v,fields[arm],FOLDS[0])
        forecasts=fit(m,panel,t,fields[arm],FOLDS[-1])
        name=f"{m}__{arm}"
        report,thresholds[name]=common.evaluate(name,reference,forecasts)
        metrics.extend(report)
    pd.DataFrame(metrics).to_csv(OUT/"test_metrics.csv",index=False,encoding="utf-8-sig")
    (OUT/"thresholds_2025.json").write_text(json.dumps(thresholds,ensure_ascii=False,indent=2),encoding="utf-8")


if __name__=="__main__":
    main()
