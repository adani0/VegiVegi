"""Measure recent origin weather relative to weather in the same season of earlier years."""

from itertools import product
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

import evaluate_fv2_next_distribution_rank as common
from evaluate_fv2_next_distribution_rank import DATA, DATE, FOLDS, KEYS, ROOT


OUT=ROOT/"model_results/fv2_next_weather_seasonal_departures"
MODELS=("logistic","hgb","lgb")
KEY=KEYS[:2]
ARMS=("no_weather","weather2","weather18","near3_2","near3_18","near6_2","near6_18",
      "absolute_and_near3_2","near3_2_volume","near3_18_volume")
SHORT_YEARS=(3,6)
LABELS=KEYS+["spike_label","run_id"]


def build_weather(columns, filename):
    raw=pd.read_csv(filename,usecols=KEY+columns,parse_dates=[DATE],float_precision="round_trip")
    pieces=[]
    for item,frame in raw.groupby("item",sort=True):
        frame=frame.sort_values(DATE,ignore_index=True)
        day=frame[DATE].to_numpy("datetime64[D]").astype(int)
        annual_day=(frame[DATE].dt.month*100+frame[DATE].dt.day).astype(str).str.zfill(4)
        phase=pd.to_datetime("2000"+annual_day,format="%Y%m%d").dt.day_of_year.to_numpy(int)
        original=frame[columns].to_numpy(float)
        assert np.isfinite(original).all()
        transformed=original.copy()
        for ix,col in enumerate(columns):
            if col.startswith(("rain_","hot30","frost_days")):
                transformed[:,ix]=np.log1p(transformed[:,ix].clip(0))
        built={}
        for span in SHORT_YEARS:
            centered=np.zeros_like(transformed)
            sample_sizes=np.zeros(len(frame),int)
            latest=np.full(len(frame),np.datetime64("NaT"),dtype="datetime64[D]")
            for i in range(len(frame)):
                lag=day[i]-day[:i]
                difference=np.abs(phase[i]-phase[:i])
                mask=(lag>=335)&(lag<=span*366+31)&(np.minimum(difference,366-difference)<=15)
                count=int(mask.sum())
                sample_sizes[i]=count
                if count<20:
                    continue
                analogs=transformed[:i][mask]
                q25, q50, q75=np.quantile(analogs,[.25,.50,.75],axis=0)
                iqr=np.maximum(q75-q25,.2)
                centered[i]=((transformed[i]-q50)/iqr).clip(-8,8)
                latest[i]=frame.loc[np.flatnonzero(mask)[-1],DATE].to_datetime64()
            assert (latest[~np.isnat(latest)]<frame.loc[~np.isnat(latest),DATE].to_numpy("datetime64[D]")).all()
            prefix=f"near{span}_"
            built.update({prefix+col:centered[:,j] for j,col in enumerate(columns)})
            built[f"{prefix}n"]=sample_sizes
            built[f"{prefix}last_reference"]=latest
        pieces.append(frame[KEY].assign(**built))
    return pd.concat(pieces,ignore_index=True)


def predict(model,panel,query,features,cut):
    if model!="hgb":
        return common.fit_score(model,panel,query,features,cut)
    train=panel.loc[panel.resolved_at.lt(cut)]
    assert train.resolved_at.max()<cut<=query[DATE].min()
    hgb=HistGradientBoostingClassifier(max_iter=130,learning_rate=.045,max_leaf_nodes=15,l2_regularization=2.,
                                       min_samples_leaf=45,early_stopping=False,random_state=3017)
    values=hgb.fit(train[features],train.spike_label).predict_proba(query[features])[:,1]
    return query[LABELS].assign(score=values)


@threadpool_limits.wrap(limits=2)
def main():
    OUT.mkdir(exist_ok=True)
    common.OUT=OUT
    panel,fields,data_hash=common.input_panel()
    manifest=json.loads((DATA/"manifest.json").read_text(encoding="utf-8"))
    weather=manifest["weather_columns"]
    four=common.WEATHER
    raw_path=DATA/manifest["panel"]
    season=build_weather(weather,raw_path)
    season.to_csv(OUT/"seasonal_departures.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    raw=pd.read_csv(raw_path,usecols=KEY+[field for field in weather if field not in panel],parse_dates=[DATE])
    panel=panel.merge(raw,on=KEY,validate="one_to_one").merge(season,on=KEY,validate="one_to_one")
    base=[col for col in fields["shape_both"] if col not in common.WEATHER]
    narrow=["near3_"+field for field in four]
    broader=["near3_"+field for field in weather]
    spec={
        "no_weather":base,"weather2":base+four,"weather18":base+weather,
        "near3_2":base+narrow,"near3_18":base+broader,
        "near6_2":base+["near6_"+field for field in four],
        "near6_18":base+["near6_"+field for field in weather],
        "absolute_and_near3_2":base+four+narrow,
        "near3_2_volume":base+narrow+["relative_volume"],
        "near3_18_volume":base+broader+["relative_volume"],
    }
    (OUT/"protocol.json").write_text(json.dumps(dict(
        data_sha256=data_hash, inputs=spec, matching="fixed fv2 exact 7 calendar days and +20%",
        reference="same crop and day-of-year ±15 in the previous 3 or 6 years; min. historical age 335 days",
        transform="rain/frost/heat log1p; departure from past median divided by past IQR floored at .20",
        warmup="if fewer than 20 admissible samples, return 0 and keep row",
        screen="max 2025 expanding-quarter mean AP, F1, or top budget true alerts",
        controls="same data, feature base, estimator and fit dates across raw and transformed arms",
    ),ensure_ascii=False,indent=2),encoding="utf-8")
    valid=common.held("validation",panel)
    scores=[]
    for model,arm in product(MODELS,ARMS):
        pieces=[predict(model,panel,valid.loc[valid[DATE].ge(a)&valid[DATE].lt(b)],spec[arm],a)
                for a,b in zip(FOLDS[:-1],FOLDS[1:],strict=True)]
        stats,_=common.screen(pieces)
        scores.append(dict(model=model,arm=arm,**stats))
        pd.DataFrame(scores).to_csv(OUT/"screen_2025.csv",index=False)
        print(f"{len(scores)}/{len(MODELS)*len(ARMS)} {model} {arm} {stats['quarter_mean_ap']:.4f}",flush=True)
    table=pd.DataFrame(scores)
    picked={}
    for model,group in table.groupby("model"):
        for arm in ("no_weather","weather2","weather18"):
            picked.setdefault((model,arm),[]).append("control")
        for metric in ("quarter_mean_ap","quarter_budget_tp","forward_cut_f1"):
            winner=group.sort_values([metric,"arm"],ascending=[False,True]).iloc[0].arm
            picked.setdefault((model,winner),[]).append(metric)
    (OUT/"selection_2025.json").write_text(json.dumps({
        "__".join(key):values for key,values in picked.items()},indent=2),encoding="utf-8")
    test=common.held("test",panel)
    metrics,limits=[],{}
    for model,arm in picked:
        v=predict(model,panel,valid,spec[arm],FOLDS[0])
        t=predict(model,panel,test,spec[arm],FOLDS[-1])
        name=f"{model}__{arm}"
        report,limits[name]=common.evaluate(name,v,t)
        metrics.extend(report)
    pd.DataFrame(metrics).to_csv(OUT/"test_metrics.csv",index=False,encoding="utf-8-sig")
    (OUT/"thresholds_2025.json").write_text(json.dumps(limits,ensure_ascii=False,indent=2),encoding="utf-8")


if __name__=="__main__":
    main()

