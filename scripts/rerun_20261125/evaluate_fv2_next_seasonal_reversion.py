"""Use explicit seasonal price reversion to obtain comparable seven-day tail scores."""

from itertools import product
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import evaluate_fv2_next_distribution_rank as common
from evaluate_fv2_next_distribution_rank import DATA, DATE, FOLDS, KEYS, PRICE, ROOT, WEATHER


OUT=ROOT/"model_results/fv2_next_seasonal_reversion"
SHAPES={"price_level":0,"season3":3,"season6":6}
FIT=("ridge","huber")
TAIL=("location","fixed","volatility","seasonal_tail")
LABELS=KEYS+["spike_label","run_id"]
CORE=["change_1","change_3","change_7","distance_high_28","volatility_7","volatility_28"]
TARGET=np.log1p(.2)


def fourier(dates,k):
    days=(dates-pd.Timestamp("2016-01-01")).dt.days.to_numpy(float)
    theta=2*np.pi*days[:,None]*np.arange(1,k+1)[None,:]/365.2425
    return np.column_stack([np.sin(theta),np.cos(theta),days/365.2425])


def price_terms(q, archive, k):
    price=q.log_price.to_numpy()
    if k==0:
        return np.zeros(len(q)),price
    design=fourier(archive[DATE],k)
    baseline=Ridge(alpha=45.)
    baseline.fit(design,np.log(archive[PRICE]))
    here=baseline.predict(fourier(q[DATE],k))
    later=baseline.predict(fourier(q.resolved_at,k))
    return later-here,price-here


def tail_scores(mode,past,sample,known_error,projected):
    distance=TARGET-projected
    if mode=="location":
        return projected
    vol_train=past.volatility_28.to_numpy(np.float64)
    vol_now=sample.volatility_28.to_numpy(np.float64)
    if mode=="fixed":
        scaled=np.sort(known_error)
        return (len(scaled)-np.searchsorted(scaled,distance,side="left")+.5)/(len(scaled)+1)
    safe=max(.01,np.quantile(vol_train,.15))
    scaled=known_error/np.maximum(vol_train,safe)
    relative=distance/np.maximum(vol_now,safe)
    if mode=="volatility":
        z=np.sort(scaled)
        return (len(z)-np.searchsorted(z,relative,side="left")+.5)/(len(z)+1)
    tp=past[DATE].dt.day_of_year.to_numpy()[None,:]
    tq=sample[DATE].dt.day_of_year.to_numpy()[:,None]
    delta=np.abs(tq-tp)
    distance_year=np.minimum(delta,366-delta)
    calendar=np.exp(-.5*(distance_year/48)**2)
    # Positive floor borrows information from the whole crop if few analogues exist.
    related=calendar+.15
    return (np.sum(related*(scaled[None,:]>=relative[:,None]),axis=1)+.5)/(related.sum(axis=1)+1.)


def predict(panel,quotes,query,cutoff,shape,loss,mode):
    known=panel.loc[panel.resolved_at.lt(cutoff)]
    assert known.resolved_at.max()<cutoff<=query[DATE].min()
    rows=[]; params=[]
    for crop,held in query.groupby("item",sort=True):
        available=quotes.loc[quotes.item.eq(crop)&quotes[DATE].lt(cutoff)]
        assert available[DATE].max()<cutoff
        train=known.loc[known.item.eq(crop)]
        shift, state=price_terms(train,available,SHAPES[shape])
        expected, q_state=price_terms(held,available,SHAPES[shape])
        a=np.column_stack([state,train[CORE+WEATHER].to_numpy()])
        b=np.column_stack([q_state,held[CORE+WEATHER].to_numpy()])
        method=Ridge(alpha=24.) if loss=="ridge" else HuberRegressor(alpha=.02,epsilon=1.35,max_iter=500)
        model=make_pipeline(StandardScaler(),method)
        target=train.log_return.to_numpy()-shift
        model.fit(a,target)
        residual=target-model.predict(a)
        loc=expected+model.predict(b)
        s=tail_scores(mode,train,held,residual,loc)
        assert np.isfinite(s).all()
        scale=model.named_steps["standardscaler"].scale_[0]
        coefficient=float(method.coef_[0]/scale)
        params.append(dict(item=crop,cutoff=cutoff,shape=shape,loss=loss,tail=mode,price_state_beta=coefficient,
                           expected_reversion_coefficient=1+coefficient))
        rows.append(held[LABELS].assign(score=s))
    return pd.concat(rows,ignore_index=True),params


@threadpool_limits.wrap(limits=2)
def main():
    OUT.mkdir(exist_ok=True)
    common.OUT=OUT
    panel,_,digest=common.input_panel()
    dataset=json.loads((DATA/"manifest.json").read_text(encoding="utf-8"))
    raw=pd.read_csv(DATA/dataset["panel"],usecols=KEYS[:2]+[PRICE],parse_dates=[DATE])
    settings=dict(
        input_sha256=digest,target="unchanged seven-calendar-day observed price >=20%",
        reversion="fit each crop's historical seasonal log-price; subtract seasonal shift from known +7 day return, then use current price departure",
        seasonal_basis=SHAPES,controls="plain price-level direct regression with same other return dynamics and two weather inputs",
        tails="empirical training residual survival with fixed scale, trailing volatility, or season-local weighting",
        selection="2025 Q1–Q4 expanding by AP/TP/F1 only; 2026 uses full 2025 prior negative cutoff",
    )
    (OUT/"protocol.json").write_text(json.dumps(settings,indent=2),encoding="utf-8")
    v=common.held("validation",panel)
    board=[]
    for shape,loss,tail in product(SHAPES,FIT,TAIL):
        pieces=[]
        for a,b in zip(FOLDS[:-1],FOLDS[1:],strict=True):
            v_part=v.loc[v[DATE].ge(a)&v[DATE].lt(b)]
            fold,_=predict(panel,raw,v_part,a,shape,loss,tail)
            pieces.append(fold)
        view,_=common.screen(pieces)
        board.append(dict(shape=shape,loss=loss,tail=tail,**view))
        pd.DataFrame(board).to_csv(OUT/"screen_2025.csv",index=False)
    frame=pd.DataFrame(board)
    chosen={}
    for shape,g in frame.groupby("shape"):
        for metric in ("quarter_mean_ap","quarter_budget_tp","forward_cut_f1"):
            top=g.sort_values([metric,"loss","tail"],ascending=[False,True,True]).iloc[0]
            chosen.setdefault((shape,top.loss,top["tail"]),[]).append(metric)
    (OUT/"selection_2025.json").write_text(json.dumps({"__".join(k):p for k,p in chosen.items()},indent=2),encoding="utf-8")
    t=common.held("test",panel)
    reports=[]; threshold={}; coefficients=[]
    for key in chosen:
        vfit,_=predict(panel,raw,v,FOLDS[0],*key)
        path,pars=predict(panel,raw,t,FOLDS[-1],*key)
        coefficients.extend(pars)
        label="__".join(key)
        metrics,threshold[label]=common.evaluate(label,vfit,path)
        reports.extend(metrics)
    pd.DataFrame(reports).to_csv(OUT/"test_metrics.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(coefficients).to_csv(OUT/"fit_price_reversion_coefficients.csv",index=False,encoding="utf-8-sig")
    (OUT/"thresholds_2025.json").write_text(json.dumps(threshold,ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"{len(frame)} 2025 conditions, {len(chosen)} selected tests",flush=True)


if __name__=="__main__":
    main()

