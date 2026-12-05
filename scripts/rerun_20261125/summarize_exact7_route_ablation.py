"""Match every direct and price-route ablation cell and compare its effects."""
import numpy as np
import pandas as pd

from evaluate_exact7_factorial import ARMS, DATE, KEYS, MODELS, OUT as PRICE_OUT, STARTS
from evaluate_exact7_factorial_direct import OUT

LABELS = ["origin_price", "actual_price", "spike_label", "run_id"]
SCORES = ["mae","rmse","ap","roc_auc","f1","recall","precision","accuracy","detected_episodes",
          "alerts","tp","fp","fn","tn","false_positive_rate"]
INDEX = ["model","period","arm","item"]


def assess(per_model, other, summary):
    rows = []
    p = per_model.set_index(INDEX)
    d = other.set_index(INDEX)
    for model, period, arm, item in p.index:
        if arm != "base":
            base = (model,period,"base",item)
            contrast = f"{arm}_vs_base"
        elif period == "long":
            base = (model,"short",arm,item)
            contrast = "long_vs_short"
        else:
            continue
        current = (model,period,arm,item)
        for metric in SCORES:
            a = p.loc[current,metric] - p.loc[base,metric]
            b = d.loc[current,metric] - d.loc[base,metric] if metric in d else np.nan
            rows.append(dict(model=model,period=period,arm=arm,item=item,contrast=contrast,metric=metric,
                             price_change=a,direct_change=b,direct_minus_price_change=b-a))
    for model,period,arm,item in p.index:
        if period != "long" or arm == "base":
            continue
        base=(model,"short",arm,item)
        current=(model,period,arm,item)
        for metric in SCORES:
            a=p.loc[current,metric]-p.loc[base,metric]
            b=d.loc[current,metric]-d.loc[base,metric] if metric in d else np.nan
            rows.append(dict(model=model,period=period,arm=arm,item=item,contrast="long_vs_short",metric=metric,
                             price_change=a,direct_change=b,direct_minus_price_change=b-a))
    effects=pd.DataFrame(rows)
    effects.to_csv(OUT/"matched_effects.csv",index=False,encoding="utf-8-sig")
    joined=summary.set_index(INDEX)
    base=summary.loc[summary.arm.eq("base")].set_index(["model","period","item"])
    short=summary.loc[summary.period.eq("short")].set_index(["model","arm","item"])
    bases=joined.index.droplevel("arm")
    shorts=joined.index.droplevel("period")
    additions={}
    for metric in SCORES:
        for method in ("price","direct"):
            key=f"{metric}_{method}"
            if key not in joined:
                continue
            additions[f"{key}_change_vs_base"]=joined[key].to_numpy()-base[key].reindex(bases).to_numpy()
            additions[f"{key}_change_vs_short"]=joined[key].to_numpy()-short[key].reindex(shorts).to_numpy()
    joined=pd.concat([joined,pd.DataFrame(additions,index=joined.index)],axis=1).reset_index()
    joined.to_csv(OUT/"matched_metrics.csv",index=False,encoding="utf-8-sig")
    joined.loc[joined.item.eq("전체")].to_csv(OUT/"matched_metrics_overall.csv",index=False,encoding="utf-8-sig")
    overall=effects.loc[effects.item.eq("전체") & effects.metric.ne("mae") & effects.metric.ne("rmse")].copy()
    cost=overall.metric.isin(["fp","fn","false_positive_rate"])
    counts=[]
    for (period,arm,contrast,metric),g in overall.groupby(["period","arm","contrast","metric"],sort=False):
        if metric in {"alerts","tp","tn"}:
            continue
        direction=-1 if cost.loc[g.index].any() else 1
        for name in ("price","direct"):
            change=g[f"{name}_change"]*direction
            counts.append(dict(period=period,arm=arm,contrast=contrast,metric=metric,method=name,
                               improved=int(change.gt(1e-10).sum()),worsened=int(change.lt(-1e-10).sum()),
                               unchanged=int(change.abs().le(1e-10).sum())))
    pd.DataFrame(counts).to_csv(OUT/"effect_direction_counts.csv",index=False,encoding="utf-8-sig")


def bootstrap_weights(sample):
    offsets=(sample[DATE]-sample[DATE].min()).dt.days.to_numpy()//28
    n=int(offsets.max())+1
    return np.random.default_rng(20261205).multinomial(n,np.full(n,1/n),size=2000)[:,offsets].astype(float)


def boot_scores(y,score,alert,weights):
    sorted_idx=np.argsort(-score,kind="stable")
    group_ends=np.flatnonzero(np.r_[score[sorted_idx][1:] != score[sorted_idx][:-1],True])
    selected=weights[:,sorted_idx]
    tp=(selected*y[sorted_idx]).cumsum(axis=1)[:,group_ends]
    total=selected.cumsum(axis=1)[:,group_ends]
    p=np.divide(tp,total,out=np.zeros_like(tp),where=total>0)
    n=weights@y
    ap_num=(p*np.diff(tp,axis=1,prepend=0)).sum(axis=1)
    ap=np.divide(ap_num,n,out=np.full_like(n,np.nan),where=n>0)
    hits=weights@(y&alert)
    false=weights@(~y&alert)
    f1=np.divide(2*hits,n+hits+false,out=np.full_like(n,np.nan),where=n+hits+false>0)
    return {"ap":ap,"f1":f1}

def main():
    prices,direct=[],[]
    intervals=[]
    weights=None
    for model in MODELS:
        for period in STARTS:
            for arm in ARMS:
                pg=PRICE_OUT/model/period/arm
                dg=OUT/model/period/arm
                pm=pd.read_csv(pg/"metrics.csv")
                dm=pd.read_csv(dg/"metrics.csv")
                assert len(pm)==len(dm)==5
                p=pd.read_csv(pg/"predictions.csv",parse_dates=[DATE,"resolved_at"]).sort_values(KEYS,ignore_index=True)
                d=pd.read_csv(dg/"predictions.csv",parse_dates=[DATE,"resolved_at"]).sort_values(KEYS,ignore_index=True)
                pd.testing.assert_frame_equal(p[KEYS+LABELS],d[KEYS+LABELS],check_exact=False,atol=1e-8,rtol=0)
                for label,folder in (("price",pg),("direct",dg)):
                    table=pd.read_csv(folder/"thresholds.csv")
                    assert table.validation_n.sum()==1191 and table.validation_false_positive_rate.le(.10).all()
                    assert table.last_validation_label.str.startswith("2025").all()
                    locked=pd.read_csv(folder/"validation_raw.csv")
                    assert len(locked)==1191
                pv=pd.read_csv(pg/"validation_raw.csv",parse_dates=[DATE,"resolved_at"]).sort_values(KEYS,ignore_index=True)
                dv=pd.read_csv(dg/"validation_raw.csv",parse_dates=[DATE,"resolved_at"]).sort_values(KEYS,ignore_index=True)
                pd.testing.assert_frame_equal(pv[KEYS+LABELS],dv[KEYS+LABELS],check_exact=False,atol=1e-8,rtol=0)
                if weights is None:
                    weights=bootstrap_weights(p)
                y=p.spike_label.to_numpy(dtype=bool)
                a=boot_scores(y,p.score.to_numpy(),p.alert.to_numpy(dtype=bool),weights)
                b=boot_scores(y,d.score.to_numpy(),d.alert.to_numpy(dtype=bool),weights)
                for metric in a:
                    lower,upper=np.nanquantile(b[metric]-a[metric],[.025,.975])
                    intervals.append(dict(model=model,period=period,arm=arm,metric=metric,
                                          lower_95=lower,upper_95=upper))
                for rows in (pm,dm):
                    overall=rows.loc[rows.item.eq("전체")].iloc[0]
                    assert (overall.n,overall.actual_spikes,overall.episodes)==(1099,126,54)
                prices.append(pm)
                direct.append(dm)
    pm,dm=pd.concat(prices,ignore_index=True),pd.concat(direct,ignore_index=True)
    pair=pm.merge(dm,on=INDEX+["n","actual_spikes","episodes"],suffixes=("_price","_direct"),validate="one_to_one")
    assert len(pair)==280
    for metric in SCORES:
        if f"{metric}_direct" in pair:
            pair[f"delta_{metric}"]=pair[f"{metric}_direct"]-pair[f"{metric}_price"]
    assess(pm,dm,pair)
    pd.DataFrame(intervals).to_csv(OUT/"route_paired_28day_intervals.csv",index=False,encoding="utf-8-sig")
    print(pair.loc[pair.item.eq("전체"),INDEX+["ap_price","ap_direct","f1_price","f1_direct",
        "detected_episodes_price","detected_episodes_direct","fp_price","fp_direct"]].to_string(index=False))


if __name__=="__main__":
    main()
