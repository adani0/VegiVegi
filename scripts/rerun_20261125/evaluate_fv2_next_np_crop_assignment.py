"""Test quality- and retention-based per-crop selection among current NeuralProphet variants."""

from itertools import product
import json

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.metrics import average_precision_score
from threadpoolctl import threadpool_limits

import evaluate_fv2_next_distribution_rank as common
from evaluate_fv2_next_logit_path_mixture import SOURCE, annual as np_annual, probabilities
EPOCH=common.ROOT/"model_results/fv2_next_np_epoch_average"


OUT=common.ROOT/"model_results/fv2_next_np_crop_assignment"
DATE=common.DATE
KEYS=common.KEYS
IDENTITY=KEYS+["spike_label","run_id"]
ITEMS=("대파","무","배추","양파")
RULES=("baseline","AP","F1","AP_sparse_protect","AP_soft_pool","preserve_all_alert_dates")
REGISTRY={
    "baseline":("seed_first","all","bce_control"),
    "mixed7":("seed_first","all","odds_mean"),
    "mean3":("seed_first","higher","raw_mean"),
}
FAMILIES=(*REGISTRY,"ridge_last","ridge_average15")


def form(frame,cutoff):
    p=frame.sort_values(KEYS,ignore_index=True)
    side=p[IDENTITY].copy()
    for name,method in REGISTRY.items():
        side[name]=probabilities(p,*method)
    folder=EPOCH/"scores/ridge_02"/f"{cutoff:%Y%m%d}"
    sources=[pd.read_csv(path,parse_dates=KEYS[1:]) for path in sorted(folder.glob("*_20261204.csv"))]
    supplement=pd.concat(sources,ignore_index=True)[KEYS+["last","weight_last15"]].rename(
        columns={"last":"ridge_last","weight_last15":"ridge_average15"})
    matrix=side.merge(supplement,on=KEYS,how="left",validate="one_to_one")
    assert len(matrix)==len(p) and np.isfinite(matrix[list(FAMILIES)]).all().all()
    return matrix


def decisions(valid,quarter,n):
    known=valid.loc[valid.resolved_at.lt(quarter[DATE].min())]
    assert (known[DATE]<quarter[DATE].min()).all()
    validity=known.assign(score=known[n])
    x=quarter.assign(score=quarter[n])
    return x.score.gt(x.item.map(common.cuts(validity))).to_numpy()


def by_crop(valid,quarters):
    rows=[]
    for crop,family in product(ITEMS,FAMILIES):
        y=[]; z=[]; tp,fp,lost=0,0,0
        for period in quarters:
            mask=period.item.eq(crop).to_numpy()
            sub=period.loc[mask].copy()
            old=decisions(valid,period,"baseline")[mask]
            yes=decisions(valid,period,family)[mask]
            actual=sub.spike_label.to_numpy(bool)
            y.extend(actual)
            z.extend(sub[family])
            tp+=int((actual&yes).sum())
            fp+=int((~actual&yes).sum())
            lost+=int((old&actual&~yes).sum())
        res=dict(item=crop,family=family,ap=average_precision_score(y,z),f1=2*tp/(sum(y)+tp+fp),
                 tp=tp,fp=fp,lost_alerts=lost,seen=sum(y))
        rows.append(res)
    return pd.DataFrame(rows)


def assignment(screen,rule):
    config={}
    for crop,g in screen.groupby("item"):
        baseline=g.loc[g.family.eq("baseline")].iloc[0]
        base_weight={x:float(x=="baseline") for x in FAMILIES}
        if rule=="baseline" or (rule.endswith("sparse_protect") and baseline.seen<15):
            config[crop]=base_weight
            continue
        if rule=="AP_soft_pool":
            w=softmax((g.ap.to_numpy()-g.ap.max())/.045)
            config[crop]=dict(zip(g.family,.7*w,strict=True))
            config[crop]["baseline"]+=.30
            continue
        if rule=="preserve_all_alert_dates":
            g=g.loc[g.lost_alerts.eq(0)&g.fp.le(baseline.fp)]
        metric="f1" if rule=="F1" else "ap"
        best=g.sort_values([metric,"family"],ascending=[False,True]).iloc[0].family
        config[crop]={x:float(x==best) for x in FAMILIES}
    return config


def combine(f,w):
    score=np.zeros(len(f))
    for crop,index in f.groupby("item").indices.items():
        m=f.iloc[index][list(FAMILIES)].to_numpy()
        score[index]=m@np.array([w[crop][x] for x in FAMILIES])
    return f[IDENTITY].assign(score=score)


@threadpool_limits.wrap(limits=2)
def main():
    OUT.mkdir(exist_ok=True)
    common.OUT=OUT
    protocol={
        "formula":"candidate score families on common chronology, exact 7-day at least 20%",
        "candidates":FAMILIES,"selection":RULES,"scores":"four fixed-calibrated 2025 fold files (Q2–Q4 heads)",
        "lock":"per-crop score selection and weights defined before using 2026 comparison scores",
        "note":"small-crop rule uses baseline if fewer than 15 actual validation spikes; all retention constraints 2025 only",
    }
    (OUT/"protocol.json").write_text(json.dumps(protocol,indent=2),encoding="utf-8")
    init=form(np_annual(),common.FOLDS[0])
    raw=pd.read_csv(SOURCE/"validation_rolling_scores.csv",parse_dates=KEYS[1:])
    blocks=[]
    for a,b in zip(common.FOLDS[1:-1],common.FOLDS[2:],strict=True):
        blocks.append(form(raw.loc[raw[DATE].ge(a)&raw[DATE].lt(b)],a))
    criteria=by_crop(init,blocks)
    criteria.to_csv(OUT/"by_crop_validation_2025.csv",index=False,encoding="utf-8-sig")
    locked={r:assignment(criteria,r) for r in RULES}
    (OUT/"selection_2025.json").write_text(json.dumps(locked,ensure_ascii=False,indent=2),encoding="utf-8")
    final=form(pd.read_csv(SOURCE/"test_scores.csv",parse_dates=KEYS[1:]),common.FOLDS[-1])
    stats,thresholds=[],{}
    for rule,spec in locked.items():
        records,thresholds[rule]=common.evaluate(rule,combine(init,spec),combine(final,spec))
        stats.extend(records)
    pd.DataFrame(stats).to_csv(OUT/"test_metrics.csv",index=False,encoding="utf-8-sig")
    (OUT/"thresholds_2025.json").write_text(json.dumps(thresholds,ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"{len(criteria)} crop-specific validation comparisons, {len(locked)} fixed procedures scored.",flush=True)


if __name__=="__main__":
    main()
