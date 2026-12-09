"""Pool prespecified groups of fresh NeuralProphet fits, choosing rules in 2025 only."""

from datetime import datetime, timezone
import hashlib
from itertools import product
import json
import time

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

import evaluate_fv2_next_distribution_rank as common
from evaluate_fv2_next_distribution_rank import DATE, FOLDS, KEYS, ROOT


SOURCE=ROOT/"model_results/fv2_next_np_seed_replication"
OUT=ROOT/"model_results/fv2_next_np_seed_pool"
DEADLINE=datetime.fromisoformat("2026-12-09T14:49:00+00:00")
IDENTITY=KEYS+["spike_label","run_id"]
MODELS=("no_penalty","inverse_odds_all","raw_mean_01_02_04")
COUNTS=(5,10,20,40)
RECIPES=("mean","trim20","mean_logit","consensus","median")
SEEDS=tuple(range(27100,27140))
OPTIONS=list(product(MODELS,COUNTS,RECIPES))
CONTROL=("no_penalty",40,"mean")


def finished():
    return [seed for seed in SEEDS if (SOURCE/f"seed_{seed}/completed.json").is_file()]


def read_scores(seeds,split,methods):
    data={}
    base=None
    for seed in seeds:
        directory=SOURCE/f"seed_{seed}"
        complete=json.loads((directory/"completed.json").read_text(encoding="utf-8"))
        artifact=directory/f"{split}_scores.csv"
        assert complete["score_sha256"][split]==hashlib.sha256(artifact.read_bytes()).hexdigest()
        sample=pd.read_csv(artifact,usecols=IDENTITY+list(methods),parse_dates=KEYS[1:],float_precision="round_trip")
        sample=sample.sort_values(KEYS,ignore_index=True)
        identity=sample[IDENTITY]
        if base is None:
            base=identity
        else:
            pd.testing.assert_frame_equal(base,identity,check_dtype=False)
        data[seed]=sample
    assert np.all((base.resolved_at-base[DATE]).eq(pd.Timedelta(days=7)))
    expected=(1191,133) if split=="validation" else (1099,126)
    assert (len(base),int(base.spike_label.sum()))==expected
    return base,{name:np.column_stack([data[seed][name] for seed in seeds]) for name in methods}


def pool(matrix,style):
    if style=="mean":
        return matrix.mean(axis=1)
    if style=="mean_logit":
        return expit(logit(matrix.clip(.0001,.9999)).mean(axis=1))
    if style=="median":
        return np.median(matrix,axis=1)
    if style=="consensus":
        return matrix.mean(axis=1)-.5*matrix.std(axis=1)
    ordered=np.sort(matrix,axis=1)
    trim=matrix.shape[1]//5
    return ordered[:,trim:-trim].mean(axis=1)


def group_name(option):
    method,n,style=option
    return f"{method}__n{n}__{style}"


def screening(frame, score):
    plate=frame.assign(score=score)
    rows=[]
    for begin,end in zip(FOLDS[1:-1],FOLDS[2:],strict=True):
        prior=plate.loc[plate.resolved_at.lt(begin)]
        sample=plate.loc[plate[DATE].ge(begin)&plate[DATE].lt(end)]
        alert=sample.score.gt(sample.item.map(common.cuts(prior))).to_numpy()
        r=common.summarize(sample,alert)
        r["budget_tp"]=common.summarize(sample,common.budget(sample,7))["tp"]
        rows.append(r)
    return dict(ap=np.mean([r["ap"] for r in rows]),f1=np.mean([r["f1"] for r in rows]),
                fp=sum(r["fp"] for r in rows),tp=sum(r["tp"] for r in rows),
                quarter_budget_tp=sum(r["budget_tp"] for r in rows))


@threadpool_limits.wrap(limits=2)
def main():
    OUT.mkdir(exist_ok=True)
    common.OUT=OUT
    settings=dict(seeds=SEEDS, methods=MODELS,counts=COUNTS,pool_methods=RECIPES,
                  selection="2025 Q2–Q4 chronological threshold transfer under the same January training vintage",
                  ordering="first n predetermined seeds, no individual seed selection; use all available groups",
                  test="rerun frozen 2026 test independently of search; own full 2025 cutoff; same 116 alerts")
    (OUT/"protocol.json").write_text(json.dumps(settings,indent=2),encoding="utf-8")
    while not len(finished())==max(COUNTS) and datetime.now(timezone.utc)<DEADLINE:
        time.sleep(25)
    n_done=len(finished())
    counts=[count for count in COUNTS if count<=n_done and all(seed in finished() for seed in SEEDS[:count])]
    assert counts, "No predetermined group of five complete before the deadline"
    selected_seeds=SEEDS[:max(counts)]
    v,mat=read_scores(selected_seeds,"validation",MODELS)
    options={group_name(c):c for c in OPTIONS if c[1] in counts}
    board=pd.DataFrame([dict(candidate=name,model=m,n=n,method=style,
                             **screening(v,pool(mat[m][:,:n],style))) for name,(m,n,style) in options.items()])
    board.to_csv(OUT/"screen_2025.csv",index=False)
    largest=group_name(("no_penalty",max(counts),"mean"))
    control=board.loc[board.candidate.eq(largest)].iloc[0]
    picks={}
    for m,sub in board.groupby("model"):
        baseline=group_name((m,max(counts),"mean"))
        picks.setdefault(baseline,[]).append("largest_group_mean")
        for label,metric,subset in (
            ("AP","ap",sub),
            ("F1_no_more_FP","f1",sub.loc[sub.fp.le(control.fp)]),
            ("matched_count","quarter_budget_tp",sub),
        ):
            if len(subset):
                first=subset.sort_values([metric,"fp","candidate"],ascending=[False,True,True]).candidate.iloc[0]
                picks.setdefault(first,[]).append(label)
    (OUT/"selection_2025.json").write_text(json.dumps(picks,indent=2),encoding="utf-8")
    test,zmat=read_scores(selected_seeds,"test",MODELS)
    summary,thresholds=[],{}
    for candidate in picks:
        method,count,style=options[candidate]
        rows,thresholds[candidate]=common.evaluate(candidate,v.assign(score=pool(mat[method][:,:count],style)),
                                                 test.assign(score=pool(zmat[method][:,:count],style)))
        summary.extend(rows)
    pd.DataFrame(summary).to_csv(OUT/"test_metrics.csv",index=False,encoding="utf-8-sig")
    (OUT/"thresholds_2025.json").write_text(json.dumps(thresholds,ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"{len(board)} procedures across {len(selected_seeds)} predeclared seeds, {len(picks)} frozen tests.",flush=True)


if __name__=="__main__":
    main()

