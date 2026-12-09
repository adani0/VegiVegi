"""Test direct NeuralProphet ensembles trained on resampled historical date blocks."""

from datetime import datetime, timezone
from itertools import product
import json

from neuralprophet import set_log_level
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
import torch

from build_exact7_price_diff_panel import load_diff_panel
from evaluate_exact7_distribution import cohorts
from evaluate_fv2_neuralprophet_fit_protocol import DATE, KEYS, LABELS, ROOT, model_rows
from evaluate_fv2_next_np_tail_objectives import fit, validate
import evaluate_fv2_next_distribution_rank as common


OUT=ROOT/"model_results/fv2_next_np_block_bagging"
SEEDS=tuple(range(33101,33109))
COUNTS=(4,8)
MODES=("full","drop_15","drop_30")
LOSSES=("bce","ridge_02")
FORMS=("probability_mean","odds_mean")
SCREEN_END=datetime.fromisoformat("2026-12-09T14:34:00+00:00")
BLOCK_DAYS=28
EPOCH=pd.Timestamp("2016-01-01")
IDMAP={"대파":0,"무":1,"배추":2,"양파":3}


def select_rows(train, mode, seed):
    if mode=="full":
        return train
    block=((train[DATE]-EPOCH).dt.days//BLOCK_DAYS).to_numpy(int)
    assert (block>=0).all()
    key=IDMAP[train.item.iloc[0]]
    gen=np.random.default_rng(np.random.SeedSequence([seed,key,17031]))
    draws=gen.random(int(block.max()+1))
    kept=train.loc[draws[block]>({"drop_15":.15,"drop_30":.30}[mode])]
    assert len(kept)>=500 and kept.spike_label.nunique()==2
    return kept


def forecast(known, held, cutoff, mode, loss, seeds):
    folder=OUT/"scores"/f"{mode}__{loss}"/f"{cutoff:%Y%m%d}"
    folder.mkdir(parents=True,exist_ok=True)
    parts=[]
    for crop,rows in held.groupby("item",sort=True):
        train=known.loc[known.item.eq(crop)&known.resolved_at.lt(cutoff)]
        assert train.resolved_at.max()<cutoff<=rows[DATE].min()
        rows=rows.sort_values(KEYS,ignore_index=True)
        part=rows[LABELS].copy()
        for seed in seeds:
            path=folder/f"{crop}_{seed}.csv"
            if path.exists():
                saved=pd.read_csv(path,parse_dates=KEYS[1:],float_precision="round_trip")
                pd.testing.assert_frame_equal(saved[KEYS],rows[KEYS])
                score=saved.score.to_numpy()
            else:
                resampled=select_rows(train,mode,seed)
                score=expit(fit(resampled,rows,seed,loss))
                fitted=rows[KEYS].assign(score=score,full_n=len(train),used_n=len(resampled))
                temp=path.with_suffix(".part")
                fitted.to_csv(temp,index=False,encoding="utf-8-sig")
                temp.replace(path)
            part[str(seed)]=score
        parts.append(part)
    return pd.concat(parts,ignore_index=True).sort_values(KEYS,ignore_index=True)


def combine(frame, count, style):
    matrix=frame[list(map(str,SEEDS[:count]))].to_numpy()
    return matrix.mean(axis=1) if style=="probability_mean" else expit(logit(matrix.clip(.0001,.9999)).mean(axis=1))


@threadpool_limits.wrap(limits=2)
def main():
    torch.set_num_threads(2)
    set_log_level("ERROR")
    OUT.mkdir(exist_ok=True)
    common.OUT=OUT
    panel,meta=load_diff_panel()
    known,q=model_rows(panel,cohorts())
    valid=q.loc[q.split.eq("validation")]
    assert (len(valid),int(valid.spike_label.sum()))==(1191,133)
    settings=dict(
        dataset_sha256=meta["sha256"],seeds=SEEDS,losses=LOSSES,subsampling=MODES,aggregation=FORMS,
        block_days=BLOCK_DAYS,target="existing exact +7 days and +20 percent",
        details="sample deterministic 28-day training blocks without replacement independently by crop and initialization, "
                "but all original past prices and weather remain eligible as causal inputs. No duplication or synthetic labels.",
        selectors="max 2025 mean AP; max 2025 mean F1 subject to no additional validation FP vs same-size BCE full group",
        cutoff="only prior 2025 resolved negatives in folds and full 2025 negatives for frozen 2026.",
        stop_screen_utc=SCREEN_END.isoformat(),
    )
    (OUT/"protocol.json").write_text(json.dumps(settings,indent=2),encoding="utf-8")
    rows=[]; cases={}; annual={}
    for loss,mode in product(LOSSES,MODES):
        if datetime.now(timezone.utc)>=SCREEN_END and rows:
            break
        key=(mode,loss)
        annual[key]=forecast(known,valid,common.FOLDS[0],mode,loss,SEEDS)
        slices=[]
        for start,stop in zip(common.FOLDS[1:-1],common.FOLDS[2:],strict=True):
            y=valid.loc[valid[DATE].ge(start)&valid[DATE].lt(stop)]
            slices.append(forecast(known,y,start,mode,loss,SEEDS))
            print(f"{mode} {loss} quarter {start:%Y-%m-%d} complete",flush=True)
        for count,style in product(COUNTS,FORMS):
            name=f"{mode}__{loss}__n{count}__{style}"
            cases[name]=(key,count,style)
            v=annual[key].assign(score=combine(annual[key],count,style))
            p=[block.assign(score=combine(block,count,style)) for block in slices]
            rows.append(dict(candidate=name,mode=mode,loss=loss,count=count,style=style,**validate(v,p,"score")))
        pd.DataFrame(rows).to_csv(OUT/"screen_2025.csv",index=False)
    table=pd.DataFrame(rows)
    choices={}
    for count in COUNTS:
        group=table.loc[table["count"].eq(count)]
        baseline=group.loc[group["mode"].eq("full")&group.loss.eq("bce")&group["style"].eq("probability_mean")].iloc[0]
        feasible=group.loc[group.fp.le(baseline.fp)]
        best=f"{baseline.candidate}"
        for function,variant in (
            ("control",best),
            ("AP",group.sort_values(["mean_ap","candidate"],ascending=[False,True]).iloc[0].candidate),
            ("F1",feasible.sort_values(["mean_f1","fp","candidate"],ascending=[False,True,True]).iloc[0].candidate),
        ):
            choices.setdefault(variant,[]).append(function)
    (OUT/"selection_2025.json").write_text(json.dumps(choices,indent=2),encoding="utf-8")
    test=q.loc[q.split.eq("test")]
    assert (len(test),int(test.spike_label.sum()))==(1099,126)
    reports,thresholds,predicted=[],{},{}
    for candidate in choices:
        key,count,style=cases[candidate]
        if key not in predicted:
            predicted[key]=forecast(known,test,common.FOLDS[-1],*key,SEEDS)
        prior=annual[key].assign(score=combine(annual[key],count,style))
        stage=predicted[key].assign(score=combine(predicted[key],count,style))
        current,thresholds[candidate]=common.evaluate(candidate,prior,stage)
        reports.extend(current)
    pd.DataFrame(reports).to_csv(OUT/"test_metrics.csv",index=False,encoding="utf-8-sig")
    (OUT/"thresholds_2025.json").write_text(json.dumps(thresholds,ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"{len(rows)} experiments; {len(choices)} selected before test",flush=True)


if __name__=="__main__":
    main()

