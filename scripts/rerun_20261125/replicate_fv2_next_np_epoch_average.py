"""Repeat the locked last-15 weight-average policy under 40 fixed initializations."""

from datetime import datetime, timezone
import hashlib
import json
import time

import numpy as np
import pandas as pd
from pytorch_lightning import callbacks as pl_callbacks
from scipy.special import expit
from threadpoolctl import threadpool_limits
import torch
from neuralprophet import set_log_level

from audit_fv2_followup_comparable import IDENTITY, KEY as KEYS, ROOT
from build_exact7_price_diff_panel import load_diff_panel
from evaluate_exact7_distribution import cohorts
from evaluate_fv2_neuralprophet_fit_protocol import DATE, LABELS, model_rows
from evaluate_fv2_next_np_epoch_average import EpochRecorder, average, replace
from evaluate_fv2_next_np_tail_objectives import forecast_logits, train_forecaster
import evaluate_fv2_next_distribution_rank as common


OUT=ROOT/"model_results/fv2_next_np_epoch_replication"
SOURCE=ROOT/"model_results/fv2_next_np_seed_replication"
SEEDS=tuple(range(27100,27140))
STOP=datetime.fromisoformat("2026-12-09T14:44:00+00:00")
METHODS=("no_penalty","penalty_020_seed_first","last15")


def train(learning, held, seed):
    saved=EpochRecorder()
    trainer={"enable_model_summary":False,"enable_progress_bar":False,"logger":False,"callbacks":[saved]}
    model, input_data=train_forecaster(learning,held,seed,"ridge_02",options={"trainer_config":trainer})
    assert len(saved.history)==30
    last=expit(forecast_logits(model,input_data))
    replace(model.model,average(saved.history[-15:]))
    avg=expit(forecast_logits(model,input_data))
    return last,avg


def forecast(known, query, cutoff, seed, split, directory):
    result=[]
    original=SOURCE/f"seed_{seed}/{split}_scores.csv"
    meta=json.loads((original.parent/"completed.json").read_text(encoding="utf-8"))
    assert hashlib.sha256(original.read_bytes()).hexdigest()==meta["score_sha256"][split]
    snapshot=pd.read_csv(original,parse_dates=KEYS[1:],float_precision="round_trip")
    for crop,held in query.groupby("item",sort=True):
        learning=known.loc[known.item.eq(crop)&known.resolved_at.lt(cutoff)]
        assert learning.resolved_at.max()<cutoff<=held[DATE].min()
        held=held.sort_values(KEYS,ignore_index=True)
        reference=snapshot.loc[snapshot.item.eq(crop)].sort_values(KEYS,ignore_index=True)
        pd.testing.assert_frame_equal(reference[IDENTITY],held[IDENTITY],check_dtype=False)
        path=directory/f"{split}_{crop}.csv"
        if path.exists():
            scored=pd.read_csv(path,parse_dates=KEYS[1:],float_precision="round_trip")
            pd.testing.assert_frame_equal(scored[IDENTITY],held[IDENTITY],check_dtype=False)
        else:
            raw,avg=train(learning,held,seed)
            np.testing.assert_allclose(raw,reference.penalty_020_seed_first,atol=1e-7,rtol=1e-7)
            scored=held[LABELS].assign(no_penalty=reference.no_penalty,
                                      penalty_020_seed_first=reference.penalty_020_seed_first,last15=avg)
            pending=path.with_suffix(".part")
            scored.to_csv(pending,index=False,encoding="utf-8-sig")
            pending.replace(path)
        result.append(scored)
    return pd.concat(result,ignore_index=True).sort_values(KEYS,ignore_index=True)


def first_hit(sample, alarm):
    return sample.loc[sample.spike_label.eq(1)&alarm].groupby(["item","run_id"])[DATE].min()


def compare(seed,v,t):
    dict_hits={}
    for method in METHODS:
        left=v.assign(score=v[method])
        panel=t.assign(score=t[method])
        yes=panel.score.gt(panel.item.map(common.cuts(left))).to_numpy()
        for label,mark in (("cutoff_2025",yes),("equal116",common.budget(panel,29))):
            stats=common.summarize(panel,mark)
            edges=first_hit(panel,mark)
            dict_hits[method,label]=dict(stats=stats,episodes=edges)
    rows=[]; details=[]
    for key,result in dict_hits.items():
        model,case=key
        rows.append(dict(seed=seed,method=model,policy=case,**result["stats"]))
        if model!="last15":
            continue
        for anchor in METHODS[:2]:
            prev=dict_hits[anchor,case]
            saved=prev["episodes"]
            current=result["episodes"]
            common_episodes=saved.index.intersection(current.index)
            change={name:result["stats"][name]-prev["stats"][name] for name in ("ap","f1","tp","fp","detected")}
            details.append(dict(seed=seed,policy=case,baseline=anchor,**change,retained=len(common_episodes),
                                lost=len(saved.index.difference(current.index)),
                                new=len(current.index.difference(saved.index)),
                                earlier=int((current.loc[common_episodes]<saved.loc[common_episodes]).sum()),
                                later=int((current.loc[common_episodes]>saved.loc[common_episodes]).sum())))
    return rows,details


def summary(delta):
    table=[]
    for (policy,baseline),raw in delta.groupby(["policy","baseline"]):
        record=dict(policy=policy,baseline=baseline,complete=len(raw),f1_up=sum(raw.f1>1e-12),
                    ap_up=sum(raw.ap>1e-12),fp_down=sum(raw.fp<0),
                    f1_up_and_fp_down=sum((raw.f1>1e-12)&(raw.fp<0)),
                    with_no_lost_episode=sum((raw.f1>1e-12)&(raw.fp<0)&raw.lost.eq(0)))
        for var in ("ap","f1","tp","fp","detected"):
            record.update({var+"_median":raw[var].median(),var+"_q25":raw[var].quantile(.25),
                           var+"_q75":raw[var].quantile(.75)})
        table.append(record)
    return pd.DataFrame(table)


@threadpool_limits.wrap(limits=2)
def main():
    torch.set_num_threads(2)
    set_log_level("ERROR")
    if not hasattr(pl_callbacks,"ProgressBarBase"):
        pl_callbacks.ProgressBarBase=pl_callbacks.ProgressBar
    OUT.mkdir(exist_ok=True)
    data,m=load_diff_panel()
    known,panel=model_rows(data,cohorts())
    protocol=dict(
         data_sha256=m["sha256"],seeds=SEEDS,method="locked lambda .02 last 15 weights from the same 30-epoch fit",
         controls=METHODS[:2],rules="frozen 2025 per-crop cut and same 116 alarms",
         threshold_selection="no candidate, seed or target choices from the predictions being evaluated",
    )
    (OUT/"protocol.json").write_text(json.dumps(protocol,indent=2),encoding="utf-8")
    stats=[]; difference=[]
    for seed in SEEDS:
        while not (SOURCE/f"seed_{seed}/completed.json").is_file() and datetime.now(timezone.utc)<STOP:
            time.sleep(13)
        if datetime.now(timezone.utc)>=STOP:
            break
        directory=OUT/f"seed_{seed}"
        directory.mkdir(exist_ok=True)
        vs=forecast(known,panel.loc[panel.split.eq("validation")],common.FOLDS[0],seed,"validation",directory)
        ts=forecast(known,panel.loc[panel.split.eq("test")],common.FOLDS[-1],seed,"test",directory)
        a,b=compare(seed,vs,ts)
        stats.extend(a); difference.extend(b)
        pd.DataFrame(stats).to_csv(OUT/"per_seed_metrics.csv",index=False,encoding="utf-8-sig")
        paired=pd.DataFrame(difference)
        paired.to_csv(OUT/"paired_seed_changes.csv",index=False,encoding="utf-8-sig")
        summary(paired).to_csv(OUT/"replication_summary.csv",index=False,encoding="utf-8-sig")
        print(f"{seed} paired train and test",flush=True)


if __name__=="__main__":
    main()

