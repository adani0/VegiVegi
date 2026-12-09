"""Audit and summarize the evening's common-cohort comparisons."""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from audit_fv2_followup_comparable import IDENTITY, KEY, RESULTS, ROOT, keys, read, replay
from summarize_fv2_followup_intervals import statistic

OUT = RESULTS / "fv2_midnight_report"
STATIC = (
    "fv2_next_score_drift","fv2_next_sequence_architectures","fv2_next_episode_loss",
    "fv2_next_chronos2","fv2_next_seasonal_experts","fv2_next_lunar_calendar",
    "fv2_next_rocket","fv2_next_distributional_scale","fv2_next_representation",
    "fv2_next_logit_path_mixture","fv2_midnight_stability_search","fv2_next_tabpfn_local",
    "fv2_midnight_extended_search","fv2_next_fno_controlled","fv2_next_kernel","fv2_next_np_tail_objectives",
    "fv2_next_np_fixed_basket","fv2_next_np_crop_pooling_v02","fv2_next_np_architecture_grid","fv2_next_blend_corrections",
    "fv2_next_np_seed_pool","fv2_next_weather_seasonal_departures","fv2_next_horizon_multitask",
    "fv2_next_long_context","fv2_next_garch","fv2_next_seasonal_cutoff",
    "fv2_next_np_block_bagging","fv2_next_np_epoch_average","fv2_next_np_seed_weighting",
    "fv2_next_guarded_alert_reduction","fv2_next_seasonal_reversion",
    "fv2_next_guarded_alert_rescue","fv2_next_multiscale_basis","fv2_next_np_crop_assignment",
)
GROUPED = (
    ("fv2_next_weather_lags","test_scores.csv",["model","weather"],"fixed_2025_non_spike"),
    ("fv2_next_operating_point","test_predictions.csv",["source","rule"],"alert"),
    ("fv2_next_horizon_shape","test_decisions.csv","method","fixed_2025"),
    ("fv2_next_exact_localization","test_scores.csv","candidate","fixed_2025"),
    ("fv2_next_fixed_basket_features","test_scores.csv",["model","inputs"],"fixed_2025"),
    ("fv2_next_quantile_boosting","test_predictions.csv","candidate","alert"),
    ("fv2_next_boosting_families","test_predictions.csv","candidate","alert"),
    ("fv2_next_causal_analogs","test_scores.csv","method","fixed_2025_cutoff"),
    ("fv2_next_regime_gated","test_predictions.csv","candidate","alert_static"),
    ("fv2_next_additive_gam","test_predictions.csv","candidate","alert"),
    ("fv2_next_ordinal_targets","test_predictions.csv","candidate","alert"),
    ("fv2_next_markov_states","test_predictions.csv","candidate","alert"),
    ("fv2_next_markov_switching","test_predictions.csv","candidate","alert"),
    ("fv2_next_market_price_decomposition","test_forecasts.csv",["design","method"],"fixed_2025"),
    ("fv2_next_market_leave_one_out","test_scores.csv",["model","inputs"],"fixed_2025"),
    ("fv2_next_market_price_factors","test_scores.csv",["model","inputs"],"fixed_2025"),
    ("fv2_next_peer_crop_inputs","test_scores.csv",["model","inputs"],"fixed_2025"),
    ("fv2_next_np_logit_simplex","test_predictions.csv",["flavor","recipe"],"alert"),
    ("fv2_next_partial_auc","smooth_tail/test_predictions.csv","candidate","alert"),
    ("fv2_next_np_guard_history","sixteen_voter_screen/selected_alerts_2026.csv.gz",None,"alert"),
)
WIDE = (
    ("fv2_next_np_weather18", lambda x: x.startswith("year_2025_frozen_cutoff_"),"year_2025_frozen_cutoff_"),
    ("fv2_next_np_logit_path", lambda x: x.startswith("own_annual_cutoff_"),"own_annual_cutoff_"),
)
DATE = KEY[1]
POLICY_PREFIX = {
    "fv2_next_operating_point": "source-specific static 2025 rule",
    "fv2_next_weather_lags": "historical procedure reported by source",
    "fv2_next_horizon_shape": "historical procedure reported by source",
    "fv2_next_exact_localization": "historical procedure reported by source",
    "fv2_next_seasonal_cutoff": "2025 static or season-weighted negatives by crop",
    "fv2_next_guarded_alert_reduction": "2025 fixed cutoff with an earlier-only consensus veto",
    "fv2_next_guarded_alert_rescue": "2025 fixed cutoff with veto and alternate-score rescue",
    "fv2_next_np_guard_history": "2025 fixed cutoff, 16-voter guard selected subject to 2022-24 retention constraints",
}


def warn_values(frame, field):
    values = frame[field]
    assert not values.isna().any()
    if values.dtype == bool:
        return values.to_numpy()
    normalized = values.astype(str).str.lower().map({"true":True,"false":False,"1":True,"0":False})
    assert normalized.notna().all(), field
    return normalized.to_numpy(bool)


def sources():
    roster = {p.name:p for p in RESULTS.iterdir() if p.name.startswith("fv2_")}
    for branch in STATIC:
        folder = roster.get(branch)
        if folder is None or "test_metrics.csv" not in {f.name for f in folder.iterdir()}:
            continue
        for path in sorted(folder.glob("test_*.csv")):
            if path.name=="test_metrics.csv":
                continue
            f=read(path)
            assert "score" in f and "alert" in f, path
            yield branch,path.stem.removeprefix("test_"),path,f,"alert",POLICY_PREFIX.get(branch,"full 2025 per-crop FPR cut")
    for branch,filename,grouping,flag in GROUPED:
        folder=roster.get(branch)
        if folder is None or not (folder / filename).is_file():
            continue
        path=folder/filename
        fields=read(path)
        if grouping is None:
            yield branch,"selected_16_voter_guard",path,fields,flag,POLICY_PREFIX[branch]
            continue
        for variant,frame in fields.groupby(grouping,sort=False):
            name="|".join(variant if isinstance(variant,tuple) else (variant,))
            yield branch,name,path,frame,flag,POLICY_PREFIX.get(branch,"full 2025 per-crop FPR cut")
    for branch,match,prefix in WIDE:
        folder=roster.get(branch)
        if folder is None or "test_scores.csv" not in {f.name for f in folder.iterdir()}:
            continue
        path=folder/"test_scores.csv"
        frame=read(path)
        for flag in frame:
            if match(flag):
                variant=flag.removeprefix(prefix)
                yield branch,variant,path,frame.assign(score=frame[variant]),flag,"full 2025 per-crop FPR cut"


def fixed_metrics(frame, flag):
    y=frame.spike_label.to_numpy(bool)
    announced=warn_values(frame,flag)
    hits=(y&announced)
    tp=int(hits.sum())
    fp=int((~y&announced).sum())
    total=tp+fp
    episodes=len(frame.loc[hits,["item","run_id"]].drop_duplicates())
    positives = int(y.sum())
    negatives = len(y) - positives
    return {"announced":total,"tp":tp,"fp":fp,"episodes":episodes,
            "f1":2*tp/(total+positives), "precision":tp / max(total,1),
            "recall":tp / max(positives,1), "fpr":fp / max(negatives,1),
            "accuracy":(tp + negatives - fp) / len(y)}


def paired_differences(anchor, challenger, block_days=28):
    parent=anchor.sort_values(KEY,ignore_index=True)
    child=challenger.sort_values(KEY,ignore_index=True)
    pd.testing.assert_frame_equal(parent[IDENTITY],child[IDENTITY],check_dtype=False)
    block=(parent[DATE]-parent[DATE].min()).dt.days.to_numpy()//block_days
    n=int(block.max()+1)
    prng=np.random.default_rng(20261209)
    samples=prng.integers(n,size=(2000,n))
    counts=np.stack([np.bincount(row,minlength=n) for row in samples])
    weights=np.concatenate([np.ones((1,len(block)),int),counts[:,block]])
    a=statistic(parent,weights)
    b=statistic(child,weights)
    out=[]
    for metric in a:
        d=b[metric]-a[metric]
        lo,hi=np.quantile(d[1:],[.025,.975])
        out.append(dict(metric=metric,prior=a[metric][0],new=b[metric][0],delta=d[0],lo=lo,hi=hi))
    return out


def events(f, name):
    hits=f.loc[f.spike_label.eq(1) & f[name]]
    earliest=hits.groupby(["item","run_id"])[DATE].min()
    return earliest


def main():
    OUT.mkdir(exist_ok=True)
    anchor=read(RESULTS/"fv2_next_neuralprophet_seed_combine/test_seed_20261204__both.csv")
    base=keys(anchor)
    matched = [{"study":"fv2_anchor","candidate":"direct NeuralProphet initial seed","item":"전체",**replay(anchor)}]
    fixed = [{"study":"fv2_anchor","candidate":"direct NeuralProphet initial seed",
              "policy":"full 2025 per-crop FPR cut",**fixed_metrics(anchor,"alert")}]
    audit=[]
    for study,candidate,path,cohort,flag,policy in sources():
        pd.testing.assert_frame_equal(keys(cohort),base,check_dtype=False,obj=f"{study}/{candidate}")
        assert len(cohort)==1099 and cohort.spike_label.sum()==126 and np.isfinite(cohort.score).all()
        for item, part in [("전체",cohort),*cohort.groupby("item",sort=True)]:
            matched.append({"study":study,"candidate":candidate,"item":item,**replay(part)})
        fixed.append({"study":study,"candidate":candidate,"policy":policy,**fixed_metrics(cohort,flag)})
        audit.append({"study":study,"candidate":candidate,"n":len(cohort),
                      "matching_keys_labels_episode_ids":True,"score_source":str(path.relative_to(ROOT))})
    pd.DataFrame(matched).to_csv(OUT/"equal116_comparison.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(fixed).to_csv(OUT/"operating_comparison.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(audit).to_csv(OUT/"cohort_audit.csv",index=False,encoding="utf-8-sig")
    home=RESULTS/"fv2_next_logit_path_mixture"
    comparisons=[]
    sensitivity=[]
    crops=[]
    cases=[]
    spotlight = [
        ("seed_first__all__odds_mean",home/"test_seed_first__all__odds_mean.csv"),
        ("seed_first__higher__raw_mean",home/"test_seed_first__higher__raw_mean.csv"),
    ]
    for candidate in ("np_base__hurdle__downweight_only__0.08","np_ridge__forest__raw_logits__0.16"):
        path=RESULTS/"fv2_next_blend_corrections"/f"test_{candidate}.csv"
        if path.is_file():
            spotlight.append((candidate,path))
    epoch="ridge_02__initial__weight_last15"
    path=RESULTS/"fv2_next_np_epoch_average"/f"test_{epoch}.csv"
    if path.is_file():
        spotlight.append((epoch,path))
    for name in ("AP","F1"):
        path=RESULTS/"fv2_next_np_crop_assignment"/f"test_{name}.csv"
        if path.is_file():
            spotlight.append((f"crop_assignment_{name}",path))
    for candidate,path in spotlight:
        other=read(path)
        current=paired_differences(anchor,other)
        comparisons.extend({"candidate":candidate,**value} for value in current)
        for span in (7,14,28,56):
            values = current if span==28 else paired_differences(anchor,other,block_days=span)
            sensitivity.extend({"candidate":candidate,"block_days":span,**value} for value in values)
        for crop, group in other.groupby("item",sort=True):
            prior=anchor.loc[anchor.item.eq(crop)]
            for flag in ("alert","top29"):
                crops.append({"candidate":candidate,"item":crop,"rule":flag,
                              **{f"old_{k}":v for k,v in fixed_metrics(prior,flag).items()},
                              **{f"new_{k}":v for k,v in fixed_metrics(group,flag).items()},
                              "old_ap":replay(prior)["ap"],"new_ap":replay(group)["ap"]})
        for policy in ("alert","top29"):
            both=events(anchor,policy).to_frame("old").join(events(other,policy).rename("new"),how="outer")
            both["day_change"]=(both.new-both.old).dt.days
            both=both.reset_index()
            both["candidate"]=candidate
            both["policy"]=policy
            cases.append(both)
    pd.DataFrame(comparisons).to_csv(OUT/"primary_paired_intervals.csv",index=False,encoding="utf-8-sig")
    pd.concat(cases,ignore_index=True).to_csv(OUT/"primary_episode_changes.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(sensitivity).to_csv(OUT/"primary_block_sensitivity.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(crops).to_csv(OUT/"primary_crop_changes.csv",index=False,encoding="utf-8-sig")
    t=datetime.now(ZoneInfo("Asia/Seoul"))
    print(f"{t.isoformat(timespec='seconds')} checked {len(audit)} new score sets and the fv2 anchor")


if __name__ == "__main__":
    main()
