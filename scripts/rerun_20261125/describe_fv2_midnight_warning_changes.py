"""Describe the observed outcomes of changed warnings without refitting any rule."""

import json

import numpy as np
import pandas as pd

from evaluate_fv2_next_distribution_rank import DATA, DATE, KEYS, PRICE, ROOT


RESULT=ROOT/"model_results"
OUT=RESULT/"fv2_midnight_report"
HORIZONS=(5,6,8,9)
CANDIDATES={
    "existing":RESULT/"fv2_next_logit_path_mixture/test_seed_first__all__bce_control.csv",
    "preserve_previous":RESULT/"fv2_next_blend_corrections/test_np_base__hurdle__downweight_only__0.08.csv",
    "regularized_7":RESULT/"fv2_next_logit_path_mixture/test_seed_first__all__odds_mean.csv",
    "regularized_3":RESULT/"fv2_next_logit_path_mixture/test_seed_first__higher__raw_mean.csv",
    "last15_weights":RESULT/"fv2_next_np_epoch_average/test_ridge_02__initial__weight_last15.csv",
    "guard_keep_all_2025_true":RESULT/"fv2_next_guarded_alert_reduction/test_no_penalty__margin0.30__agree0.05.csv",
    "guard_allow_one_2025_loss":RESULT/"fv2_next_guarded_alert_reduction/test_raw_mean_01_02_04__margin5.00__agree0.05.csv",
}
IDENTITY=KEYS+["spike_label","run_id"]


def main():
    OUT.mkdir(exist_ok=True)
    manifest=json.loads((DATA/"manifest.json").read_text(encoding="utf-8"))
    panel=pd.read_csv(DATA/manifest["panel"],parse_dates=[DATE],usecols=KEYS[:2]+[PRICE])
    price=panel.set_index(KEYS[:2])[PRICE]
    old=pd.read_csv(CANDIDATES["existing"],parse_dates=KEYS[1:]).sort_values(KEYS,ignore_index=True)
    frame=old[IDENTITY].copy()
    origin=price.reindex(pd.MultiIndex.from_frame(frame[KEYS[:2]])).to_numpy()
    target=price.reindex(pd.MultiIndex.from_frame(frame[KEYS[:2]].assign(**{DATE:frame.resolved_at}))).to_numpy()
    frame["return_7"]=target/origin-1
    frame["return_class"]=pd.cut(frame.return_7,[-np.inf,0.,.10,.20,.35,np.inf],right=False,
                                labels=["nonrise","0_to_10","10_to_20","20_to_35","35_plus"])
    other=[]
    for days in HORIZONS:
        idx=frame[KEYS[:2]].assign(**{DATE:frame[DATE]+pd.Timedelta(days=days)})
        value=price.reindex(pd.MultiIndex.from_frame(idx)).to_numpy()
        other.append(value/origin-1)
    other=np.column_stack(other)
    frame["adjacent_observed"]=np.isfinite(other).sum(axis=1)
    frame["observed_adjacent_spike"]=(other>=.20).any(axis=1)
    frame["nearby_status"]=np.select(
        [frame.observed_adjacent_spike, frame.adjacent_observed.eq(len(HORIZONS)),
         frame.adjacent_observed.gt(0)],
        ["observed_adjacent_spike","no_spike_complete","no_spike_partial"],
        default="no_adjacent_trade")
    assert len(frame)==1099 and frame.spike_label.sum()==126
    binned=[]; nearby=[]; paired=[]
    for claimant,path in CANDIDATES.items():
        f=pd.read_csv(path,parse_dates=KEYS[1:]).sort_values(KEYS,ignore_index=True)
        pd.testing.assert_frame_equal(f[IDENTITY],old[IDENTITY])
        for policy in ("alert","top29"):
            if policy not in f:
                continue
            alarm=f[policy].to_numpy(bool)
            base=old[policy].to_numpy(bool)
            status=np.select([base&alarm, base&~alarm, ~base&alarm],["retained","removed","added"],default="neither")
            description=frame.assign(policy=policy,candidate=claimant,alert=alarm,baseline=base,transition=status)
            pairs=description.loc[status!="neither"].copy()
            paired.append(pairs)
            counts=description.groupby(["return_class","transition"],observed=True).size().rename("n").reset_index()
            binned.append(counts.assign(candidate=claimant,policy=policy))
            false=description.loc[description.spike_label.eq(0)&alarm]
            support=false.groupby("nearby_status").size().rename("n").reset_index()
            nearby.append(support.assign(candidate=claimant,policy=policy,total_false=len(false)))
    pd.concat(binned,ignore_index=True).to_csv(OUT/"warning_changes_by_price_increase.csv",index=False,encoding="utf-8-sig")
    pd.concat(nearby,ignore_index=True).to_csv(OUT/"false_alerts_adjacent_observed_outcomes.csv",index=False,encoding="utf-8-sig")
    pd.concat(paired,ignore_index=True).to_csv(OUT/"warning_changes_2026_detail.csv",index=False,encoding="utf-8-sig")
    print("The target was unchanged; nearby outcomes are descriptive only.",flush=True)


if __name__=="__main__":
    main()
