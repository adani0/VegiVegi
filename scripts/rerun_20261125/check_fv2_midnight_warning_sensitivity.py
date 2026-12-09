"""Audit score improvements across fixed advance choices of warning burden."""

from itertools import product

import numpy as np
import pandas as pd

from audit_fv2_followup_comparable import IDENTITY, KEY as KEYS, ROOT, read
from evaluate_fv2_next_logit_path_mixture import annual, probabilities
import evaluate_fv2_next_distribution_rank as common


RESULT=ROOT/"model_results"
OUT=RESULT/"fv2_midnight_report"
MIX=RESULT/"fv2_next_logit_path_mixture"
EPOCH=RESULT/"fv2_next_np_epoch_average"
PLAN={
    "base":("seed_first__all__bce_control",("seed_first","all","bce_control")),
    "regularized_7":("seed_first__all__odds_mean",("seed_first","all","odds_mean")),
    "regularized_3":("seed_first__higher__raw_mean",("seed_first","higher","raw_mean")),
    "last15_weights":("ridge_02__initial__weight_last15",None),
}
RATES=(.05,.075,.10,.125,.15,.20)
BUDGETS=(15,22,29,36,43,58)


def inputs():
    anchor=annual()
    true_keys=anchor[IDENTITY].sort_values(KEYS,ignore_index=True)
    for name,(source,method) in PLAN.items():
        if method is None:
            path=EPOCH
            scores=pd.concat([read(f) for f in sorted((path/"scores/ridge_02/20250101").glob("*_20261204.csv"))],
                             ignore_index=True)
            v=anchor[IDENTITY].merge(scores[KEYS+["weight_last15"]].rename(columns={"weight_last15":"score"}),
                                    on=KEYS,validate="one_to_one")
        else:
            path=MIX
            v=anchor[IDENTITY].assign(score=probabilities(anchor,*method))
        pd.testing.assert_frame_equal(v[IDENTITY].sort_values(KEYS,ignore_index=True),true_keys)
        t=read(path/f"test_{source}.csv")
        yield name,v,t


def static_cut(prior, rate):
    cut={}
    for crop, rows in prior.groupby("item",sort=True):
        neg=rows.loc[rows.spike_label.eq(0),"score"].to_numpy()
        chosen=int(np.floor(rate*len(neg)+1e-12))
        cut[crop]=np.sort(neg)[::-1][chosen]
        assert (neg>cut[crop]).sum()<=chosen
    return cut


def timing(frame, flag):
    return frame.loc[frame.spike_label.eq(1)&flag].groupby(["item","run_id"])[KEYS[1]].min()


def main():
    report=[]; episodes={}
    for (group, prior, test) in inputs():
        for rate in RATES:
            cutoff=static_cut(prior,rate)
            use=test.score.gt(test.item.map(cutoff)).to_numpy()
            if np.isclose(rate,.10):
                np.testing.assert_array_equal(use,test.alert)
            report.append(dict(model=group,policy="validation_fpr",rule=rate,**common.summarize(test,use)))
            episodes[group,"validation_fpr",rate]=timing(test,use)
        for count in BUDGETS:
            use=common.budget(test,count)
            if count==29:
                np.testing.assert_array_equal(use,test.top29)
            report.append(dict(model=group,policy="same_per_crop_quota",rule=count,**common.summarize(test,use)))
            episodes[group,"same_per_crop_quota",count]=timing(test,use)
    summary=pd.DataFrame(report)
    summary.to_csv(OUT/"fixed_warning_burden_sensitivity.csv",index=False,encoding="utf-8-sig")
    rows=[]
    for (family,policy,rule),new in episodes.items():
        if family=="base":
            continue
        existing=episodes["base",policy,rule]
        prior=existing.index.intersection(new.index)
        rows.append(dict(model=family,policy=policy,rule=rule,retained=len(prior),
                         added=len(new.index.difference(existing.index)),lost=len(existing.index.difference(new.index)),
                         first_earlier=int((new.loc[prior]<existing.loc[prior]).sum()),
                         first_later=int((new.loc[prior]>existing.loc[prior]).sum())))
    pd.DataFrame(rows).to_csv(OUT/"warning_burden_episode_sensitivity.csv",index=False,encoding="utf-8-sig")
    print(f"Cross-checked {len(report)} prescribed comparisons around the existing cutoff and matched warning count.",flush=True)


if __name__=="__main__":
    main()

