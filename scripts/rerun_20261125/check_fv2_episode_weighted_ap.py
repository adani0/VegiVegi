"""Check whether rankings are dominated by long runs of repeated spike labels."""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from audit_fv2_followup_comparable import KEY, ROOT, keys, read


RESULT=ROOT/"model_results"
OUT=RESULT/"fv2_midnight_report"
MIX=RESULT/"fv2_next_logit_path_mixture"
SCORES={
    "base":MIX/"test_seed_first__all__bce_control.csv",
    "penalties_7":MIX/"test_seed_first__all__odds_mean.csv",
    "penalties_3":MIX/"test_seed_first__higher__raw_mean.csv",
    "last15":RESULT/"fv2_next_np_epoch_average/test_ridge_02__initial__weight_last15.csv",
    "crop_validation_F1":RESULT/"fv2_next_np_crop_assignment/test_F1.csv",
    "crop_validation_AP":RESULT/"fv2_next_np_crop_assignment/test_AP.csv",
}


def metrics(data):
    is_spike=data.spike_label.eq(1).to_numpy()
    members=data.groupby(["item","run_id"]).spike_label.transform("size")
    w=np.where(is_spike,1./members,1.)
    count=data.loc[is_spike,["item","run_id"]].drop_duplicates().shape[0]
    assert np.isclose(w[is_spike].sum(),count)
    return {
        "daily_ap":average_precision_score(is_spike,data.score),
        "equal_episode_weight_daily_ap":average_precision_score(is_spike,data.score,sample_weight=w),
        "equal_episode_weight_positive_rate":float(w[is_spike].sum()/w.sum()),
    }


def main():
    base=keys(read(SCORES["base"]))
    report=[]
    for m,path in SCORES.items():
        frame=read(path)
        pd.testing.assert_frame_equal(keys(frame),base,check_dtype=False)
        for item,subset in [("전체",frame),*frame.groupby("item",sort=True)]:
            report.append(dict(candidate=m,item=item,**metrics(subset)))
    pd.DataFrame(report).to_csv(OUT/"episode_weighted_daily_ap.csv",index=False,encoding="utf-8-sig")
    print(pd.DataFrame(report).loc[lambda f:f.item.eq("전체")].round(5).to_string(index=False),flush=True)


if __name__=="__main__":
    main()

