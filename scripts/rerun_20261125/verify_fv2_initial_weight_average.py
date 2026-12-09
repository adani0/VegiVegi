"""Independently refit the fixed initial-seed weight-average test candidate."""

from hashlib import sha256
import json

from neuralprophet import set_log_level
import numpy as np
import pandas as pd
from pytorch_lightning import callbacks as pl_callbacks
from threadpoolctl import threadpool_limits
import torch

from build_exact7_price_diff_panel import load_diff_panel
from evaluate_exact7_distribution import cohorts
from evaluate_fv2_neuralprophet_fit_protocol import DATE, KEYS, ROOT, model_rows
from evaluate_fv2_next_np_epoch_average import score_path
from audit_fv2_followup_comparable import IDENTITY, read
import evaluate_fv2_next_distribution_rank as common


REPORT=ROOT/"model_results/fv2_midnight_report"
SOURCE=ROOT/"model_results/fv2_next_np_epoch_average"
ID=20261204
CHAMPION="ridge_02__initial__weight_last15"


@threadpool_limits.wrap(limits=2)
def main():
    torch.set_num_threads(2)
    set_log_level("ERROR")
    if not hasattr(pl_callbacks,"ProgressBarBase"):
        pl_callbacks.ProgressBarBase=pl_callbacks.ProgressBar
    panel,info=load_diff_panel()
    known,rows=model_rows(panel,cohorts())
    outputs={}
    lineage=[]
    for split,cut in [("validation",pd.Timestamp("2025-01-01")),("test",pd.Timestamp("2026-01-01"))]:
        first=rows.loc[rows.split.eq(split)].sort_values(KEYS,ignore_index=True)
        estimates=[]
        for item,held in first.groupby("item",sort=True):
            use=known.loc[known.item.eq(item)&known.resolved_at.lt(cut)]
            archive=SOURCE/"scores/ridge_02"/f"{cut:%Y%m%d}"/f"{item}_{ID}.csv"
            saved=read(archive)
            pd.testing.assert_frame_equal(saved[KEYS],held[KEYS].reset_index(drop=True))
            fresh=score_path(use,held,ID,"ridge_02")
            np.testing.assert_allclose(fresh["weight_last15"],saved.weight_last15,rtol=0.,atol=1e-9)
            estimates.append(held[IDENTITY].assign(score=fresh["weight_last15"]))
            lineage.append(dict(split=split,item=item,archived_sha256=sha256(archive.read_bytes()).hexdigest(),
                                train_rows=len(use),score_rows=len(held),
                                maximum_difference=float(np.max(np.abs(fresh["weight_last15"]-saved.weight_last15)))))
        outputs[split]=pd.concat(estimates,ignore_index=True).sort_values(KEYS,ignore_index=True)
    ref=outputs["validation"]
    fresh=outputs["test"]
    old=read(SOURCE/f"test_{CHAMPION}.csv").sort_values(KEYS,ignore_index=True)
    pd.testing.assert_frame_equal(old[IDENTITY],fresh[IDENTITY],check_dtype=False)
    np.testing.assert_allclose(old.score,fresh.score,atol=1e-9,rtol=0.)
    alert=fresh.score.gt(fresh.item.map(common.cuts(ref))).to_numpy()
    quota=common.budget(fresh,29)
    np.testing.assert_array_equal(alert,old.alert)
    np.testing.assert_array_equal(quota,old.top29)
    report={"panel_sha256":info["sha256"],"metrics":common.summarize(fresh,alert),
            "score_lineage":lineage,"same_fixed_cutoff_alerts":True,"same_116_ranking_alerts":True}
    (REPORT/"initial_weight_average_reproduction.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"Repeated initial-seed training and confirmed all {len(old)} warning scores and decisions.",flush=True)


if __name__=="__main__":
    main()

