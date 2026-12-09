"""Replay two fixed NeuralProphet score corrections across earlier trade years."""

import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import evaluate_fv2_next_distribution_rank as common
from evaluate_fv2_next_blend_corrections import assemble, decisions, episodes, score
from evaluate_fv2_next_logit_path_mixture import SOURCE, annual as np_annual
from audit_fv2_followup_comparable import IDENTITY, KEY as KEYS, ROOT


OUT=ROOT/"model_results/fv2_next_blend_history"
EARLY=ROOT/"model_results/fv2_next_np_early_history/early_pair_scores.csv.gz"
LATE=ROOT/"model_results/fv2_next_np_logit_policy/historical_predictions_2021_2024.csv.gz"
CHOICES=(
    ("np_base","hurdle","downweight_only",.08),
    ("np_ridge","forest","raw_logits",.16),
)
DATES=KEYS[1:]


def as_of(panel,columns,table,year):
    stamp=pd.Timestamp(year=year,month=1,day=1)
    selected=table.loc[table[KEYS[1]].dt.year.eq(year)]
    query=selected[IDENTITY].merge(panel.drop(columns="spike_label"),on=KEYS,how="left",validate="one_to_one")
    assert query.origin_price.notna().all()
    return assemble(panel,columns,query,selected,stamp)


def earliest(frame, alarms):
    field=KEYS[1]
    return frame.loc[frame.spike_label.eq(1)&alarms].groupby(["item","run_id"])[field].min()


@threadpool_limits.wrap(limits=2)
def main():
    OUT.mkdir(exist_ok=True)
    panel,columns,digest=common.input_panel()
    early=pd.read_csv(EARLY,parse_dates=DATES,float_precision="round_trip")
    late=pd.read_csv(LATE,parse_dates=DATES,float_precision="round_trip")
    left=np_annual()
    right=pd.read_csv(SOURCE/"test_scores.csv",parse_dates=DATES,float_precision="round_trip")
    protocol=dict(
        panel_sha256=digest,
        frozen_policy=[list(style) for style in CHOICES],
        prior_year_cutoffs=True,
        years=[2018,2019,2020,2021,2022,2023,2024,2025,2026],
        note="2025 is selection year and 2026 was previously inspected; annual replay does not rank or adjust candidates",
        seeds=[20261204,18301],
    )
    (OUT/"protocol.json").write_text(json.dumps(protocol,indent=2),encoding="utf-8")
    cases=pd.concat([early.loc[early.seed.eq(20261204)],
                     late.loc[late[KEYS[1]].dt.year.gt(2021)],left,right],ignore_index=True)
    stages={20261204:cases,18301:early.loc[early.seed.eq(18301)]}
    results, changes=[],[]
    annual_cache={}
    for seed,store in stages.items():
        routine={}
        for year in sorted(store[KEYS[1]].dt.year.unique()):
            if year not in annual_cache:
                routine[year]=as_of(panel,columns,store,year)
                annual_cache[year]=routine[year].drop(columns=["np_base","np_odds","np_ridge"])
            else:
                from evaluate_fv2_next_blend_corrections import PRIMARY
                from evaluate_fv2_next_logit_path_mixture import probabilities
                original=store.loc[store[KEYS[1]].dt.year.eq(year)].sort_values(KEYS,ignore_index=True)
                current=annual_cache[year].copy()
                pd.testing.assert_frame_equal(original[IDENTITY],current[IDENTITY],check_dtype=False)
                for key, recipe in PRIMARY.items():
                    current[key]=probabilities(original,*recipe)
                routine[year]=current
        for year, test in routine.items():
            if year-1 not in routine:
                continue
            prior=routine[year-1]
            for setting in CHOICES:
                current,active=decisions(test,prior,setting)
                control,baseline=decisions(test,prior,(setting[0],"alone","control",0.))
                test_pair=(("preceding_year",active,baseline),("fixed116",common.budget(current,29),common.budget(control,29)))
                name="__".join((setting[0],setting[1],setting[2],str(setting[3])))
                for policy, yes, before in test_pair:
                    ref=earliest(control,before)
                    new=earliest(current,yes)
                    pair=ref.index.intersection(new.index)
                    changes.append(dict(seed=seed,year=year,policy=policy,name=name,retained=len(pair),
                                        new=len(new.index.difference(ref.index)),lost=len(ref.index.difference(new.index)),
                                        earlier=int((new.loc[pair]<ref.loc[pair]).sum()),
                                        later=int((new.loc[pair]>ref.loc[pair]).sum())))
                    for arm, f, a in (("reference",control,before),("correction",current,yes)):
                        results.append(dict(seed=seed,year=year,policy=policy,name=name,arm=arm,**common.summarize(f,a)))
            print(f"forecast corrections seed {seed}, year {year}",flush=True)
    ledger=pd.DataFrame(results)
    ledger.to_csv(OUT/"annual_metrics.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(changes).to_csv(OUT/"paired_episodes.csv",index=False,encoding="utf-8-sig")
    group=ledger.loc[ledger.year.lt(2025)].groupby(["seed","policy","name","arm"])[["tp","fp","n","positives","detected"]].sum()
    group["f1"]=2*group.tp/(group.tp+group.fp+group.positives)
    group.to_csv(OUT/"summarized_historical.csv",encoding="utf-8-sig")


if __name__=="__main__":
    main()
