"""Stress-test the locked 16-voter guard against alternate panels from existing fitted seeds."""

from itertools import chain
import json

import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.stats import hypergeom
from threadpoolctl import threadpool_limits

import evaluate_fv2_next_distribution_rank as common
from evaluate_fv2_next_guarded_alert_reduction import BASE
from evaluate_fv2_next_logit_path_mixture import SOURCE, annual as np_annual
from evaluate_fv2_next_np_seed_pool import SEEDS, read_scores


OUT=common.ROOT/"model_results/fv2_next_np_guard_panel_sensitivity"
DATE=common.DATE
KEYS=common.KEYS
CAP=.15
KEEP_MAX=1
SIZE=16
DRAWS=512


def candidates(prior,query,prior_votes,test_votes):
    alarm=common.cuts(prior.assign(score=prior[BASE]))
    margin=logit(query[BASE].clip(.0001,.9999))-logit(query.item.map(alarm).clip(.0001,.9999))
    active=(margin>0).to_numpy()
    certain=query.loc[active].copy()
    first=certain.loc[certain.spike_label.eq(1)].groupby(["item","run_id"])[DATE].min()
    pick=active & margin.le(CAP).to_numpy()
    alert=query.loc[pick].copy()
    vote=np.empty((len(query),len(SEEDS)),bool)
    for crop, idx in query.groupby("item").indices.items():
        past_idx=prior.item.eq(crop)&prior.spike_label.eq(0)
        earlier=prior_votes[past_idx]
        cut=np.sort(earlier,axis=0)[::-1][int(.10*len(earlier))]
        vote[idx]=test_votes[idx]>cut
    earliest=alert[["item","run_id",DATE]].merge(first.rename("initial"),left_on=["item","run_id"],right_index=True,how="left")
    alert["earliest_alert_row"]=earliest[DATE].eq(earliest.initial)
    return alert,vote[pick],certain


def analyze(split,part,votes,original,subsets):
    remove=votes[:,subsets].sum(axis=2)<=KEEP_MAX
    y=part.spike_label.to_numpy(bool)
    first=part.earliest_alert_row.to_numpy(bool)
    tpsum=int(original.spike_label.sum())
    fpsum=len(original)-tpsum
    result=[]
    for i,col in enumerate(remove.T):
        positive=int((col&y).sum())
        negative=int((col&~y).sum())
        earlies=int((col&first).sum())
        after=original.loc[~pd.MultiIndex.from_frame(original[KEYS]).isin(pd.MultiIndex.from_frame(part.loc[col,KEYS]))]
        episode_ct=len(after.loc[after.spike_label.eq(1),["item","run_id"]].drop_duplicates())
        result.append(dict(split=split,draw=i,tp=tpsum-positive,fp=fpsum-negative,lost_tp=positive,removed_fp=negative,
                           first_dates_removed=earlies,detected_episodes=episode_ct))
    # Exact marginal probability over uniform subsets of these 40 fitted models.
    probs=hypergeom.cdf(KEEP_MAX,len(SEEDS),votes.sum(axis=1),SIZE)
    diagnosis=part[KEYS+["spike_label","earliest_alert_row"]].assign(
        fraction_voting=votes.mean(axis=1),chance_removed_existing_pool=probs)
    summary=dict(split=split,eligible_margin_rows=len(part),eligible_true=int(y.sum()),
                 expected_lost_tp=float(probs[y].sum()),expected_removed_fp=float(probs[~y].sum()),
                 expected_first_dates_removed=float(probs[first].sum()))
    return result,diagnosis,summary


@threadpool_limits.wrap(limits=2)
def main():
    OUT.mkdir(exist_ok=True)
    recipe={
        "voter_seed_pool":SEEDS,"method":"no_penalty","sample_size":SIZE,
        "fixed_rule":"baseline logit at most .15 above its 2025 cutoff and <=1 yes vote",
        "test_rule":"no reselection; predetermined two seed panels plus random draws from existing seed fits",
        "seed_panel_rng":143885,"random_draws":DRAWS,
        "conclusion_scope":"panel resampling uses the same fitted forecasts with overlapping seed panels and dates",
    }
    (OUT/"protocol.json").write_text(json.dumps(recipe,indent=2),encoding="utf-8")
    v,a=read_scores(SEEDS,"validation",("no_penalty",))
    t,b=read_scores(SEEDS,"test",("no_penalty",))
    v=v.merge(np_annual()[KEYS+[BASE]],on=KEYS,how="left",validate="one_to_one")
    locked=pd.read_csv(SOURCE/"test_scores.csv",parse_dates=KEYS[1:])
    t=t.merge(locked[KEYS+[BASE]],on=KEYS,how="left",validate="one_to_one")
    random=np.random.default_rng(143885)
    subsets=np.stack([np.arange(16),np.arange(16,32),*[random.choice(len(SEEDS),SIZE,replace=False) for _ in range(DRAWS)]])
    rng_map=pd.DataFrame({"draw":np.arange(len(subsets)),"seed_members":[",".join(str(SEEDS[j]) for j in row) for row in subsets]})
    rng_map.to_csv(OUT/"seed_panels.csv",index=False)
    diagnostic=[]; case=[]; expected=[]
    quarters=[]
    for begin,end in zip(common.FOLDS[1:-1],common.FOLDS[2:],strict=True):
        prev=np.flatnonzero(v.resolved_at.lt(begin))
        current=np.flatnonzero(v[DATE].ge(begin)&v[DATE].lt(end))
        quarters.append(candidates(v.iloc[prev],v.iloc[current],a["no_penalty"][prev],a["no_penalty"][current]))
    fitted=candidates(v,t,a["no_penalty"],b["no_penalty"])
    experiments={"2025_Q2_Q4":(pd.concat([x[0] for x in quarters]),np.concatenate([x[1] for x in quarters]),
                               pd.concat([x[2] for x in quarters])),
                 "2026_test":fitted}
    for split,args in experiments.items():
        results,changes,expectation=analyze(split,*args,subsets)
        diagnostic.append(changes.assign(split=split))
        expected.append(expectation)
        case.extend(results)
    frame=pd.DataFrame(case)
    frame.to_csv(OUT/"per_panel_metrics.csv",index=False,encoding="utf-8-sig")
    pd.concat(diagnostic,ignore_index=True).to_csv(OUT/"alert_eligibility.csv",index=False,encoding="utf-8-sig")
    rows=[]
    for k,f in frame.loc[frame.draw.ge(2)].groupby("split"):
        rows.append(dict(split=k,panels=len(f),all_true_dates_retained=int(f.lost_tp.eq(0).sum()),
                         no_first_date_removed=int(f.first_dates_removed.eq(0).sum()),
                         removes_fp_and_retains_tp=int((f.lost_tp.eq(0)&f.removed_fp.gt(0)).sum()),
                         excluded_fp_median=f.removed_fp.median(),excluded_fp_min=f.removed_fp.min(),excluded_fp_max=f.removed_fp.max(),
                         excluded_tp_max=f.lost_tp.max()))
    pd.DataFrame(rows).to_csv(OUT/"sensitivity_summary.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(expected).to_csv(OUT/"exact_row_marginal_expectations.csv",index=False,encoding="utf-8-sig")
    print(pd.DataFrame(rows).to_string(index=False),flush=True)


if __name__=="__main__":
    main()

