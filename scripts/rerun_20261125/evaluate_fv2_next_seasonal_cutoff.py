"""Season-dependent negative score percentiles learned without future labels."""

from itertools import product
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import evaluate_fv2_next_distribution_rank as common
from evaluate_fv2_next_blend_corrections import PRIMARY
from evaluate_fv2_next_logit_path_mixture import SOURCE, annual as np_annual, probabilities


OUT=common.ROOT/"model_results/fv2_next_seasonal_cutoff"
EARLY=common.ROOT/"model_results/fv2_next_np_early_history/early_pair_scores.csv.gz"
LATE=common.ROOT/"model_results/fv2_next_np_logit_policy/historical_predictions_2021_2024.csv.gz"
KEYS=common.KEYS
DATE=common.DATE
IDENTITY=KEYS+["spike_label","run_id"]
WIDTHS=(21.,35.,60.,90.)
MIXES=(.25,.50,.75)
FIXED=(0.,0.)


def date_index(frame):
    # A shared leap calendar preserves month and day in non-leap years.
    continuous=pd.to_datetime("2000"+frame[DATE].dt.strftime("%m%d"),format="%Y%m%d")
    return continuous.dt.day_of_year.to_numpy(float)


def policy(prior, sample, field, options):
    width, strength=options
    frozen=sample[IDENTITY].copy()
    if options==FIXED:
        frozen["score"]=sample[field]
        limits=common.cuts(prior.assign(score=prior[field]))
        frozen["cutoff"]=frozen.item.map(limits)
        frozen["alert"]=frozen.score.gt(frozen.cutoff)
        frozen["top29"]=common.budget(frozen,29)
        return frozen
    ranks=np.empty(len(sample))
    threshold=np.empty(len(sample))
    active=np.zeros(len(sample),bool)
    for crop, idx in sample.groupby("item").indices.items():
        now=sample.iloc[idx]
        past=prior.loc[prior.item.eq(crop)&prior.spike_label.eq(0)].sort_values(field)
        assert len(past)>100 and past.resolved_at.max()<sample[DATE].min()
        phases=date_index(now)[:,None]-date_index(past)
        circular=np.minimum(np.abs(phases),366-np.abs(phases))
        local=np.exp(-.5*(circular/width)**2)
        weights=(1-strength)/len(past)+strength*local/local.sum(axis=1,keepdims=True)
        assert np.allclose(weights.sum(axis=1),1.)
        raw=now[field].to_numpy(float)
        negatives=past[field].to_numpy(float)
        cuts=(weights.cumsum(axis=1)<.90-1e-10).sum(axis=1)
        active[idx]=raw>negatives[cuts]
        threshold[idx]=negatives[cuts]
        ranks[idx]=(weights*((raw[:,None]>negatives)+.5*(raw[:,None]==negatives))).sum(axis=1)
    frozen["score"]=ranks
    frozen["cutoff_raw"]=threshold
    frozen["alert"]=active
    frozen["top29"]=common.budget(frozen,29)
    return frozen


def with_scores(raw):
    base=raw[IDENTITY].sort_values(KEYS,ignore_index=True)
    aligned=raw.sort_values(KEYS,ignore_index=True)
    for name,spec in PRIMARY.items():
        base[name]=probabilities(aligned,*spec)
    return base


def name(opts,source):
    return f"{source}__w{int(opts[0]):02d}__mix{int(opts[1]*100):03d}"


@threadpool_limits.wrap(limits=2)
def main():
    OUT.mkdir(exist_ok=True)
    dataset=common.DATA
    digest=json.loads((dataset/"manifest.json").read_text(encoding="utf-8"))["sha256"]
    early=pd.read_csv(EARLY,parse_dates=KEYS[1:]).query("seed==20261204")
    late=pd.read_csv(LATE,parse_dates=KEYS[1:])
    history=pd.concat([early,late.loc[late[DATE].dt.year.gt(2021)],np_annual()],ignore_index=True)
    assert not history.duplicated(KEYS).any()
    annual={year:with_scores(period) for year,period in history.groupby(history[DATE].dt.year)}
    config={
        "panel_sha256":digest,"policies":{"cyclic_gaussian_width_days":WIDTHS,"local_mixture_share":MIXES},
        "score_model":"20261204 initial seed and two previously locked mixtures, all fitted before each year",
        "cutoff":"static or circular distance by date computed on preceding year's negatives only (2025 for 2026)",
        "selection":"2025 F1 with FP <= static 2025 retrospective prediction; or highest 2025 equal budget TP",
        "test":"frozen 2026, exact +7 days and >=20 percent. Terminal evaluation already inspected.",
        "context":"2018-2024 replay is supportive and does not choose 2026 method.",
    }
    (OUT/"protocol.json").write_text(json.dumps(config,indent=2),encoding="utf-8")
    options=(FIXED,*product(WIDTHS,MIXES))
    board=[]
    for source,opts in product(PRIMARY,options):
        p=policy(annual[2024],annual[2025],source,opts)
        fixed=common.summarize(p,p.top29.to_numpy())
        result=common.summarize(p,p.alert.to_numpy())
        board.append(dict(source=source,candidate=name(opts,source),width=opts[0],weight=opts[1],
                          top29_tp=fixed["tp"],top29_detected=fixed["detected"],**result))
    sweep=pd.DataFrame(board)
    sweep.to_csv(OUT/"screen_2025.csv",index=False)
    decisions={}
    for source,rows in sweep.groupby("source"):
        static=rows.loc[rows.weight.eq(0)].iloc[0]
        for ls,q,p in (("control",rows.loc[rows.weight.eq(0)],"f1"),
                       ("operating",rows.loc[rows.fp.le(static.fp)],"f1"),("equal116",rows,"top29_tp")):
            best=q.sort_values([p,"fp","candidate"],ascending=[False,True,True]).iloc[0]
            if best.candidate not in decisions:
                decisions[best.candidate]=(source,(best.width,best.weight),[])
            decisions[best.candidate][2].append(ls)
    (OUT/"selection_2025.json").write_text(json.dumps(decisions,indent=2),encoding="utf-8")
    annual[2026]=with_scores(pd.read_csv(SOURCE/"test_scores.csv",parse_dates=KEYS[1:]))
    diagnostics=[]
    for candidate, (source,opts,roles) in decisions.items():
        for year in range(2018,2027):
            p=policy(annual[year-1],annual[year],source,opts)
            for label,flags in [("alert",p.alert),("top29",p.top29)]:
                diagnostics.append(dict(year=year,source=source,candidate=candidate,policy=label,
                                        **common.summarize(p,flags.to_numpy())))
            if year==2026:
                p.to_csv(OUT/f"test_{candidate}.csv",index=False,encoding="utf-8-sig")
    history_summary=pd.DataFrame(diagnostics)
    history_summary.to_csv(OUT/"annual_metrics.csv",index=False,encoding="utf-8-sig")
    history_summary.loc[history_summary.year.eq(2026)].to_csv(OUT/"test_metrics.csv",index=False,encoding="utf-8-sig")
    print(f"{len(board)} validation variants; {len(decisions)} frozen test comparisons",flush=True)


if __name__=="__main__":
    main()

