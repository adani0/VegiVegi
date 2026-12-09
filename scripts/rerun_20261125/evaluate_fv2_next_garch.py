"""Forecast exact seven-calendar-day return tails with causal conditional volatility."""

from itertools import product
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import lfilter
from scipy.special import softmax
from scipy.stats import norm, t
from threadpoolctl import threadpool_limits

import evaluate_fv2_next_distribution_rank as common
from evaluate_fv2_next_distribution_rank import DATA, DATE, FOLDS, KEYS, PRICE, ROOT


OUT=ROOT/"model_results/fv2_next_garch"
MEANS=("random_walk","ar1","ar1_week")
POLICIES=("mean_only","fixed_normal","ewma_normal","garch_normal","garch_student5","garch_empirical")
IDENTITY=KEYS+["spike_label","run_id"]


def harmonic(index):
    day=index.day_of_week.to_numpy()
    scale=2*np.pi/7
    return np.column_stack([np.sin(day*scale),np.cos(day*scale),np.sin(2*day*scale),np.cos(2*day*scale)])


def mean_estimate(days, returns, fit_mask, family):
    lag=pd.Series(returns).shift(1).fillna(0).to_numpy()
    shape=harmonic(days)
    if family=="random_walk":
        beta=np.zeros(2+shape.shape[1])
    else:
        x=np.column_stack([np.ones(len(days)),lag,shape])
        if family=="ar1":
            x=x[:,:2]
        train=x[fit_mask]
        y=returns[fit_mask]
        reg=np.diag(np.r_[.01, np.full(train.shape[1]-1,1.)])
        fitted=np.linalg.solve(train.T@train+reg,train.T@y)
        fitted[1]=np.clip(fitted[1],-.85,.85)
        beta=np.r_[fitted,np.zeros(2+shape.shape[1]-len(fitted))]
    mean=beta[0]+beta[1]*lag+shape@beta[2:]
    return beta,returns-mean


def garch_scale(history, squared, use_student):
    variance=max(float(np.mean(history**2)),1e-6)
    previous=np.r_[variance,squared[:-1]]

    def construct(theta, energy):
        a,b,c=softmax(np.r_[theta[:2],0.])
        phi=.995*a
        persistence=.995*b
        unconditional=variance*np.exp(theta[2])
        baseline=(1-phi-persistence)*unconditional
        values=lfilter([1.],[1.,-persistence],baseline+phi*energy,zi=[persistence*unconditional])[0]
        return values.clip(1e-8),phi,persistence,unconditional

    train_prev=previous[:len(history)]
    if use_student:
        def objective(theta):
            v,_,_,_=construct(theta,train_prev)
            return np.mean(.5*np.log(v)+3*np.log1p(history**2/(3*v)))
    else:
        def objective(theta):
            v,_,_,_=construct(theta,train_prev)
            return np.mean(.5*(np.log(v)+history**2/v))
    found=minimize(objective,np.array([-2.,2.,0.]),bounds=[(-9.,9.),(-9.,9.),(-2.,2.)],
                   method="L-BFGS-B",options={"maxiter":300})
    assert np.isfinite(found.fun)
    vol,phi,pers,unc=construct(found.x,previous)
    next_time=(1-phi-pers)*unc+phi*squared+pers*vol
    return next_time,phi+pers,unc,found.success


def conditional_paths(days, returns, family, cutoff):
    fit_window=(days<cutoff) & (np.arange(len(days))>=14)
    assert fit_window.sum()>500
    count=int((days<cutoff).sum())
    beta,residual=mean_estimate(days,returns,fit_window,family)
    energy=residual**2
    # GARCH autoregression uses the complete chronological prefix of residuals.
    history=residual[:count].copy()
    variance=float(np.var(history[14:]))
    g_normal,an,un,okn=garch_scale(history,energy,use_student=False)
    g_student,at,ut,okt=garch_scale(history,energy,use_student=True)
    step_mean=returns.copy()
    local=np.zeros(len(days))
    # Future calendar harmonics are deterministic; future residual expectations are zero.
    for advance in range(1,8):
        new_dates=days+pd.Timedelta(days=advance)
        step_mean=beta[0]+beta[1]*step_mean+harmonic(new_dates)@beta[2:]
        local+=step_mean
    responsiveness=np.cumsum(beta[1]**np.arange(7))[::-1]**2
    ewma=pd.Series(energy).ewm(alpha=.06,adjust=False).mean().to_numpy()
    fixed=np.full(len(days),max(variance,1e-6)*responsiveness.sum())
    current_ewma=np.maximum(1e-6,ewma)*responsiveness.sum()
    dynamic={}
    for name,start,persist,stationary in (("gn",g_normal,an,un),("gt",g_student,at,ut)):
        horizon_variances=np.stack([stationary+persist**step*(start-stationary) for step in range(7)],axis=1)
        dynamic[name]=horizon_variances@responsiveness
    report=dict(normal_converged=okn,student_converged=okt,normal_persistence=an,student_persistence=at,
                long_variance=variance,mean_ar1=beta[1])
    return local,fixed,current_ewma,dynamic,report


def model_scores(panel_quotes,query,cutoff,return_mean,scale_family):
    results=[]; audit=[]
    for crop, target in query.groupby("item",sort=True):
        prices=panel_quotes[crop]
        assert target[DATE].min()>=cutoff
        history=prices.loc[:target[DATE].max()]
        grid=pd.date_range(history.index.min(),history.index.max())
        series=np.log(history.reindex(grid).ffill().to_numpy())
        daily=np.r_[0.,np.diff(series)]
        mean,fixed,ewma,dynamic,notes=conditional_paths(grid,daily,return_mean,cutoff)
        chosen=dict(item=crop,cutoff=cutoff,mean=return_mean,variance=scale_family,**notes)
        audit.append(chosen)
        proof=np.log1p(.2)
        idx=grid.get_indexer(target[DATE])
        assert (idx>=0).all()
        if scale_family=="mean_only":
            score=mean[idx]
        elif scale_family=="garch_empirical":
            known=pd.DataFrame({"date":prices.index,"future":prices.index+pd.Timedelta(days=7)})
            known=known.loc[known.future.lt(cutoff)]
            px=prices.reindex(known.date).to_numpy()
            py=prices.reindex(known.future).to_numpy()
            r=np.log(py/px)
            valid=np.isfinite(r)
            location=grid.get_indexer(known.loc[valid,"date"])
            var=dynamic["gt"]
            z=(r[valid]-mean[location])/np.sqrt(var[location].clip(1e-6))
            goal=(proof-mean[idx])/np.sqrt(var[idx].clip(1e-6))
            score=(len(z)-np.searchsorted(np.sort(z),goal,side="left")+.5)/(len(z)+1.)
        else:
            var={"fixed_normal":fixed,"ewma_normal":ewma,"garch_normal":dynamic["gn"],
                 "garch_student5":dynamic["gt"]}[scale_family]
            z=(proof-mean[idx])/np.sqrt(var[idx].clip(1e-6))
            score=t.sf(z*np.sqrt(5/3),5) if scale_family=="garch_student5" else norm.sf(z)
        assert np.isfinite(score).all()
        results.append(target[IDENTITY].assign(score=score))
    return pd.concat(results,ignore_index=True),audit


@threadpool_limits.wrap(limits=2)
def main():
    OUT.mkdir(exist_ok=True)
    common.OUT=OUT
    panel,_,sha=common.input_panel()
    manifest=json.loads((DATA/"manifest.json").read_text(encoding="utf-8"))
    history=pd.read_csv(DATA/manifest["panel"],usecols=KEYS[:2]+[PRICE],parse_dates=[DATE])
    prices={crop:p.sort_values(DATE).set_index(DATE)[PRICE] for crop,p in history.groupby("item")}
    record=dict(
        panel_sha256=sha,target="same exact 7 calendar day and +20 percent",
        means=MEANS,tail_methods=POLICIES,
        x="calendar log-price carries previously observed quote until next trading date; actual target stays fixed",
        variance="prior-only EWMA or GARCH(1,1) updates per daily return, conditional innovations Gaussian or Student5",
        auxiliary_CDF="past exact 7-day standardized residuals (all outcomes resolved before training cutoff)",
        selection="quarter 2025 pooled AP and same-budget hits; final cutoff is own annual 2025 negatives",
        source="https://doi.org/10.1016/0304-4076(86)90063-1",
    )
    (OUT/"protocol.json").write_text(json.dumps(record,indent=2),encoding="utf-8")
    v=common.held("validation",panel)
    reports=[]; fits=[]
    for mean,score in product(MEANS,POLICIES):
        scans=[]
        for a,b in zip(FOLDS[:-1],FOLDS[1:],strict=True):
            current,checks=model_scores(prices,v.loc[v[DATE].ge(a)&v[DATE].lt(b)],a,mean,score)
            scans.append(current)
            fits.extend(dict(stage="validation",**entry) for entry in checks)
        details,_=common.screen(scans)
        reports.append(dict(mean=mean,variant=score,**details))
        pd.DataFrame(reports).to_csv(OUT/"screen_2025.csv",index=False)
    board=pd.DataFrame(reports)
    locked={}
    for family,a in board.groupby("mean"):
        for tag,metric,subset in [("control","quarter_mean_ap",a.loc[a.variant.eq("fixed_normal")]),
                                  ("AP","quarter_mean_ap",a),("budget","quarter_budget_tp",a),
                                  ("F1","forward_cut_f1",a)]:
            found=subset.sort_values([metric,"variant"],ascending=[False,True]).iloc[0]
            locked.setdefault((family,found.variant),[]).append(tag)
    (OUT/"selection_2025.json").write_text(json.dumps({"__".join(k):p for k,p in locked.items()},indent=2),encoding="utf-8")
    test=common.held("test",panel)
    rows,limits=[],{}
    for m,s in locked:
        v0,_=model_scores(prices,v,FOLDS[0],m,s)
        target,proof=model_scores(prices,test,FOLDS[-1],m,s)
        name=f"{m}__{s}"
        summary,limits[name]=common.evaluate(name,v0,target)
        rows.extend(summary)
        fits.extend(dict(stage="test",**entry) for entry in proof)
    pd.DataFrame(rows).to_csv(OUT/"test_metrics.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(fits).to_csv(OUT/"fitted_parameters.csv",index=False,encoding="utf-8-sig")
    (OUT/"thresholds_2025.json").write_text(json.dumps(limits,ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"{len(board)} validation procedures; {len(locked)} frozen comparisons.",flush=True)


if __name__=="__main__":
    main()

