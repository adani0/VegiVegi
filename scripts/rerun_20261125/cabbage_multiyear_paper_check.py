"""Quarterly expanding-window cabbage experiments with prior-year alert calibration."""
import argparse
from pathlib import Path
import json

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import torch

import compare_cabbage_kma_weather as kma
from compare_cabbage_kma_weather import base, fno, lgb, DATE, KEYS
from core import writejson, sha
from evaluate_window_external_fno_qwen import model_cuts


SIMPLE = ['ret1','ret7','required_from_high','month_sin','month_cos','dow_sin','dow_cos']
MODELS = ['simple_lr','fno_market','fno_weather','lightgbm_market','lightgbm_weather']
ARCHIVE = kma.ROOT/'model_results/cabbage_exact7_history_weather_v02_kma_verified'


def block_interval(scores, a, b, repetitions=1999):
    """Bootstrap paired 14-calendar-day blocks within years and equally weight year AP."""
    rng = np.random.default_rng(61)
    estimates = []
    observed = []
    for _, group in scores.groupby(scores[DATE].dt.year):
        y = group.spike_label.to_numpy()
        left, right = (group[m].to_numpy() for m in (a,b))
        block_ids = (group[DATE]-group[DATE].min()).dt.days.to_numpy()//14
        blocks = [np.flatnonzero(block_ids==i) for i in np.unique(block_ids)]
        def delta(ix):
            return average_precision_score(y[ix],right[ix])-average_precision_score(y[ix],left[ix])
        observed.append(delta(np.arange(len(y))))
        draws = []
        while len(draws)<repetitions:
            ix=np.concatenate([blocks[i] for i in rng.integers(len(blocks),size=len(blocks))])
            if np.unique(y[ix]).size==2:
                draws.append(delta(ix))
        estimates.append(draws)
    lower,upper=np.quantile(np.mean(estimates,axis=0),[.025,.975])
    return dict(before=a,after=b,mean_year_delta=np.mean(observed),low=lower,high=upper)


@threadpool_limits.wrap(limits=2)
def run(out):
    torch.set_num_threads(3)
    eligible, _, variants, fields=kma.prepare(kma.KMA,kma.BASE)
    matrix, weather_cols=variants['long_kma']
    del variants
    market_matrix=matrix[:,:,:-len(fields)]
    out.mkdir(parents=True,exist_ok=False)
    writejson(out/'protocol.json',dict(data=sha(fno.SOURCE),weather=sha(kma.KMA/'manifest.json'),
        outcomes=sha(base.OFFICIAL),years=[2022,2023,2024,2025,2026],start_calibration=2021,
        models=MODELS,simple_inputs=SIMPLE,weather_inputs=fields,primary='within-FNO incremental KMA',
        rule='Previous calendar year out-of-time negative scores, only labels known before Jan 1, FPR <= 10%',
        outcome='Actual 7 calendar day return >=20%',statistics='annual AP, episode detections, TP and FP; paired block bootstrap'))
    predicted, fit_log=[],[]
    for start in pd.date_range('2021-01-01','2026-10-01',freq='QS'):
        fit=eligible[eligible.resolved_at.lt(start)]
        query=eligible[eligible[DATE].ge(start)&eligible[DATE].lt(start+pd.DateOffset(months=3))]
        assert fit.resolved_at.max()<query[DATE].min() and len(query)>0
        result=query[KEYS+['spike_label','resolved_at','run_id']].copy()
        linear=make_pipeline(SimpleImputer(strategy='median'),StandardScaler(),LogisticRegression(max_iter=1000))
        linear.fit(fit[SIMPLE],fit.spike_label)
        result['simple_lr']=linear.predict_proba(query[SIMPLE])[:,1]
        for suffix,inputs,cols in [('market',market_matrix,list(lgb.FEATURES)),('weather',matrix,weather_cols)]:
            train,test=fno.normalized(inputs,fit.row_id,query.row_id)
            result['fno_'+suffix]=fno.fit(train,test,fit.y_current.to_numpy(),query.current_cut.to_numpy(),'quantile')
            result['lightgbm_'+suffix]=base.fit_lgb(fit,query,cols)
        assert np.isfinite(result[MODELS].to_numpy()).all()
        predicted.append(result)
        fit_log.append(dict(fold=start,n_train=len(fit),n_pred=len(query),last_training_target=fit.resolved_at.max()))
        print(start.date(),'scored',len(query),flush=True)
    scores=pd.concat(predicted,ignore_index=True)
    assert not scores.duplicated(KEYS).any()
    scores.to_csv(out/'quarterly_scores.csv',index=False)
    pd.DataFrame(fit_log).to_csv(out/'fit_audit.csv',index=False)
    totals,thresholds,firsts,tests=[],[],[],[]
    for year in range(2022,2027):
        start=pd.Timestamp(year,1,1)
        past=scores[scores[DATE].dt.year.eq(year-1)&scores.resolved_at.lt(start)]
        test=scores[scores[DATE].dt.year.eq(year)].copy()
        cuts=model_cuts(past,MODELS)
        for name in MODELS:
            cut=cuts[name][base.CROP]
            neg=past[past.spike_label.eq(0)]
            nfp=int(neg[name].ge(cut).sum())
            assert nfp<=.10*len(neg)
            thresholds.append(dict(year=year,model=name,cut=cut,n_cal=len(past),negatives=len(neg),cal_fp=nfp))
            test['alert_'+name]=test[name].ge(cut)
            totals.append(dict(year=year,**base.metric(test,name,test[name])))
            hits=test[test.spike_label.eq(1)&test['alert_'+name]]
            firsts.append(hits.groupby('run_id')[DATE].min().reset_index().assign(model=name,year=year))
        tests.append(test)
    evaluated=pd.concat(tests,ignore_index=True)
    check=evaluated[evaluated[DATE].dt.year.eq(2026)]
    for folder,suffix,old in [(kma.BASE,'market','long_market'),(ARCHIVE,'weather','long_kma')]:
        saved=pd.read_csv(folder/'evaluation_predictions.csv',parse_dates=[DATE,'resolved_at'],float_precision='round_trip')
        keys=KEYS+['spike_label','resolved_at','run_id']
        joint=check.merge(saved,on=keys,validate='one_to_one')
        assert len(joint)==len(check)==len(saved)
        for model in ['fno','lightgbm']:
            assert np.allclose(joint[f'{model}_{suffix}'],joint[f'{model}_{old}'],atol=1.e-5,rtol=1.e-5)
            assert np.array_equal(joint[f'alert_{model}_{suffix}'],joint[f'alert_{model}_{old}'])
    for label,data in [('annual_metrics',totals),('thresholds',thresholds),('first_hits',pd.concat(firsts)),('evaluation_predictions',evaluated)]:
        pd.DataFrame(data).to_csv(out/(label+'.csv'),index=False)
    pairs=[('fno_market','fno_weather'),('lightgbm_market','lightgbm_weather'),('simple_lr','fno_weather'),
           ('simple_lr','lightgbm_market')]
    intervals=[]
    for label,group in [('all',evaluated),('before_2026',evaluated[evaluated[DATE].dt.year.lt(2026)])]:
        for a,b in pairs:
            intervals.append(dict(period=label,**block_interval(group,a,b)))
    pd.DataFrame(intervals).to_csv(out/'paired_year_ap.csv',index=False)
    print(pd.DataFrame(totals)[['year','rule','ap','tp','fp','episodes','actual_episodes']].to_string(index=False),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    run(p.parse_args().out)
