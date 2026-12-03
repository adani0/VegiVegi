"""Compare ordered screening and confirmation models with a fixed alert budget."""
from concurrent.futures import ProcessPoolExecutor
from itertools import permutations
import multiprocessing

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from evaluate_calendar_cascade import DATE, KEYS, TARGET, OUT as PRIOR, c, model_inputs, threshold

OUT=PRIOR.parent/'calendar7_cascade_pair_comparison_v01'
ADDED=['CatBoost','ExtraTrees','LogisticRegression']
MODELS=['FNO','LightGBM']+ADDED
PAIRS=list(permutations(MODELS,2))
ORIGINAL='FNO -> LightGBM'
VALIDATION_END=pd.Timestamp('2022-01-01')


def train_additions(item):
    rows,_,fields=model_inputs(item)
    archived=pd.read_csv(PRIOR/f'{item}_scores.csv.gz',parse_dates=[DATE,'target_date','resolved_at'],float_precision='round_trip')
    outputs=[]
    for boundary in pd.date_range('2021-01-01','2026-10-01',freq='QS'):
        training=rows[rows.resolved_at.lt(boundary)]
        query=rows[rows[DATE].ge(boundary)&rows[DATE].lt(boundary+pd.DateOffset(months=3))]
        assert training.resolved_at.max()<query[DATE].min()
        current=query[KEYS+['resolved_at','target_date',TARGET,'spike_label','run_id']].copy()
        for model in ADDED:
            with threadpool_limits(limits=2):
                current[model+'_score']=c.predict(training,query,fields,model)
        assert np.isfinite(current[[m+'_score' for m in ADDED]]).all().all()
        outputs.append(current)
        if boundary.quarter==4:
            print(item,boundary.year,'new model scores ready',flush=True)
    scored=pd.concat(outputs,ignore_index=True)
    same=KEYS+['resolved_at','target_date','spike_label','run_id']
    pd.testing.assert_frame_equal(archived[same],scored[same])
    np.testing.assert_allclose(archived[TARGET],scored[TARGET],atol=1e-8,rtol=0)
    for model in ADDED:
        archived[model+'_score']=scored[model+'_score']
    archived.to_csv(OUT/f'{item}_scores.csv.gz',index=False)
    return item,archived.loc[archived.target_price_source.eq('observed')].reset_index(drop=True)


def calibrated_alerts(past, query, *, models=MODELS, pairs=PAIRS):
    negatives=past.loc[past.spike_label.eq(0)]
    assert len(negatives)>0
    assert past.resolved_at.max()<query[DATE].min()
    screen_capacity=int(.20*len(negatives))
    final_capacity=int(.10*len(negatives))
    alerts={}
    cuts=[]
    for model in models:
        score=model+'_score'
        boundary=threshold(negatives[score],final_capacity)
        alerts[model]=query[score].ge(boundary)
        cuts.append(dict(model=model,first_cut=boundary,second_cut=np.nan,past_negatives=len(negatives),
                         past_allowed_false_alerts=final_capacity))
    for first,second in pairs:
        first_score=first+'_score'
        second_score=second+'_score'
        screen=threshold(negatives[first_score],screen_capacity)
        subset=negatives.loc[negatives[first_score].ge(screen)]
        confirm=threshold(subset[second_score],final_capacity)
        assert subset[second_score].ge(confirm).sum()<=final_capacity
        name=first+' -> '+second
        alerts[name]=query[first_score].ge(screen)&query[second_score].ge(confirm)
        cuts.append(dict(model=name,first_cut=screen,second_cut=confirm,past_negatives=len(negatives),
                         past_allowed_false_alerts=final_capacity))
    return pd.DataFrame(alerts,index=query.index),cuts


def exact_episodes(group, mask):
    return set(group.loc[mask&group.spike_label.eq(1),'run_id'])


def metrics(group, alerts):
    for name in alerts:
        mask=alerts[name]
        observed=group.spike_label.eq(1)
        events=exact_episodes(group,mask)
        original=exact_episodes(group,alerts[ORIGINAL])
        tp=int((mask&observed).sum())
        fp=int((mask&~observed).sum())
        yield dict(model=name,n=len(group),actual_days=int(observed.sum()),actual_episodes=group.loc[observed,'run_id'].nunique(),
                   total_alerts=tp+fp,tp=tp,fp=fp,episodes=len(events),precision=tp/(tp+fp) if tp+fp else np.nan,
                   recall=tp/observed.sum(),f1=2*tp/(int(observed.sum())+tp+fp),
                   kept_original=len(original&events),lost_original=len(original-events),gained_original=len(events-original))


def selection(cabbage):
    # Earlier 2021 out-of-time predictions calibrate each later 2021 quarter.
    past_year=cabbage.loc[cabbage[DATE].dt.year.eq(2021)&cabbage.resolved_at.lt(VALIDATION_END)]
    answers=[]
    tests=[]
    for start in pd.date_range('2021-04-01','2021-10-01',freq='QS'):
        train=past_year.loc[past_year.resolved_at.lt(start)]
        query=past_year.loc[past_year[DATE].ge(start)&past_year[DATE].lt(start+pd.DateOffset(months=3))]
        flags,_=calibrated_alerts(train,query)
        answers.append(flags)
        tests.append(query)
    result=pd.DataFrame(metrics(pd.concat(tests),pd.concat(answers)))
    cap=int(result.loc[result.model.eq(ORIGINAL),'fp'].item())
    result['within_original_false_alerts']=result.fp.le(cap)
    alternatives=result.loc[result.model.str.contains(' -> ',regex=False)&result.model.ne(ORIGINAL)]
    pairs=alternatives.loc[alternatives.within_original_false_alerts]
    if pairs.empty:
        winner=alternatives.sort_values(['fp','episodes','tp','model'],ascending=[True,False,False,True]).iloc[0]
    else:
        winner=pairs.sort_values(['episodes','fp','tp','model'],ascending=[False,True,False,True]).iloc[0]
    best=winner.model
    result.sort_values(['within_original_false_alerts','episodes','fp'],ascending=[False,False,True]).to_csv(
        OUT/'cabbage_2021_selection.csv',index=False)
    c.writejson(OUT/'selection.json',dict(selected_alternative=best,original=ORIGINAL,validation_false_alert_cap=cap,
        source='2021 Q2-Q4 cabbage forecasts, before the 2022-2026 evaluation',n=int(result.n.iloc[0]),
        selected_met_false_alert_cap=bool(winner.within_original_false_alerts)))
    return best


def evaluate(item, measured, chosen):
    outputs=[]
    flags=[]
    cut_log=[]
    for year in range(2022,2027):
        cutoff=pd.Timestamp(year,1,1)
        past=measured.loc[measured[DATE].dt.year.eq(year-1)&measured.resolved_at.lt(cutoff)]
        test=measured.loc[measured[DATE].dt.year.eq(year)].copy()
        alerts,cuts=calibrated_alerts(past,test)
        outputs.append(test)
        flags.append(alerts)
        cut_log.extend(dict(item=item,year=year,last_past_target=past.resolved_at.max(),**cut) for cut in cuts)
    total=pd.concat(outputs)
    predictions=pd.concat(flags)
    before=pd.read_csv(PRIOR/f'{item}_evaluation.csv.gz',parse_dates=[DATE])
    np.testing.assert_array_equal(total[DATE],before[DATE])
    np.testing.assert_array_equal(predictions[ORIGINAL],before.alert_two_stage)
    np.testing.assert_array_equal(predictions.FNO,before.alert_FNO)
    np.testing.assert_array_equal(predictions.LightGBM,before.alert_LightGBM)
    pd.concat([total,predictions.add_prefix('alert_')],axis=1).to_csv(OUT/f'{item}_evaluation.csv.gz',index=False)
    pd.DataFrame(cut_log).to_csv(OUT/f'{item}_thresholds.csv',index=False)
    lost=exact_episodes(total,predictions[ORIGINAL])-exact_episodes(total,predictions[chosen])
    found=exact_episodes(total,predictions[chosen])-exact_episodes(total,predictions[ORIGINAL])
    positives=total.spike_label.eq(1)
    example_dates=pd.concat([
        total.loc[positives&predictions[ORIGINAL]&total.run_id.isin(lost)].assign(example='lost_episode'),
        total.loc[positives&predictions[chosen]&total.run_id.isin(found)].assign(example='gained_episode'),
        total.loc[~positives&predictions[ORIGINAL]&~predictions[chosen]].assign(example='false_alert_removed'),
        total.loc[~positives&~predictions[ORIGINAL]&predictions[chosen]].assign(example='false_alert_added'),
    ])
    example_dates.to_csv(OUT/f'{item}_changed_alert_examples.csv',index=False)
    annual=[dict(item=item,year=label,**row) for label,group in [('all',total),*total.groupby(total[DATE].dt.year)]
            for row in metrics(group,predictions.loc[group.index])]
    return annual


def main():
    OUT.mkdir(exist_ok=False)
    c.writejson(OUT/'protocol.json',dict(base_protocol=c.sha(PRIOR/'protocol.json'),models=MODELS,sequences=len(PAIRS),
        shared_rule='screen at 20% prior negative-day cap; second stage 10% of all prior negative days',
        selection='cabbage 2021 Q2-Q4 sequential predictions, same or fewer false alarms than the existing cascade; maximize episodes, then fewer FP, then more TP',
        evaluation='lock the same selected pair across four vegetables; evaluate with the previous year calibrating thresholds',
        reuse='FNO and LightGBM scores are identical to original benchmark; refit CatBoost, ExtraTrees and logistic on identical dates and target'))
    with ProcessPoolExecutor(4,mp_context=multiprocessing.get_context('spawn')) as pool:
        all_data=dict(pool.map(train_additions,c.ITEMS))
    chosen=selection(all_data['배추'])
    output=pd.DataFrame([row for item,data in all_data.items() for row in evaluate(item,data,chosen)])
    output.to_csv(OUT/'metrics.csv',index=False)
    print('2021-selected alternative:',chosen,flush=True)
    columns=['item','model','episodes','fp','total_alerts','tp','precision','kept_original','lost_original','gained_original']
    kept=output.loc[output.year.eq('all')&output.model.isin([ORIGINAL,chosen]),columns]
    print(kept.round(3).to_string(index=False),flush=True)


if __name__=='__main__':
    main()
