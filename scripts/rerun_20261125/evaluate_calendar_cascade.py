"""Evaluate a fixed FNO screen followed by one LightGBM confirmation threshold."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

from calendar_price_error_analysis import DATE, KEYS, TARGET, INPUTS, OUT as PRICE_STUDY, calendar_targets, prepare
from compare_expanded_milestone_models import WEATHER, base, c, fno, lgb

OUT=PRICE_STUDY.parent/'calendar7_fno_lightgbm_cascade_v01'
RULES=['FNO','LightGBM','FNO_screen','two_stage']


def model_inputs(item):
    torch.set_num_threads(1)
    raw=pd.read_csv(INPUTS/f'{item}_release.csv.gz',parse_dates=[DATE],float_precision='round_trip').set_index(DATE,drop=False)
    calendar=calendar_targets(raw)
    stl=pd.read_csv(INPUTS/f'{item}_stl.csv',parse_dates=[DATE])
    rows,_,weather,_=prepare(item,raw,stl,inputs=INPUTS)
    rows['target_date']=rows[DATE]+pd.Timedelta(days=7)
    rows=rows.drop(columns=['resolved_at']).merge(calendar,left_on='target_date',right_index=True,how='inner',validate='one_to_one')
    rows=rows.loc[rows.prior_high.notna()].copy()
    rows['y_current']=np.log(rows[TARGET]/rows.origin_price)
    rows['spike_label']=rows[TARGET].ge(1.2*rows.origin_price).astype(int)
    is_observed=rows.target_price_source.eq('observed')
    is_true_alert=is_observed&rows.spike_label.eq(1)
    blocks=is_true_alert.ne(is_true_alert.shift(fill_value=False))|rows.feature_index.diff().ne(1)
    rows['run_id']=blocks.cumsum().where(is_true_alert,-1).astype(int)
    assert rows.resolved_at.ge(rows.target_date).all()
    np.testing.assert_allclose(rows.loc[is_observed,TARGET],rows.loc[is_observed,'actual_trade_price'],rtol=0)
    fields=list(lgb.FEATURES)+[f'{name}_lag3' for name in WEATHER]
    return rows,weather,fields


def train_scores(item):
    rows,weather,fields=model_inputs(item)
    baseline=pd.read_csv(PRICE_STUDY/f'{item}_model_predictions.csv.gz',parse_dates=[DATE,'target_date','resolved_at'],float_precision='round_trip')
    batches=[]
    fit_log=[]
    for start in pd.date_range('2021-01-01','2026-10-01',freq='QS'):
        fit=rows.loc[rows.resolved_at.lt(start)]
        query=rows.loc[rows[DATE].ge(start)&rows[DATE].lt(start+pd.DateOffset(months=3))]
        assert fit.resolved_at.max()<query[DATE].min()
        first,second=fno.normalized(weather,fit.feature_index,query.feature_index)
        outlook=fno.fit(first,second,fit.y_current.to_numpy(),query.current_cut.to_numpy(),'quantile')
        with threadpool_limits(limits=2):
            confirm=c.predict(fit,query,fields,'LightGBM')
        frame=query[KEYS+['origin_price','target_date',TARGET,'actual_trade_price','target_price_source','resolved_at','spike_label','run_id']].copy()
        frame['FNO_score']=outlook
        frame['LightGBM_score']=confirm
        assert np.isfinite(frame[['FNO_score','LightGBM_score']]).all().all()
        batches.append(frame)
        fit_log.append(dict(item=item,fold=start,n_train=len(fit),n_scored=len(query),train_last_outcome=fit.resolved_at.max()))
        if start.quarter==4:
            print(item,start.year,'cascade scores ready',flush=True)
    result=pd.concat(batches,ignore_index=True)
    matching=KEYS+['target_date','resolved_at','target_price_source']
    pd.testing.assert_frame_equal(result[matching],baseline[matching])
    np.testing.assert_allclose(result[TARGET],baseline[TARGET],rtol=0,atol=1e-8)
    result.to_csv(OUT/f'{item}_scores.csv.gz',index=False)
    pd.DataFrame(fit_log).to_csv(OUT/f'{item}_fit_audit.csv',index=False)
    return item,result


def threshold(scores,allowed):
    """Minimum score threshold allowing at most the specified number of past negatives."""
    ordered=np.sort(np.asarray(scores))
    if allowed>=len(ordered):
        return float(-np.inf)
    return float(np.nextafter(ordered[-allowed-1],np.inf))


def episode_ids(frame,name):
    return set(frame.loc[frame['alert_'+name]&frame.spike_label.eq(1),'run_id'])


def evaluate(item,all_scores):
    measured=all_scores.loc[all_scores.target_price_source.eq('observed')]
    blocks=[]
    thresholds=[]
    for year in range(2022,2027):
        january=pd.Timestamp(year,1,1)
        past=measured[measured[DATE].dt.year.eq(year-1)&measured.resolved_at.lt(january)]
        evaluation=measured[measured[DATE].dt.year.eq(year)].copy()
        negative=past.loc[past.spike_label.eq(0)]
        budget=int(len(negative)*.10)
        screen=threshold(negative.FNO_score,int(len(negative)*.20))
        eligible_negatives=negative.loc[negative.FNO_score.ge(screen)]
        cuts={'FNO':threshold(negative.FNO_score,budget),
              'LightGBM':threshold(negative.LightGBM_score,budget),
              'FNO_screen':screen,'two_stage':threshold(eligible_negatives.LightGBM_score,budget)}
        evaluation['alert_FNO']=evaluation.FNO_score.ge(cuts['FNO'])
        evaluation['alert_LightGBM']=evaluation.LightGBM_score.ge(cuts['LightGBM'])
        evaluation['alert_FNO_screen']=evaluation.FNO_score.ge(screen)
        evaluation['alert_two_stage']=evaluation.alert_FNO_screen&evaluation.LightGBM_score.ge(cuts['two_stage'])
        fp_cal=int(eligible_negatives.LightGBM_score.ge(cuts['two_stage']).sum())
        assert fp_cal<=budget and (evaluation.alert_two_stage<=evaluation.alert_FNO_screen).all()
        thresholds.append(dict(item=item,year=year,past_negative_days=len(negative),max_past_false_alerts=budget,
                               candidate_past_false_alerts=len(eligible_negatives),final_past_false_alerts=fp_cal,
                               last_past_target=past.resolved_at.max(),**cuts))
        blocks.append(evaluation)
    final=pd.concat(blocks,ignore_index=True)
    final.to_csv(OUT/f'{item}_evaluation.csv.gz',index=False)
    pd.DataFrame(thresholds).to_csv(OUT/f'{item}_thresholds.csv',index=False)
    metrics=[]
    overlap=[]
    for year,frame in [('all',final),*final.groupby(final[DATE].dt.year)]:
        for model in RULES:
            row=base.metric(frame,model)
            row['f1']=2*row['tp']/(row['actual_days']+row['total_alerts'])
            row['false_alarm_rate']=row['fp']/(row['n']-row['actual_days'])
            metrics.append(dict(item=item,year=year,**row))
        final_runs=episode_ids(frame,'two_stage')
        screening_runs=episode_ids(frame,'FNO_screen')
        initial_runs=episode_ids(frame,'FNO')
        first_fno=frame.loc[frame.alert_FNO&frame.spike_label.eq(1)].groupby('run_id')[DATE].min()
        first_two=frame.loc[frame.alert_two_stage&frame.spike_label.eq(1)].groupby('run_id')[DATE].min()
        delta=first_two.reindex(first_fno.index)-first_fno
        overlap.append(dict(item=item,year=year,FNO_episodes=len(initial_runs),screen_episodes=len(screening_runs),
                           confirmed_episodes=len(final_runs),kept_original=len(initial_runs&final_runs),
                           lost_original=len(initial_runs-final_runs),gained_vs_original=len(final_runs-initial_runs),
                           past_screen_lost=len(screening_runs-final_runs),
                           earlier_first_alert=int(delta.lt(pd.Timedelta(0)).sum()),
                           later_first_alert=int(delta.gt(pd.Timedelta(0)).sum())))
    examples=[]
    for name,sel in [
        ('false_alert_from_FNO_removed',final.alert_FNO&~final.alert_two_stage&final.spike_label.eq(0)),
        ('true_alert_from_FNO_removed',final.alert_FNO&~final.alert_two_stage&final.spike_label.eq(1)),
        ('new_true_alert',~final.alert_FNO&final.alert_two_stage&final.spike_label.eq(1))]:
        examples.append(final.loc[sel].nlargest(3,'FNO_score').assign(example=name))
    pd.concat(examples,ignore_index=True).to_csv(OUT/f'{item}_example_dates.csv',index=False)
    return metrics,overlap


def main():
    OUT.mkdir(exist_ok=False)
    c.writejson(OUT/'protocol.json',dict(source_protocol=c.sha(PRICE_STUDY/'protocol.json'),
        outcome='price exactly 7 calendar days later is at least 20% above current observed price',
        training='past observed and interpolated targets available before each quarter',
        calibration='previous year predictions of observed targets, with outcomes known before January 1',
        FNO='same weather inputs and quantile model as the price experiment; risk of 20% rise',
        LightGBM='binary classifier with previously used market and lag-3 weather features on all historical training dates',
        pipeline='at issue time FNO screens at <=20% historical negative-day alarm rate; accept candidate only if LightGBM passes second threshold calibrated to <=10% of all historical negative days',
        baseline='each model on all dates using same 10% historical negative-day cap',
        evaluation='actual trades only, 2022-2026; nontrading price interpolation used for historical model training',
        episodes='consecutive origins with resolved, observed positive endpoints; missing observed endpoints break runs'))
    metrics=[]
    overlaps=[]
    with ProcessPoolExecutor(4,mp_context=multiprocessing.get_context('spawn')) as pool:
        for item,result in pool.map(train_scores,c.ITEMS):
            m,o=evaluate(item,result)
            metrics.extend(m)
            overlaps.extend(o)
    table=pd.DataFrame(metrics)
    table.to_csv(OUT/'metrics.csv',index=False)
    pd.DataFrame(overlaps).to_csv(OUT/'episode_overlap.csv',index=False)
    keep=['item','rule','actual_episodes','episodes','total_alerts','tp','fp','precision','recall']
    print(table.loc[table.year.eq('all'),keep].round(3).to_string(index=False),flush=True)


if __name__=='__main__':
    main()
