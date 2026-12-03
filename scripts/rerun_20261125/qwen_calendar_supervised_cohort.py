"""Build and assess a past-trained Qwen on the same cabbage episode benchmark."""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from compare_calendar_cascade_pairs import ORIGINAL, calibrated_alerts, metrics
from evaluate_calendar_cascade import DATE, INPUTS, OUT as BASELINE, TARGET, c, model_inputs
from expanded_qwen_cohort import HORIZONS, prompt_text, spike_messages
from run_interpolated_weather_benchmark import OUT as PRICE_BENCHMARK

CROP='배추'
QWEN=PRICE_BENCHMARK/'qwen'
OUT=BASELINE.parent/'calendar7_qwen_supervised_v01'
MODELS=['FNO','LightGBM','Qwen_zero_shot','Qwen_trained']
PAIRS=[('FNO','LightGBM'),('FNO','Qwen_zero_shot'),('FNO','Qwen_trained')]
KEYS=['item',DATE,'target_date','resolved_at','spike_label','run_id']


def prepare():
    OUT.mkdir(exist_ok=False)
    rows,_,_=model_inputs(CROP)
    raw=pd.read_csv(INPUTS/f'{CROP}_release.csv.gz',parse_dates=[DATE],float_precision='round_trip').set_index(DATE)
    ref=pd.read_csv(BASELINE/f'{CROP}_scores.csv.gz',parse_dates=[DATE,'target_date','resolved_at'],float_precision='round_trip')
    valid=rows[DATE].ge('2021-01-01')
    pd.testing.assert_frame_equal(rows.loc[valid,KEYS].reset_index(drop=True),ref[KEYS])
    np.testing.assert_allclose(rows.loc[valid,TARGET],ref[TARGET],rtol=0,atol=1e-8)
    existing={}
    for line in (QWEN/'prompts.jsonl').open(encoding='utf-8'):
        job=json.loads(line)
        if job['kind']=='spike' and job['id'].startswith(f'calendar7/{CROP}/'):
            existing[job['id']]=job['messages']
    assert set(existing)=={f'calendar7/{CROP}/{d:%Y-%m-%d}' for d in ref.loc[ref.target_price_source.eq('observed'),DATE]}
    scheduled=[]
    for origin,resolved,label,source in rows[[DATE,'resolved_at','spike_label','target_price_source']].itertuples(index=False,name=None):
        offset=raw.index.get_loc(origin)
        recent=raw.iloc[offset-27:offset+1]
        assert len(recent)==28 and resolved>=origin+pd.Timedelta(days=7)
        key=f'calendar7/{CROP}/{origin:%Y-%m-%d}'
        text=prompt_text(CROP,f'{origin:%Y-%m-%d}',recent,HORIZONS['calendar7'])
        messages=spike_messages(text)
        if key in existing:
            assert messages==existing[key], key
        scheduled.append(dict(id=key,origin=f'{origin:%Y-%m-%d}',resolved=f'{resolved:%Y-%m-%d}',
                              label=int(label),observed=source=='observed',messages=messages))
    rows[KEYS+[TARGET,'target_price_source']].to_csv(OUT/'target_audit.csv',index=False)
    path=OUT/'examples.jsonl'
    with path.open('w',encoding='utf8') as stream:
        for row in scheduled:
            stream.write(json.dumps(row,ensure_ascii=False)+'\n')
    c.writejson(OUT/'protocol.json',dict(dataset_sha256=c.sha(path),source=c.sha(BASELINE/'protocol.json'),
        cohort='cabbage, seven calendar days, 20% or greater',
        training_targets='observed and interpolated targets, available before quarter start',
        first_training='two supervised epochs on outcomes known before 2021-01-01',
        later_training='one supervised epoch per quarter: newly matured outcomes plus equal-sized deterministic replay from earlier outcomes',
        calibration='past-year observed outcomes known before January 1; same FNO 20% first-stage cap and whole-sample 10% final cap',
        test='2022-2026 identical observed outcomes and event IDs as original cascade',
        text='unchanged from zero-shot experiment for every scored date',
        adapters='rank 8 q/v LoRA in the final two layers; base weights frozen',
        optimizer='fixed settings, 1e-4 initial learning rate; weighted binary cross-entropy on Yes minus No logits'))
    initial=[x for x in scheduled if x['resolved']<'2021-01-01']
    print('initial training:',len(initial),'days,',sum(x['label'] for x in initial),'positives;',
          'matched calibration and test:',len(existing),'days',flush=True)


def evaluate():
    reference=pd.read_csv(BASELINE/f'{CROP}_scores.csv.gz',parse_dates=[DATE,'target_date','resolved_at'],float_precision='round_trip')
    measured=reference.loc[reference.target_price_source.eq('observed')].copy()
    measured['id']=measured[DATE].dt.strftime(f'calendar7/{CROP}/%Y-%m-%d')
    aligned=pd.read_json(OUT/'trained_predictions.jsonl',lines=True)
    archived=pd.read_json(QWEN/'predictions.jsonl',lines=True)
    archived=archived.loc[archived.kind.eq('spike')&archived.id.str.startswith(f'calendar7/{CROP}/')]
    combined=aligned.merge(archived[['id','prompt_sha256','score']],on='id',suffixes=('_trained','_zero'),validate='one_to_one')
    assert len(combined)==len(aligned)==len(archived)==len(measured)
    assert combined.prompt_sha256_trained.eq(combined.prompt_sha256_zero).all()
    combined=combined.rename(columns={'score':'Qwen_zero_shot_score','trained_score':'Qwen_trained_score'})
    combined['quarter']=pd.to_datetime(combined.quarter)
    combined['last_trained_target']=pd.to_datetime(combined.last_trained_target)
    measured=measured.merge(combined[['id','Qwen_zero_shot_score','Qwen_trained_score','quarter','last_trained_target']],on='id',validate='one_to_one')
    assert (measured.last_trained_target<measured.quarter).all() and (measured.quarter<=measured[DATE]).all()
    assert np.isfinite(measured[['Qwen_zero_shot_score','Qwen_trained_score']]).all().all()
    flags=[]
    tests=[]
    cut_log=[]
    for year in range(2022,2027):
        january=pd.Timestamp(year,1,1)
        past=measured.loc[measured[DATE].dt.year.eq(year-1)&measured.resolved_at.lt(january)]
        test=measured.loc[measured[DATE].dt.year.eq(year)]
        alerts,cuts=calibrated_alerts(past,test,models=MODELS,pairs=PAIRS)
        flags.append(alerts)
        tests.append(test)
        cut_log.extend(dict(year=year,last_past_target=past.resolved_at.max(),**row) for row in cuts)
    output=pd.concat(tests)
    flags=pd.concat(flags)
    old=pd.read_csv(BASELINE/f'{CROP}_evaluation.csv.gz',parse_dates=[DATE])
    np.testing.assert_array_equal(output[DATE],old[DATE])
    np.testing.assert_array_equal(flags[ORIGINAL],old.alert_two_stage)
    rows=[]
    for year,test in [('all',output),*output.groupby(output[DATE].dt.year)]:
        for row in metrics(test,flags.loc[test.index]):
            if row['model'] in MODELS:
                row['ap']=average_precision_score(test.spike_label,test[row['model']+'_score'])
            rows.append(dict(year=year,item=CROP,**row))
    results=pd.DataFrame(rows)
    results.to_csv(OUT/'metrics.csv',index=False)
    pd.DataFrame(cut_log).to_csv(OUT/'thresholds.csv',index=False)
    pd.concat([output,flags.add_prefix('alert_')],axis=1).to_csv(OUT/'evaluation_predictions.csv.gz',index=False)
    cols=['model','n','actual_episodes','episodes','tp','fp','precision','ap','kept_original','lost_original','gained_original']
    print(results.loc[results.year.eq('all'),cols].round(4).to_string(index=False),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=['prepare','evaluate'])
    args=cli.parse_args()
    (prepare if args.stage=='prepare' else evaluate)()
