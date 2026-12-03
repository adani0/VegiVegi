"""Prepare and evaluate Qwen on the complete-weather benchmark dates."""
import argparse
import hashlib
import json
import numpy as np
import pandas as pd

from compare_expanded_milestone_models import OUT as BENCHMARK, DATE, PRICE, WEATHER, c, base, model_cuts
from evaluate_origin_weather_price import difference_interval

OUT=BENCHMARK.parent/'expanded_milestone_qwen_v01'
NAMES={'배추':'napa cabbage','무':'radish','양파':'onion','대파':'green onion'}
HORIZONS={'calendar7':'exactly seven calendar days after this date',
          'observations7':'the seventh subsequent trading observation'}
ASSIGNMENT=('Forecast national wholesale vegetable prices using only the given observations. '
            'The input is an ordered time series. There is no information after the issue date.')
WX_KEYS='Tmean3,7; Tmin3,7; Tmax3,7; RH3,7; sun3,7; cloud3,7; hot7,frost7; rain7,days7,rain28,days28'
MODELS=['LogisticRegression','ExtraTrees','LightGBM','FNO_market','Blend_market','Blend_weather']


def numbers(values):
    return ','.join(f'{v:.0f}' for v in values)


def prompt_text(item,date,recent,horizon_text):
    field3=[col+'_lag3' for col in WEATHER]
    px=recent[PRICE].to_numpy()
    qty=recent['거래물량_kg'].to_numpy()
    one=recent[WEATHER].iloc[-1].to_numpy(dtype=float)
    three=recent[field3].iloc[-1].to_numpy(dtype=float)
    assert qty.min()>0
    data=(f'{NAMES[item]}, issue date {date}, current wholesale price {px[-1]:.1f} KRW/kg.\n'
          f'28 trading prices (% of current, oldest first): {numbers(px/px[-1]*100)}.\n'
          f'28 trading volumes (% of 28-observation median): {numbers(qty/np.median(qty)*100)}.\n'
          f'Trade-weighted weather ({WX_KEYS}), cutoff one day ago: {numbers(one)}; '
          f'cutoff three days ago: {numbers(three)}.\n'
          f'Target: the price on {horizon_text}.')
    return data


def spike_messages(data):
    return [dict(role='system',content=ASSIGNMENT+
                 ' Answer with exactly Yes or No: will the target price be at least 20% above the issue price?'),
            dict(role='user',content=data)]


def prepare(*, benchmark=BENCHMARK, out=OUT, inputs=BENCHMARK, input_method=None):
    out.mkdir(exist_ok=True)
    field3=[col+'_lag3' for col in WEATHER]
    reference=[]
    jobs=[]
    for item in c.ITEMS:
        release=pd.read_csv(inputs/f'{item}_release.csv.gz',float_precision='round_trip').set_index(DATE)
        for horizon, horizon_text in HORIZONS.items():
            df=pd.read_csv(benchmark/f'{item}_{horizon}_scores.csv.gz',float_precision='round_trip')
            alerts=['alert_'+name for name in MODELS]
            test=pd.read_csv(benchmark/f'{item}_{horizon}_common_evaluation.csv.gz',usecols=[DATE]+alerts)
            df['common_eval']=df[DATE].isin(test[DATE])
            df=df.merge(test,on=DATE,how='left',validate='one_to_one')
            df[alerts]=df[alerts].eq(True)
            df['horizon']=horizon
            df['id']=[f'{horizon}/{item}/{d}' for d in df[DATE]]
            for date,given_price,key in zip(df[DATE],df.origin_price,df.id,strict=True):
                ix=release.index.get_loc(date)
                recent=release.iloc[ix-27:ix+1]
                assert len(recent)==28 and np.isfinite(recent[WEATHER+field3]).all().all()
                np.testing.assert_allclose(recent[PRICE].iloc[-1],given_price,atol=1e-9,rtol=0)
                data=prompt_text(item,date,recent,horizon_text)
                jobs.append(dict(id=key,kind='spike',messages=spike_messages(data)))
                if item=='배추':
                    jobs.append(dict(id=key,kind='price',messages=[dict(role='system',content=ASSIGNMENT+
                        ' Forecast the target price in KRW/kg. Return one positive integer only, with no commas or explanation.'),
                        dict(role='user',content=data)]))
            reference.append(df)
    pd.concat(reference,ignore_index=True).to_csv(out/'reference.csv.gz',index=False)
    with (out/'prompts.jsonl').open('w',encoding='utf8') as stream:
        for job in jobs:
            stream.write(json.dumps(job,ensure_ascii=False)+'\n')
    (out/'protocol.json').write_text(json.dumps(dict(source=c.sha(benchmark/'protocol.json'),weather_inputs=input_method or 'complete 28-trade windows at both lags; Qwen sees original price/volume observations and latest cutoff weather summaries',
        event='zero-shot Yes-versus-No logit difference',price='zero-shot numeric forecast on cabbage only, greedy digits',
        thresholds='prior year with finalized outcomes, at most 10% FPR on negative days',prompts=len(jobs),
        model_snapshot='aa8e72537993ba99e69dfaafa59ed015b17504d1'),ensure_ascii=False,indent=2),encoding='utf8')
    print(len(jobs),'prompts saved',flush=True)


def align_reference(*, benchmark, out):
    """Replace the planned dates' comparator columns after the new models finish."""
    reference=pd.read_csv(out/'reference.csv.gz',float_precision='round_trip')
    identity=['item',DATE,'resolved_at','endpoint_price','spike_label','common_eval','horizon','id']
    blocks=[]
    for (horizon,item), planned in reference.groupby(['horizon','item'],sort=False):
        scores=pd.read_csv(benchmark/f'{item}_{horizon}_scores.csv.gz',float_precision='round_trip')
        columns=['alert_'+name for name in MODELS]
        alerts=pd.read_csv(benchmark/f'{item}_{horizon}_common_evaluation.csv.gz',usecols=[DATE]+columns)
        scores['common_eval']=scores[DATE].isin(alerts[DATE])
        scores=scores.merge(alerts,on=DATE,how='left',validate='one_to_one')
        scores[columns]=scores[columns].eq(True)
        scores['horizon']=horizon
        scores['id']=[f'{horizon}/{item}/{d}' for d in scores[DATE]]
        pd.testing.assert_frame_equal(planned[identity].reset_index(drop=True),scores[identity])
        blocks.append(scores)
    pd.concat(blocks,ignore_index=True).to_csv(out/'reference.csv.gz',index=False)


def evaluate(*, out=OUT):
    predictions=pd.read_json(out/'predictions.jsonl',lines=True)
    assert not predictions.duplicated(['id','kind']).any()
    df=pd.read_csv(out/'reference.csv.gz',parse_dates=[DATE,'resolved_at'],float_precision='round_trip')
    flags=predictions[predictions.kind.eq('spike')][['id','score','mass']]
    point=predictions[predictions.kind.eq('price')][['id','price']]
    assert set(flags.id)==set(df.id)
    assert set(point.id)==set(df.loc[df.item.eq('배추'),'id'])
    result=df.merge(flags,on='id',validate='one_to_one').merge(point,on='id',how='left',validate='one_to_one')
    assert result.score.notna().all()
    rows=[]
    point_rows=[]
    comparisons=[]
    tests=[]
    for (horizon,item),group in result.groupby(['horizon','item']):
        blocks=[]
        for year in range(2022,2027):
            jan=pd.Timestamp(year,1,1)
            cal=group[group[DATE].dt.year.eq(year-1)&group.resolved_at.lt(jan)].rename(columns={'score':'qwen'})
            cut=model_cuts(cal,['qwen'])['qwen'][item]
            assert cal.loc[cal.spike_label.eq(0),'qwen'].ge(cut).mean()<=.100000001
            test=group.loc[group[DATE].dt.year.eq(year)&group.common_eval].copy()
            test['alert_qwen']=test.score.ge(cut)
            test['qwen_threshold']=cut
            blocks.append(test)
        evaluation=pd.concat(blocks,ignore_index=True)
        tests.append(evaluation)
        for name in ['qwen',*MODELS]:
            score_col='score' if name=='qwen' else name+'_score'
            rows.append(dict(horizon=horizon,item=item,**base.metric(evaluation,name,evaluation[score_col])))
        if item=='배추':
            for name,col in [('Persistence','Persistence_price'),('Qwen','price'),('FNO_market','FNO_market_price'),('Blend_market','Blend_market_price'),('Blend_weather','Blend_weather_price')]:
                errors=evaluation[col]-evaluation.endpoint_price
                assert np.isfinite(errors).all()
                point_rows.append(dict(horizon=horizon,item=item,model=name,n=len(errors),
                                       mae=errors.abs().mean(),rmse=np.sqrt(np.mean(errors**2)),bias=errors.mean()))
                if name!='Qwen':
                    qerror=(evaluation.price-evaluation.endpoint_price).abs()
                    change=difference_interval(evaluation,qerror-errors.abs(),'mae')
                    comparisons.append(dict(horizon=horizon,baseline=name,**change))
    pd.concat(tests).to_csv(out/'evaluation_predictions.csv.gz',index=False)
    summary=pd.DataFrame(rows)
    summary.to_csv(out/'event_metrics.csv',index=False)
    pd.DataFrame(point_rows).to_csv(out/'price_metrics_cabbage.csv',index=False)
    pd.DataFrame(comparisons).to_csv(out/'paired_price_changes.csv',index=False)
    diagnostics=flags[['id','mass']].copy()
    diagnostics[['horizon','item','date']]=diagnostics.id.str.split('/',expand=True)
    diagnostics.groupby(['horizon','item']).mass.agg(['count','median','min']).to_csv(out/'answer_mass.csv')
    print(summary[summary.rule.eq('qwen')].to_string(index=False),flush=True)
    print(pd.DataFrame(point_rows).to_string(index=False),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['prepare','evaluate'])
    args=parser.parse_args()
    (prepare if args.stage=='prepare' else evaluate)()
