"""Price-only NeuralProphet adapter on the observed-trading-date index.

Each synthetic day is one observed national commodity date, not a real calendar
day. Every inference window contains past observed prices and seven masked
future targets. This is a price-regression-to-event comparator, not a calibrated
binary probability model or a matched-information ablation of tabular models.
"""
from __future__ import annotations
from pathlib import Path
import argparse,json,hashlib,platform,importlib.metadata,warnings
import numpy as np
import pandas as pd

HORIZON=7
N_LAGS=28
SEED=20261029


def canonical_series(frame: pd.DataFrame) -> pd.DataFrame:
    required={'ds','real_date','observation_index','y'}
    if not required.issubset(frame):raise ValueError(f'Missing series columns: {required-set(frame)}')
    data=frame.copy()
    data['ds']=pd.to_datetime(data.ds);data['real_date']=pd.to_datetime(data.real_date)
    data['observation_index']=data.observation_index.astype(int)
    data['y']=data.y.astype(float)
    data=data.sort_values('observation_index').reset_index(drop=True)
    if data.empty:raise ValueError('Empty NeuralProphet series')
    if data.observation_index.duplicated().any() or data.real_date.duplicated().any():raise ValueError('Duplicate observation index/date')
    if not data.real_date.is_monotonic_increasing:raise ValueError('Actual dates must follow observation order')
    if not np.array_equal(data.observation_index.to_numpy(),np.arange(int(data.observation_index.iloc[0]),int(data.observation_index.iloc[0])+len(data))):
        raise ValueError('Synthetic series must retain every consecutive observation')
    expected=pd.Timestamp('2000-01-01')+pd.to_timedelta(data.observation_index,unit='D')
    if not data.ds.reset_index(drop=True).equals(expected.reset_index(drop=True)):raise ValueError('ds must be 2000-01-01 + observation_index days')
    if not np.isfinite(data.y).all() or not data.y.gt(0).all():raise ValueError('Price series must be positive and finite')
    return data


def build_prediction_window(series: pd.DataFrame, observation_index: int, n_lags: int=N_LAGS) -> pd.DataFrame:
    """Copy only y(t-n_lags+1..t); manufacture future ds with y=NaN.

    No future price value is read, even though the full series is available for
    target/date verification outside model input construction.
    """
    index=int(observation_index)
    history=series[(series.observation_index>=index-n_lags+1)&(series.observation_index<=index)]
    if len(history)!=n_lags or history.observation_index.iloc[-1]!=index:raise ValueError('Insufficient contiguous price context')
    observed=history[['ds','y']].copy().reset_index(drop=True)
    future=pd.DataFrame({'ds':observed.ds.iloc[-1]+pd.to_timedelta(np.arange(1,HORIZON+1),unit='D'),'y':np.nan})
    window=pd.concat([observed,future],ignore_index=True)
    assert len(window)==n_lags+HORIZON and window.y.iloc[n_lags:].isna().all()
    assert window.ds.iloc[n_lags-1]==pd.Timestamp('2000-01-01')+pd.Timedelta(days=index)
    return window


def make_model(*,epochs: int=50,seed: int=SEED,n_lags: int=N_LAGS):
    try:
        from neuralprophet import NeuralProphet,set_log_level,set_random_seed
    except ImportError as exc:
        raise RuntimeError('Run this worker with .venv-neuralprophet/Scripts/python.exe (NeuralProphet 0.9.0).') from exc
    set_log_level('ERROR');set_random_seed(seed)
    model=NeuralProphet(n_lags=n_lags,n_forecasts=HORIZON,
        yearly_seasonality=False,weekly_seasonality=False,daily_seasonality=False,
        epochs=epochs,batch_size=64,learning_rate=.01,collect_metrics=False,
        impute_missing=False,accelerator='cpu',
        trainer_config={'enable_model_summary':False,'enable_progress_bar':False,'logger':False})
    return model


def predict_origins(model,series: pd.DataFrame,origins: pd.DataFrame,*,n_lags: int=N_LAGS) -> pd.DataFrame:
    rows=[]
    for number,origin in enumerate(origins.to_dict('records')):
        index=int(origin['observation_index'])
        window=build_prediction_window(series,index,n_lags)
        target_ds=window.ds.iloc[-1]
        current=series.loc[series.observation_index.eq(index)].iloc[0]
        target=series.loc[series.observation_index.eq(index+HORIZON)]
        if len(target)!=1:raise ValueError('Target date lacks an observed price; do not pad missing labels')
        target=target.iloc[0]
        if pd.Timestamp(origin['origin_date'])!=current.real_date:raise ValueError('Origin date/index mismatch')
        if pd.Timestamp(origin['target_date'])!=target.real_date:raise ValueError('Target is not the seventh subsequent national observation')
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            forecast=model.predict(window,decompose=False,raw=False,auto_extend=False)
        selected=forecast.loc[pd.to_datetime(forecast.ds).eq(target_ds),'yhat7']
        if len(selected)!=1 or not np.isfinite(selected.iloc[0]):raise RuntimeError('No finite +7 forecast for this masked origin')
        predicted_price=float(selected.iloc[0]);current_price=float(current.y)
        score=predicted_price/current_price-1
        true_event=int(float(target.y)/current_price-1>=.20)
        if 'spike_label' in origin and pd.notna(origin['spike_label']) and true_event!=int(origin['spike_label']):raise ValueError('Provided event label disagrees with original price series')
        row=dict(sample_id=origin.get('sample_id',f"{origin.get('item','item')}:{current.real_date.date()}"),
            item=origin.get('item',current.get('item',current.get('ID','item'))),
            observation_index=index,origin_date=str(current.real_date.date()),target_date=str(target.real_date.date()),
            actual=true_event,spike_label=true_event,current_price=current_price,future_price=float(target.y),
            predicted_price=predicted_price,score=score,score_type='predicted_return_not_probability',
            threshold=.20,predicted=int(score>=.20),policy='fixed_20pct_predicted_return',
            model='NeuralProphet',context_observations=n_lags,horizon_observations=HORIZON)
        rows.append(row)
        if number==0 or (number+1)%50==0:print('NP origin',number+1,'/',len(origins),flush=True)
    return pd.DataFrame(rows)


def fit_and_predict(train_series: pd.DataFrame,all_series: pd.DataFrame,origin_rows: pd.DataFrame,
                    *,epochs: int=50,seed: int=SEED,n_lags: int=N_LAGS):
    """Fit once at a cutoff, then make explicitly masked rolling-origin forecasts.

    Root orchestration selects each OOF quarter and final test origin set. The
    training series must end strictly before the earliest evaluated origin.
    """
    if epochs<1 or n_lags<1:raise ValueError('epochs and n_lags must be positive')
    series=canonical_series(all_series);train=canonical_series(train_series)
    if len(train)<n_lags+HORIZON+1:raise ValueError('Insufficient training series')
    origins=origin_rows.copy()
    if origins.empty:raise ValueError('No evaluation origins')
    for c in ['origin_date','target_date']:origins[c]=pd.to_datetime(origins[c])
    origins=origins.sort_values('observation_index').reset_index(drop=True)
    if train.real_date.max()>=origins.origin_date.min():raise ValueError('Training reaches an evaluated origin or later')
    if not train[['ds','y']].equals(series.iloc[:len(train)][['ds','y']]):raise ValueError('Training must be an unmodified historical prefix')
    model=make_model(epochs=epochs,seed=seed,n_lags=n_lags)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        model.fit(train[['ds','y']].copy(),freq='D',minimal=True,progress=None,checkpointing=False,num_workers=0)
    predictions=predict_origins(model,series,origins,n_lags=n_lags)
    sample=origins.iloc[0];index=int(sample.observation_index)
    changed=series.copy();changed.loc[changed.observation_index>index,'y']*=100000
    if not build_prediction_window(series,index,n_lags).equals(build_prediction_window(changed,index,n_lags)):
        raise AssertionError('Future price changed model input')
    metadata=dict(model='NeuralProphet',version=importlib.metadata.version('neuralprophet'),
        python=platform.python_version(),pandas=pd.__version__,numpy=np.__version__,torch=importlib.metadata.version('torch'),
        seed=seed,epochs=epochs,n_lags=n_lags,n_forecasts=HORIZON,
        batch_size=64,learning_rate=.01,accelerator='cpu',seasonalities=False,
        impute_missing=False,
        score_type='predicted_price/current_price-1; not event probability',
        train_rows=len(train),train_latest_real_date=str(train.real_date.max().date()),
        first_origin=str(origins.origin_date.min().date()),last_origin=str(origins.origin_date.max().date()),
        origin_count=len(origins),synthetic_ds='2000-01-01 + commodity observation_index days',
        input='price only; last 28 observed prices by default; no weather/calendar regressors',
        leakage_checks=dict(training_strictly_before_evaluated_origins=True,future_y_masked=True,
            future_price_perturbation_does_not_change_inputs=True,target_exact_seventh_observation=True),
        limitation='Price-regression comparator with different objective and input information from tabular event classifiers.')
    return predictions,metadata


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--series',type=Path,required=True)
    parser.add_argument('--origins',type=Path)
    parser.add_argument('--train-end')
    parser.add_argument('--protocol-json',type=Path)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--epochs',type=int,default=50)
    parser.add_argument('--seed',type=int,default=SEED)
    parser.add_argument('--n-lags',type=int,default=N_LAGS)
    parser.add_argument('--items',nargs='+')
    parser.add_argument('--max-origins',type=int,help='Smoke test limit only; marked incomplete, never full evaluation')
    args=parser.parse_args(argv)
    series=pd.read_csv(args.series,parse_dates=['ds','real_date'])
    if args.protocol_json:
        payload=json.loads(args.protocol_json.read_text(encoding='utf-8'))
        jobs=payload['jobs'] if isinstance(payload,dict) else payload
        base=args.protocol_json.parent
    else:
        if args.origins is None or not args.train_end:parser.error('Use --protocol-json or both --origins and --train-end')
        origins=pd.read_csv(args.origins)
        items=args.items or origins['item'].drop_duplicates().tolist()
        jobs=[dict(item=item,train_end=args.train_end,origins_csv=str(args.origins.resolve()),output_prefix=f'np_{i}') for i,item in enumerate(items)]
        base=Path.cwd()
    args.output_dir.mkdir(parents=True,exist_ok=True)
    completed=[]
    for number,job in enumerate(jobs):
        item=job['item']
        if args.items and item not in args.items:continue
        prefix=job.get('output_prefix',f'np_{number}')
        if Path(prefix).name!=prefix:raise ValueError('output_prefix must be a filename prefix, not a path')
        path=Path(job['origins_csv']);path=path if path.is_absolute() else base/path
        origin=pd.read_csv(path)
        origin=origin[origin['item'].eq(item)].copy() if 'item' in origin else origin.assign(item=item)
        count=len(origin)
        if args.max_origins:origin=origin.head(args.max_origins)
        part=series[series['item'].eq(item)].copy() if 'item' in series else series[series['ID'].eq(item)].copy()
        cutoff=pd.Timestamp(job['train_end']);training=part[pd.to_datetime(part.real_date)<=cutoff].copy()
        print('NP JOB',number+1,'/',len(jobs),item,'cutoff',job['train_end'],'origins',len(origin),flush=True)
        predictions,meta=fit_and_predict(training,part,origin,epochs=args.epochs,seed=args.seed,n_lags=args.n_lags)
        meta.update(item=item,train_end=job['train_end'],requested_origins=count,complete=len(origin)==count,
            series_sha256=hashlib.sha256(args.series.read_bytes()).hexdigest(),origins_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        predictions.to_csv(args.output_dir/(prefix+'_predictions.csv'),index=False,encoding='utf-8-sig')
        (args.output_dir/(prefix+'_metadata.json')).write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
        completed.append(dict(item=item,output_prefix=prefix,rows=len(predictions),complete=meta['complete']))
    (args.output_dir/'worker_manifest.json').write_text(json.dumps(dict(jobs=completed,epochs=args.epochs,n_lags=args.n_lags),ensure_ascii=False,indent=2),encoding='utf-8')

if __name__=='__main__':main()
