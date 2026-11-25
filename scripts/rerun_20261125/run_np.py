from pathlib import Path
import os,warnings,json,argparse,time
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='2'
warnings.filterwarnings('ignore')
import numpy as np,pandas as pd,torch
from neuralprophet import NeuralProphet,set_log_level,set_random_seed
from sklearn.impute import SimpleImputer
import core as c
set_log_level('ERROR');torch.set_num_threads(2)

def window(series,index,regressors):
    context=series[(series.observation_index>=index-27)&(series.observation_index<=index)]
    assert len(context)==28
    past=context[['ds','y']+regressors].copy()
    future=pd.DataFrame({'ds':pd.date_range(past.ds.iloc[-1]+pd.Timedelta(days=1),periods=7),'y':np.nan})
    for col in regressors:future[col]=np.nan
    result=pd.concat([past,future],ignore_index=True);assert result.y.iloc[28:].isna().all()
    return result
def work(f,item,tag,epochs,smoke):
    regs=[x for x in f if x.startswith('ifs_')] if tag=='price_ifs' else []
    specs=[]
    for start,end in c.FOLDS:
        a=f[(f['경매일자']<start)&(f.future_date<start)&f.spike_label.notna()];b=f[(f['경매일자']>=start)&(f.future_date<=end)&f.spike_label.notna()&(f.observation_index>=27)]
        specs.append(('oof_'+start,pd.Timestamp(start)-pd.Timedelta(days=1),b.head(2) if smoke else b))
    t=f[f.spike_label.notna()&(f['경매일자']>='2026-01-01')];specs.append(('test',pd.Timestamp('2025-12-31'),t.head(3) if smoke else t))
    if smoke:specs=specs[:1]
    outputs=[]
    for role,cutoff,origins in specs:
        path=c.OUT/'neuralprophet'/f'{item}_{tag}_{role}.csv';path.parent.mkdir(exist_ok=True)
        if path.exists() and not smoke:outputs.append(pd.read_csv(path));continue
        set_random_seed(c.SEED);series=f[['경매일자','observation_index','가격_원kg']+regs].rename(columns={'价格_原kg':'y','가격_원kg':'y'}).copy()
        series['ds']=pd.Timestamp('2000-01-01')+pd.to_timedelta(series.observation_index,unit='D')
        train=series[series['경매일자']<=cutoff].copy();assert train['경매일자'].max()<origins['경매일자'].min()
        if regs:
            imp=SimpleImputer(strategy='median',keep_empty_features=True);imp.fit(train[regs]);series[regs]=imp.transform(series[regs]);train[regs]=imp.transform(train[regs])
        model=NeuralProphet(n_lags=28,n_forecasts=7,yearly_seasonality=False,weekly_seasonality=False,daily_seasonality=False,epochs=epochs,batch_size=64,learning_rate=.01,collect_metrics=False,impute_missing=False,global_normalization=True,unknown_data_normalization=True,accelerator='cpu',trainer_config={'enable_model_summary':False,'enable_progress_bar':False,'logger':False})
        for col in regs:model.add_lagged_regressor(col,n_lags=28)
        model.fit(train[['ds','y']+regs],freq='D',minimal=True,progress=None,checkpointing=False,num_workers=0)
        blocks=[]
        for j,row in enumerate(origins.itertuples()):
            w=window(series,int(row.observation_index),regs);w['ID']=f'origin_{j:04d}';blocks.append(w)
        batch=pd.concat(blocks,ignore_index=True)
        forecast=model.predict(batch,decompose=False,raw=False)
        result=[]
        for j,row in enumerate(origins.itertuples()):
            id=f'origin_{j:04d}';one=forecast[forecast.ID==id];target=pd.Timestamp('2000-01-01')+pd.Timedelta(days=int(row.observation_index)+7)
            value=float(one.loc[one.ds==target,'yhat7'].iloc[0]);assert np.isfinite(value)
            result.append(dict(item=item,tag=tag,role='test' if role=='test' else 'oof',fold=role,date=str(row.경매일자.date()),target_date=str(row.future_date.date()),actual=int(row.spike_label),future_price=float(row.future_price),predicted_price=value,score=value/float(row.가격_원kg)-1))
        # Compare batch with an individually masked input; perturbing future y
        # must not change the inference window. All regressors are issued forecasts.
        first=origins.iloc[0];w=window(series,int(first.observation_index),regs);w['ID']='origin_0000'
        single=model.predict(w,decompose=False,raw=False);single_value=float(single.yhat7.dropna().iloc[-1])
        assert np.isclose(single_value,result[0]['predicted_price'],rtol=1e-4,atol=.02)
        altered=series.copy();altered.loc[altered.observation_index>int(first.observation_index),'y']*=10000
        assert window(series,int(first.observation_index),regs).equals(window(altered,int(first.observation_index),regs))
        p=pd.DataFrame(result);p.to_csv(path if not smoke else path.with_name('smoke_'+path.name),index=False);outputs.append(p)
        c.writejson(path.with_suffix('.json'),dict(epochs=epochs,role=role,train_end=cutoff,origins=len(origins),price_context=28,horizon=7,global_normalization_fit_on_train=True,masked_future_y=True,masked_future_regressors=True,batch_vs_single_verified=True,future_perturbation_verified=True,lagged_regressors=regs))
        print('NP DONE',item,tag,role,len(origins),flush=True)
    if smoke:return
    p=pd.concat(outputs,ignore_index=True);v=p[p.role=='oof'];t=p[p.role=='test'];th=c.threshold(v.actual,v.score)
    rows=[]
    for policy,threshold in [('fixed_20pct_predicted_return',.2),('pooled_oof',th)]:rows.append(dict(item=item,model='NeuralProphet',tag=tag,policy=policy,threshold=threshold,oof_ap=float(c.average_precision_score(v.actual,v.score)),price_mae=float((t.predicted_price-t.future_price).abs().mean()),**c.metrics(t.actual,t.score,threshold)))
    return rows
def main():
    a=argparse.ArgumentParser();a.add_argument('--smoke',action='store_true');a.add_argument('--epochs',type=int,default=50);a.add_argument('--tags',nargs='+',default=['price_only','price_ifs']);args=a.parse_args()
    f,groups=c.data(True);rows=[]
    for item in c.ITEMS[:1] if args.smoke else c.ITEMS:
        for tag in args.tags:
            out=work(f[f.item==item].copy(),item,tag,args.epochs,args.smoke)
            if out:rows.extend(out);pd.DataFrame(rows).to_csv(c.OUT/'neuralprophet_metrics.csv',index=False,encoding='utf-8-sig')
if __name__=='__main__':main()


