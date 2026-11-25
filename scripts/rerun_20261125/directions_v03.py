"""Frozen third-round experiments: mechanisms different from v01/v02.

No test-driven configuration changes, generated labels, or dropped test dates.
Run `prepare` before any model stage. All planned configurations and failures
are retained. Existing experiments remain unchanged.
"""
import argparse
import datetime
import hashlib
import json
import traceback
from pathlib import Path
import core as c
import numpy as np
import pandas as pd
import joblib
from scipy.special import expit
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import RBF,Matern,WhiteKernel,ConstantKernel
from sklearn.tree import DecisionTreeRegressor
import torch
import torch.nn.functional as F

SOURCE=c.OUT;OUT=SOURCE.with_name('rerun_20261125_v03')
ORIGINAL_PREDICT=c.predict
CURRENT={}
torch.set_num_threads(2)

def features():
    f,groups=c.data(True)
    f['relative_price_std_7']=f.price_std_7/f.price_mean_7
    f['relative_price_std_14']=f.price_std_14/f.price_mean_14
    f['relative_volume_std_7']=f.volume_std_7/f.volume_mean_7
    compact=[f'price_return_{k}' for k in [1,3,7,14]]+['price_vs_mean_7','relative_price_std_7','relative_price_std_14']+[f'volume_change_{k}' for k in [1,3,7,14]]+['volume_vs_mean_7','relative_volume_std_7','max_market_share','volume_hhi','year_sin','year_cos','dow_sin','dow_cos']
    bundles={item:dict(compact=compact,compact_ifs=compact+groups[item]['ifs_only'],full_ifs=groups[item]['ifs']) for item in c.ITEMS}
    return f.replace([np.inf,-np.inf],np.nan),bundles

def specs():
    rows=[]
    for item in c.ITEMS:
        for tag in ['compact','compact_ifs','full_ifs']:
            for v in [0,1]:rows.append(dict(item=item,stage='ebm',model='EBM',tag=tag,variant=v))
            for v in [0,1,2]:rows.append(dict(item=item,stage='kernel',model='SVM_RBF',tag=tag,variant=v))
        for tag in ['compact','compact_ifs']:
            for v in [0,1]:rows.append(dict(item=item,stage='gp',model='GaussianProcess',tag=tag,variant=v))
        for tag in ['compact_ifs','full_ifs']:
            for name in ['NGBoostNormal','NGBoostStudentT3','NGBoostBernoulli']:rows.append(dict(item=item,stage='distribution',model=name,tag=tag,variant=0))
            for v in [0,1,2]:rows.append(dict(item=item,stage='focal',model='XGBoostFocal',tag=tag,variant=v))
    return rows

def prepare():
    OUT.mkdir(exist_ok=True);f,bundles=features()
    protocol=dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),source_sha256=c.sha(SOURCE/'national_ifs.csv'),raw_sha256=c.sha(c.ROOT/'data/processed/target_items_daily_market.csv'),source=str(SOURCE),target='Endpoint price at seventh subsequent observed date >= current price * 1.2; unchanged',folds=c.FOLDS,test='2026H1; previously inspected retrospective period',selection='pooled past OOF AP, highest-threshold F1 tie-break; never test selection',planned_configurations=specs(),features=bundles,parameters=dict(EBM=dict(interactions=[0,3],outer_bags=4,max_rounds=800,validation_size=0,early_stopping_rounds=0,max_bins=64,min_samples_leaf=10,n_jobs=2),SVM_RBF=dict(C=[.1,1.,10.],gamma='scale',class_weight='balanced',probability=False),GaussianProcess=dict(kernels=['RBF','Matern1.5'],length_scale='sqrt(transformed_feature_count)',optimizer=None,max_iter_predict=50),NGBoost=dict(distributions=['Normal return regression','StudentT df=3 return regression','Bernoulli classification'],n_estimators=300,learning_rate=.03,base_depth=2,min_samples_leaf=10,natural_gradient=True,early_stopping_rounds=None),XGBoostFocal=dict(gamma=[0,1,2],positive_weight='min(training negatives/positives,20)',rounds=250,max_depth=3,eta=.03,reg_lambda=5,hessian_floor=1e-6)),rules=['No changing targets, test dates, raw values or event labels','No synthetic/oversampled observations','Imputation/scaling/feature transforms fit on fold training only','All failed configurations logged; no replacement under the same name','All new designs are retrospective after earlier test inspection, not new holdout evidence'],seed=c.SEED,runner_sha256=c.sha(Path(__file__)))
    path=OUT/'frozen_protocol.json'
    if path.exists():
        old=json.loads(path.read_text());assert old['planned_configurations']==protocol['planned_configurations'];assert old['features']==protocol['features'];assert old['parameters']==protocol['parameters'];assert old['source_sha256']==protocol['source_sha256'];assert old['runner_sha256']==protocol['runner_sha256'],'Code changed after protocol freeze; preserve this run and start a new version'
    else:c.writejson(path,protocol)
    print('FROZEN BEFORE EXPERIMENTS',len(protocol['planned_configurations']),c.sha(path),flush=True)

def focal_derivatives(margin,y,weights,gamma):
    value=torch.tensor(margin,dtype=torch.float64,requires_grad=True)
    truth=torch.tensor(y,dtype=torch.float64);weight=torch.tensor(weights,dtype=torch.float64)
    bce=F.binary_cross_entropy_with_logits(value,truth,reduction='none')
    loss=(weight*(1-torch.exp(-bce)).pow(gamma)*bce).sum()
    grad=torch.autograd.grad(loss,value,create_graph=True)[0]
    hessian=torch.autograd.grad(grad.sum(),value)[0]
    return grad.detach().numpy(),hessian.detach().numpy()

def validate_focal():
    margin=np.linspace(-3,3,12);y=np.arange(12)%2;weight=np.where(y==1,3.,1.)
    checks=[]
    for gamma in [0,1,2]:
        grad,hess=focal_derivatives(margin,y,weight,gamma)
        eps=1e-5;plus=focal_derivatives(margin+eps,y,weight,gamma)[0];minus=focal_derivatives(margin-eps,y,weight,gamma)[0]
        error=float(np.max(np.abs(hess-(plus-minus)/(2*eps))));assert error<1e-7
        if gamma==0:
            assert np.allclose(grad,weight*(expit(margin)-y));assert np.allclose(hess,weight*expit(margin)*(1-expit(margin)))
        checks.append(dict(gamma=gamma,max_finite_difference_hessian_error=error))
    c.writejson(OUT/'focal_derivative_verification.json',checks)

def predict(train,valid,cols,name,variant=0):
    assert train.future_date.max()<valid['경매일자'].min()
    stamp=hashlib.sha256(json.dumps(dict(config=CURRENT,train_origins=train['경매일자'].astype(str).tolist(),validation_origins=valid['경매일자'].astype(str).tolist()),sort_keys=True).encode()).hexdigest()[:20]
    base=OUT/'fits'/stamp;base.mkdir(parents=True,exist_ok=True)
    record=dict(**CURRENT,train_n=len(train),train_positive=int(train.spike_label.sum()),train_origin_min=str(train['경매일자'].min()),train_origin_max=str(train['경매일자'].max()),train_target_max=str(train.future_date.max()),valid_min=str(valid['경매일자'].min()),valid_max=str(valid['경매일자'].max()),validation_n=len(valid),features=cols,training_sha256=hashlib.sha256(pd.util.hash_pandas_object(train[cols+['spike_label','future_price']],index=True).values.tobytes()).hexdigest())
    c.writejson(base/'fit_protocol.json',record)
    y=train.spike_label.astype(int).to_numpy()
    if np.unique(y).size<2:
        score=np.full(len(valid),float(y.mean()));c.writejson(base/'constant.json',dict(reason='only one training class',value=float(y.mean())));return score
    if name=='EBM':
        from interpret.glassbox import ExplainableBoostingClassifier
        est=ExplainableBoostingClassifier(interactions=[0,3][variant],outer_bags=4,max_rounds=800,validation_size=0,early_stopping_rounds=0,max_bins=64,min_samples_leaf=10,n_jobs=2,random_state=c.SEED)
        weights=np.where(y==1,len(y)/(2*y.sum()),len(y)/(2*(len(y)-y.sum())))
        est.fit(train[cols],y,sample_weight=weights);score=est.predict_proba(valid[cols])[:,1]
        joblib.dump(est,base/'model.joblib')
        importance=pd.DataFrame(dict(term=est.term_names_,importance=est.term_importances()));importance.to_csv(base/'term_importance.csv',index=False)
    else:
        prep=make_pipeline(SimpleImputer(strategy='median',add_indicator=True),StandardScaler())
        a=prep.fit_transform(train[cols]);b=prep.transform(valid[cols]);joblib.dump(prep,base/'preprocessing.joblib')
        if name=='SVM_RBF':
            est=SVC(C=[.1,1.,10.][variant],kernel='rbf',gamma='scale',class_weight='balanced',probability=False,random_state=c.SEED)
            est.fit(a,y);score=est.decision_function(b)
        elif name=='GaussianProcess':
            length=np.sqrt(a.shape[1]);kernel=(RBF(length,length_scale_bounds='fixed') if variant==0 else Matern(length,length_scale_bounds='fixed',nu=1.5))
            kernel=ConstantKernel(1.,constant_value_bounds='fixed')*kernel+WhiteKernel(1e-4,noise_level_bounds='fixed')
            est=GaussianProcessClassifier(kernel=kernel,optimizer=None,max_iter_predict=50,n_jobs=2,random_state=c.SEED)
            est.fit(a,y);score=est.predict_proba(b)[:,1]
        elif name.startswith('NGBoost'):
            from ngboost import NGBRegressor,NGBClassifier
            from ngboost.distns import Normal,TFixedDf,Bernoulli
            options=dict(Base=DecisionTreeRegressor(max_depth=2,min_samples_leaf=10,random_state=c.SEED),n_estimators=300,learning_rate=.03,natural_gradient=True,verbose=False,random_state=c.SEED,early_stopping_rounds=None)
            if name=='NGBoostBernoulli':
                est=NGBClassifier(Dist=Bernoulli,**options)
                weights=np.where(y==1,len(y)/(2*y.sum()),len(y)/(2*(len(y)-y.sum())))
                est.fit(a,y,sample_weight=weights);score=est.predict_proba(b)[:,1]
            else:
                est=NGBRegressor(Dist=Normal if name=='NGBoostNormal' else TFixedDf,**options)
                returns=np.log(train.future_price.to_numpy()/train['가격_원kg'].to_numpy())
                assert np.isfinite(returns).all()
                est.fit(a,returns);dist=est.pred_dist(b)
                score=np.asarray(dist.sf(np.log(1.2)))
                pd.DataFrame(dist.params).to_csv(base/'predicted_return_distribution.csv',index=False)
        elif name=='XGBoostFocal':
            import xgboost as xgb
            weights=np.where(y==1,min((len(y)-y.sum())/y.sum(),20.),1.)
            def objective(margin,data):
                grad,hess=focal_derivatives(margin,data.get_label(),weights,variant)
                return grad.astype(np.float32),np.maximum(hess,1e-6).astype(np.float32)
            parameters=dict(objective='binary:logistic',base_score=float(y.mean()),max_depth=3,eta=.03,reg_lambda=5,subsample=.9,colsample_bytree=.8,tree_method='hist',seed=c.SEED,nthread=2,disable_default_eval_metric=1)
            est=xgb.train(parameters,xgb.DMatrix(a,label=y),num_boost_round=250,obj=objective)
            score=expit(est.predict(xgb.DMatrix(b),output_margin=True));est.save_model(base/'model.ubj')
            c.writejson(base/'focal_parameters.json',dict(gamma=variant,positive_weight=float(weights[y==1][0]),hessian_floor=1e-6))
        else:raise ValueError(name)
        if name!='XGBoostFocal':joblib.dump(est,base/'model.joblib')
    assert np.isfinite(score).all()
    if name!='SVM_RBF':assert np.all((score>=0)&(score<=1))
    c.writejson(base/'complete.json',dict(status='complete',score_type='uncalibrated decision margin' if name=='SVM_RBF' else 'event probability estimate',predictions=len(score)))
    return score

def run(stage):
    prepare();f,bundles=features();c.OUT=OUT;c.predict=predict
    if stage=='focal':validate_focal()
    rows=[];failures=[]
    for spec in [s for s in specs() if s['stage']==stage]:
        CURRENT.clear();CURRENT.update(spec)
        g=f[f['item']==spec['item']].copy();cols=bundles[spec['item']][spec['tag']]
        try:
            row=c.experiment(g,cols,spec['model'],spec['tag'],spec['variant']);row['stage']=stage;row['status']='complete';rows.append(row)
        except Exception as error:
            failures.append(dict(**spec,status='failed',error=str(error),traceback=traceback.format_exc()))
            print('FAILED',spec,str(error),flush=True)
        pd.DataFrame(rows).to_csv(OUT/(stage+'_metrics.csv'),index=False,encoding='utf-8-sig')
        c.writejson(OUT/(stage+'_failures.json'),failures)
    print('STAGE FINISHED',stage,'complete',len(rows),'failed',len(failures),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','ebm','kernel','gp','distribution','focal']);args=p.parse_args()
    if args.stage=='prepare':prepare()
    else:run(args.stage)
