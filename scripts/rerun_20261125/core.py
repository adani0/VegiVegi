import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMBA_NUM_THREADS']:os.environ[k]='2'
from pathlib import Path
import sys,json,hashlib,time,datetime,platform,argparse,traceback
STAGE=Path(__file__).parent;sys.path.insert(0,str(STAGE/'tabular_deps'));sys.path.insert(0,str(STAGE/'legacy'));sys.path.append(str(STAGE/'np_pure_deps'))
import numpy as np,pandas as pd
from sklearn.base import clone
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier,ExtraTreesClassifier,HistGradientBoostingClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import average_precision_score,precision_score,recall_score,f1_score,accuracy_score,precision_recall_curve
from threadpoolctl import threadpool_limits
import run_m1_ordered as m
ROOT=m.ROOT;OUT=ROOT/os.environ.get('AGRI_RUN_OUT','model_results/rerun_20261125_v01');OUT.mkdir(parents=True,exist_ok=True)
m.OUT=OUT/'data_audit';m.OUT.mkdir(exist_ok=True)
ITEMS=['배추','무','양파','대파'];SEED=20261125
FOLDS=[('2024-10-01','2024-12-31'),('2025-01-01','2025-03-31'),('2025-04-01','2025-06-30'),('2025-07-01','2025-09-30'),('2025-10-01','2025-12-31')]
MAP={'배추':['Hongcheon','Haenam'],'무':['Hongcheon','Jeju'],'양파':['Muan','Changnyeong'],'대파':['Pyeongchang','Jindo','Sinan']}

def writejson(path,obj):Path(path).write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=str),encoding='utf-8')
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def threshold(y,s):
    if len(np.unique(y))<2:return float(np.nextafter(np.max(s),np.inf))
    p,r,t=precision_recall_curve(y,s);f=2*p[:-1]*r[:-1]/np.maximum(p[:-1]+r[:-1],1e-12)
    return float(t[np.flatnonzero(np.isclose(f,np.max(f)))[-1]])
def metrics(y,s,t):
    y=np.asarray(y,int);s=np.asarray(s,float);assert np.isfinite(s).all();p=s>=t
    return dict(n=len(y),positives=int(y.sum()),prevalence=float(y.mean()),average_precision=float(average_precision_score(y,s)) if y.sum() else None,precision=float(precision_score(y,p,zero_division=0)),recall=float(recall_score(y,p,zero_division=0)),f1=float(f1_score(y,p,zero_division=0)),accuracy=float(accuracy_score(y,p)),alerts=int(p.sum()),false_alerts=int(((y==0)&p).sum()))
def frame_base():
    clean,n=m.prepare();frames=[];groups={}
    previous=pd.read_csv(ROOT/'model_results/audit_fixed_data_oof/national_joined.csv',parse_dates=['경매일자'])
    importf=pd.read_csv(ROOT/'data/imports/vegetable_import_features_monthly.csv',parse_dates=['수입통계_가용일'])
    observed=pd.read_csv(ROOT/'data/current_session/weather/region_observed.csv',parse_dates=['date'])
    for item in ITEMS:
        f,g=m.features(n[n['품목명']==item].copy());f['item']=item;f['observation_index']=np.arange(len(f))
        old=previous[previous['item']==item] if 'item' in previous else previous[previous['품목명']==item]
        reports=[c for c in old if c.startswith('report_')]
        keep=['경매일자']+reports+(['available_date'] if 'available_date' in old else [])
        f=f.merge(old[keep],on='경매일자',how='left',validate='one_to_one')
        o=observed[observed.region.isin(MAP[item])];oc=[c for c in o if c.endswith('_prev3') or c=='rain_prev3_sum']
        o=o.groupby('date')[oc].mean().add_prefix('origin_').reset_index().rename(columns={'date':'경매일자'})
        f=f.merge(o,on='경매일자',how='left',validate='one_to_one')
        imports=importf[importf['품목명']==item].sort_values('수입통계_가용일');ic=[c for c in imports if c not in ['품목명','통계기준월','수입통계_가용일']]
        f=pd.merge_asof(f.sort_values('경매일자'),imports[['수입통계_가용일']+ic],left_on='경매일자',right_on='수입통계_가용일',direction='backward')
        assert (f['수입통계_가용일']<=f['경매일자']).all()
        g['origin_weather']=g['m1_full']+[c for c in f if c.startswith('origin_')]
        g['imports']=g['m1_full']+ic;g['reports']=g['m1_full']+reports
        f['report_available']=f.get('available_date',pd.Series(index=f.index,dtype=object)).notna().astype(int)
        g['reports']+=['report_available'];groups[item]=g;frames.append(f)
    data=pd.concat(frames,ignore_index=True);data.to_csv(OUT/'national_base.csv',index=False,encoding='utf-8-sig');clean.to_csv(OUT/'clean_markets.csv',index=False,encoding='utf-8-sig');n.to_csv(OUT/'national_prices.csv',index=False,encoding='utf-8-sig');writejson(OUT/'base_groups.json',groups)
    writejson(OUT/'data_manifest.json',dict(raw_sha256=sha(ROOT/'data/processed/target_items_daily_market.csv'),old_report_sha256=sha(ROOT/'model_results/audit_fixed_data_oof/national_joined.csv'),created=datetime.datetime.now(datetime.timezone.utc).isoformat(),raw_rows=len(clean)+4,clean_rows=len(clean),national_rows=len(data),root=str(ROOT)))
    print('PREPARED',len(data),flush=True)
def attach_ifs():
    f=pd.read_csv(OUT/'national_base.csv',parse_dates=['경매일자','future_date']);groups=json.loads((OUT/'base_groups.json').read_text(encoding='utf-8'))
    fc=pd.read_csv(OUT/'ifs_region_forecasts.csv',parse_dates=['origin_date']);frames=[]
    for item in ITEMS:
        g=f[f.item==item].copy();a=fc[fc.region.isin(MAP[item])].groupby(['origin_date','lead'])[['rain_mm','temp_c']].mean().unstack('lead')
        a.columns=[f'ifs_{v}_d{k}' for v,k in a.columns];a=a.reset_index().rename(columns={'origin_date':'경매일자'})
        g=g.merge(a,on='경매일자',how='left',validate='one_to_one');cols=[c for c in g if c.startswith('ifs_')]
        g['ifs_available']=g[cols].notna().all(axis=1).astype(int);cols+=['ifs_available'];groups[item]['ifs']=groups[item]['m1_full']+cols
        groups[item]['weather_imports']=list(dict.fromkeys(groups[item]['origin_weather']+cols+[c for c in groups[item]['imports'] if c not in groups[item]['m1_full']]))
        groups[item]['combined']=list(dict.fromkeys(groups[item]['weather_imports']+[c for c in groups[item]['reports'] if c not in groups[item]['m1_full']]))
        groups[item]['ifs_only']=cols
        frames.append(g)
    f=pd.concat(frames,ignore_index=True);f.to_csv(OUT/'national_ifs.csv',index=False,encoding='utf-8-sig');writejson(OUT/'groups.json',groups)
    f.groupby('item').agg(days=('item','size'),ifs_available=('ifs_available','sum')).to_csv(OUT/'ifs_coverage.csv');print('IFS JOIN',len(f),flush=True)
def data(ifs=True):return pd.read_csv(OUT/('national_ifs.csv' if ifs else 'national_base.csv'),parse_dates=['경매일자','future_date']),json.loads((OUT/('groups.json' if ifs else 'base_groups.json')).read_text(encoding='utf-8'))
def model(name,variant=0):
    cw='balanced' if variant==0 else None
    if name=='LogisticRegression':return make_pipeline(SimpleImputer(strategy='median',add_indicator=True),StandardScaler(),LogisticRegression(C=1 if variant<2 else .1,max_iter=2000,class_weight=cw,random_state=SEED))
    if name=='RandomForest':return make_pipeline(SimpleImputer(strategy='median',add_indicator=True),RandomForestClassifier(n_estimators=500,min_samples_leaf=5,max_features='sqrt',class_weight='balanced_subsample',n_jobs=4,random_state=SEED))
    if name=='ExtraTrees':return make_pipeline(SimpleImputer(strategy='median',add_indicator=True),ExtraTreesClassifier(n_estimators=500,min_samples_leaf=4,max_features='sqrt',class_weight=cw,n_jobs=4,random_state=SEED))
    if name=='HistGradientBoosting':return make_pipeline(SimpleImputer(strategy='median',add_indicator=True),HistGradientBoostingClassifier(max_iter=250,max_leaf_nodes=15,learning_rate=.05,l2_regularization=1.,class_weight=cw,random_state=SEED))
    if name=='CatBoost':
        from catboost import CatBoostClassifier
        return make_pipeline(SimpleImputer(strategy='median',add_indicator=True),CatBoostClassifier(iterations=350,depth=4 if variant==0 else 3,learning_rate=.04,l2_leaf_reg=5,auto_class_weights='Balanced' if variant==0 else None,loss_function='Logloss',verbose=False,thread_count=4,random_seed=SEED,allow_writing_files=False))
    if name=='LightGBM':
        from lightgbm import LGBMClassifier
        return make_pipeline(SimpleImputer(strategy='median',add_indicator=True),LGBMClassifier(n_estimators=250,num_leaves=7 if variant==0 else 15,min_child_samples=20,learning_rate=.03,reg_lambda=5,class_weight=cw,verbosity=-1,n_jobs=4,random_state=SEED))
    if name=='XGBoost':
        from xgboost import XGBClassifier
        return make_pipeline(SimpleImputer(strategy='median',add_indicator=True),XGBClassifier(n_estimators=300,max_depth=3 if variant==0 else 2,learning_rate=.03,subsample=.9,colsample_bytree=.8,reg_lambda=5,objective='binary:logistic',eval_metric='logloss',tree_method='hist',n_jobs=4,random_state=SEED))
    raise KeyError(name)
def predict(train,valid,cols,name,variant=0):
    y=train.spike_label.astype(int)
    if y.nunique()<2:return np.full(len(valid),float(y.mean()))
    if name=='TabPFN':
        from tabpfn import TabPFNClassifier
        imp=SimpleImputer(strategy='median',add_indicator=True);x=imp.fit_transform(train[cols]);z=imp.transform(valid[cols])
        import torch
        torch.set_num_threads(4)
        est=TabPFNClassifier(n_estimators=4,device=os.environ.get('AGRI_TABPFN_DEVICE','cpu'),random_state=SEED,n_jobs=2)
        est.fit(x,y.to_numpy());return est.predict_proba(z)[:,1]
    if name in ['CatBoostVolumeWeighted','CatBoostRecent90','CatBoostRecent180','CatBoostRecent365']:
        est=model('CatBoost',0)
        if name=='CatBoostVolumeWeighted':weight=train['거래물량_kg']/train.groupby('경매일자')['거래물량_kg'].transform('sum')
        else:
            half=int(name.replace('CatBoostRecent',''));age=(train['경매일자'].max()-train['경매일자']).dt.days
            weight=np.power(.5,age/half)
        weight=np.asarray(weight);weight=weight/weight.mean()
        est.fit(train[cols],y,catboostclassifier__sample_weight=weight);return est.predict_proba(valid[cols])[:,1]
    if name=='ConditionalLogistic':
        def prob(a,b,target):
            if len(a)==0:return np.full(len(b),float(y.mean()))
            yy=a[target].astype(int)
            if yy.nunique()<2:return np.full(len(b),float(yy.mean()))
            est=make_pipeline(SimpleImputer(strategy='median',add_indicator=True),StandardScaler(),LogisticRegression(C=.5,max_iter=2000,random_state=SEED))
            est.fit(a[cols],yy);return est.predict_proba(b[cols])[:,1]
        state=train.intermediate_state.astype(int);pi=prob(train,valid,'intermediate_state')
        return (1-pi)*prob(train[state==0],valid,'spike_label')+pi*prob(train[state==1],valid,'spike_label')
    if name in ['QuantileForest','CatBoostQuantile']:
        imp=SimpleImputer(strategy='median',add_indicator=True);x=imp.fit_transform(train[cols]);z=imp.transform(valid[cols]);target=np.log(train.future_price.to_numpy()/train['가격_원kg'].to_numpy())
        quantiles=np.array([.01,.05,.1,.2,.3,.4,.5,.6,.7,.8,.9,.95,.99])
        if name=='QuantileForest':
            from quantile_forest import RandomForestQuantileRegressor
            est=RandomForestQuantileRegressor(n_estimators=300,min_samples_leaf=5,max_features=.8,n_jobs=4,random_state=SEED)
            est.fit(x,target);pred=est.predict(z,quantiles=quantiles.tolist())
        else:
            from catboost import CatBoostRegressor
            est=CatBoostRegressor(iterations=350,depth=4,learning_rate=.04,l2_leaf_reg=5,loss_function='MultiQuantile:alpha='+','.join(map(str,quantiles)),verbose=False,thread_count=4,random_seed=SEED,allow_writing_files=False)
            est.fit(x,target);pred=est.predict(z)
        pred=np.sort(pred,axis=1)
        return np.array([1-np.interp(np.log(1.2),q,quantiles,left=0,right=1) for q in pred])
    est=model(name,variant);est.fit(train[cols],y);return est.predict_proba(valid[cols])[:,1]
def slices(f):
    u=f[f.spike_label.notna()]
    for start,end in FOLDS:
        a=u[(u['경매일자']<start)&(u.future_date<start)];b=u[(u['경매일자']>=start)&(u.future_date<=end)]
        if not len(a) or not len(b):continue
        assert a.future_date.max()<b['경매일자'].min();yield start,a,b
def experiment(f,cols,name,tag,variant=0,h=7,tau=.2,scope='national'):
    identity=dict(tag=tag,model=name,variant=variant,item=str(f.item.iloc[0]),h=h,tau=tau,scope=scope)
    if name=='TabPFN':identity['device']=os.environ.get('AGRI_TABPFN_DEVICE','cpu')
    if any(x.startswith('ifs_') for x in cols):identity['ifs_input_sha256']=hashlib.sha256(f[[x for x in cols if x.startswith('ifs_')]].to_numpy(dtype=float).tobytes()).hexdigest()
    key=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:16];folder=OUT/'experiments_v2'/key;folder.mkdir(parents=True,exist_ok=True)
    if (folder/'metrics.json').exists():return json.loads((folder/'metrics.json').read_text(encoding='utf-8'))
    oof=[];clock=time.time();reused=None
    verified=OUT/'final_data_verification.json'
    if verified.exists() and json.loads(verified.read_text()).get('training_ifs_identical_to_provisional') and 'ifs_input_sha256' in identity:
        for previous in (OUT/'experiments_v2').glob('*/metrics.json'):
            old=json.loads(previous.read_text(encoding='utf-8'))
            if all(old.get(k)==v for k,v in identity.items() if k!='ifs_input_sha256') and old.get('ifs_input_sha256')!=identity['ifs_input_sha256']:
                oof=pd.read_csv(previous.parent/'oof.csv',parse_dates=['경매일자','future_date']);assert pd.to_datetime(oof['경매일자']).max()<pd.Timestamp('2026-01-01');reused=str(previous.parent.name);break
    for start,a,b in ([] if reused else slices(f)):
        if tag=='exclude_origin_low_markets':a=a[a['참여시장수']>=20];b=b[b['참여시장수']>=20]
        if tag=='exclude_origin_low_volume':
            cut=a['거래물량_kg'].quantile(.05);a=a[a['거래물량_kg']>=cut];b=b[b['거래물량_kg']>=cut]
        with threadpool_limits(limits=2):s=predict(a,b,cols,name,variant)
        keep=['경매일자','future_date','spike_label']+[x for x in ['commodity','market_name'] if x in b]
        p=b[keep].copy();p['score']=s;p['fold_start']=start;p['train_max_target']=str(a.future_date.max());oof.append(p)
    if not reused:oof=pd.concat(oof,ignore_index=True)
    th=threshold(oof.spike_label.astype(int),oof.score)
    train=f[f.spike_label.notna()&(f['경매일자']<='2025-12-31')&(f.future_date<='2025-12-31')];test=f[f.spike_label.notna()&(f['경매일자']>='2026-01-01')]
    if tag=='exclude_origin_low_markets':train=train[train['참여시장수']>=20];test=test[test['참여시장수']>=20]
    if tag=='exclude_origin_low_volume':
        cut=train['거래물량_kg'].quantile(.05);train=train[train['거래물량_kg']>=cut];test=test[test['거래물량_kg']>=cut]
    assert train.future_date.max()<test['경매일자'].min();assert oof['경매일자'].max()<pd.Timestamp('2026-01-01')
    with threadpool_limits(limits=2):score=predict(train,test,cols,name,variant)
    keep=['경매일자','future_date','spike_label']+[x for x in ['commodity','market_name'] if x in test]
    p=test[keep].copy();p['score']=score;p['threshold']=th;p['predicted']=(score>=th).astype(int)
    for k,v in identity.items():p[k]=v;oof[k]=v
    row=dict(**identity,threshold=th,oof_n=len(oof),oof_positives=int(oof.spike_label.sum()),oof_ap=float(average_precision_score(oof.spike_label.astype(int),oof.score)),features=len(cols),seconds=time.time()-clock,reused_verified_oof_from=reused,**metrics(test.spike_label,score,th))
    oof.to_csv(folder/'oof.csv',index=False);p.to_csv(folder/'test.csv',index=False);writejson(folder/'metrics.json',row);writejson(folder/'feature_columns.json',cols)
    print('DONE',identity,'AP',round(row['average_precision'] or 0,3),'F1',round(row['f1'],3),flush=True);return row
def run_suite(stage):
    f,groups=data(stage not in ['baseline','newmodels_early']);rows=[]
    if stage=='baseline':specs=[(tag,name,0) for tag in ['price_only','price_volume','m1_full'] for name in ['LogisticRegression','ExtraTrees']]+[('m1_full',name,0) for name in ['RandomForest','HistGradientBoosting']]
    elif stage=='external':specs=[(tag,name,0) for tag in ['origin_weather','imports','reports','ifs','weather_imports','combined'] for name in ['LogisticRegression','ExtraTrees']]+[(tag,name,0) for tag in ['ifs','combined'] for name in ['RandomForest','HistGradientBoosting']]
    elif stage=='newmodels_early':specs=[('m1_full',name,v) for name in ['CatBoost','LightGBM','XGBoost'] for v in [0,1]]+[('m1_full','LogisticRegression',1),('m1_full','ExtraTrees',1)]
    elif stage=='newmodels':specs=[(tag,name,v) for tag in ['m1_full','ifs','combined'] for name in ['CatBoost','LightGBM','XGBoost'] for v in [0,1]]+[('m1_full','LogisticRegression',1),('m1_full','ExtraTrees',1)]
    elif stage=='distribution':specs=[(tag,name,0) for tag in ['m1_full','ifs','combined'] for name in ['QuantileForest','CatBoostQuantile']]
    elif stage=='state':specs=[(tag,'ConditionalLogistic',0) for tag in ['m1_full','ifs','combined']]
    elif stage=='tabpfn':specs=[(tag,'TabPFN',0) for tag in ['m1_full','ifs','combined']]
    elif stage=='recent':specs=[('ifs',name,0) for name in ['CatBoostRecent90','CatBoostRecent180','CatBoostRecent365']]
    else:raise ValueError(stage)
    for item in ITEMS:
        g=f[f.item==item].copy()
        if stage=='state':g['intermediate_state']=(g['가격_원kg'].shift(-3)>g['가격_원kg']).astype(int)
        for tag,name,v in specs:
            rows.append(experiment(g,groups[item][tag],name,tag,v));pd.DataFrame(rows).to_csv(OUT/f'{stage}_metrics.csv',index=False,encoding='utf-8-sig')
def sensitivity():
    f,groups=data(True);rows=[]
    for item in ITEMS:
        a=f[f.item==item].sort_values('경매일자').copy()
        for h in [3,7,14,28]:
            for tau in [.1,.15,.2]:
                g=a.copy();g['future_price']=g['가격_원kg'].shift(-h);g['future_date']=g['경매일자'].shift(-h);g['spike_label']=np.where(g.future_price.notna(),(g.future_price/g['가격_원kg']-1>=tau).astype(float),np.nan)
                for name in ['LogisticRegression']+(['CatBoost'] if tau==.2 else []):
                    rows.append(experiment(g,groups[item]['ifs'],name,'horizon_threshold',0,h,tau))
        for quality in ['low_markets','low_volume']:
            # Origin-only removal: target calendar/prices remain unchanged.
            g=a.copy()
            for name in ['LogisticRegression','CatBoost']:rows.append(experiment(g,groups[item]['ifs'],name,'exclude_origin_'+quality))
        pd.DataFrame(rows).to_csv(OUT/'sensitivity_metrics.csv',index=False,encoding='utf-8-sig')
def summarize():
    tables=[pd.read_csv(OUT/(stage+'_metrics.csv')) for stage in ['baseline','external','newmodels','distribution','state','tabpfn','recent','pooled','sensitivity','geography','supplement'] if (OUT/(stage+'_metrics.csv')).exists()]
    d=pd.concat(tables,ignore_index=True).drop_duplicates(subset=['scope','h','tau','item','tag','model','variant'],keep='last');d.to_csv(OUT/'all_metrics.csv',index=False,encoding='utf-8-sig')
    group=['scope','h','tau','item','tag','model'];selected=d.loc[d.groupby(group,dropna=False).oof_ap.idxmax()]
    selected.to_csv(OUT/'selected_by_oof.csv',index=False,encoding='utf-8-sig')
    selected.groupby(['scope','h','tau','tag','model'])[['average_precision','precision','recall','f1','accuracy','oof_ap']].mean().to_csv(OUT/'macro_summary.csv')
    print('SUMMARY',len(d),'configurations',flush=True)
def pooled():
    f,groups=data(True);f['commodity']=f.item
    for item in ITEMS:f['crop_'+item]=(f.item==item).astype(int)
    f['item']='ALL';rows=[]
    for tag in ['m1_full','ifs','combined']:
        cols=list(dict.fromkeys(sum([groups[i][tag] for i in ITEMS],[])))+['crop_'+i for i in ITEMS]
        for name in ['LogisticRegression','ExtraTrees','CatBoost']:
            rows.append(experiment(f,cols,name,tag,scope='national_pooled'));pd.DataFrame(rows).to_csv(OUT/'pooled_metrics.csv',index=False,encoding='utf-8-sig')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','attach_ifs','baseline','external','newmodels','newmodels_early','distribution','state','tabpfn','recent','pooled','sensitivity','summarize']);a=p.parse_args()
    {'prepare':frame_base,'attach_ifs':attach_ifs,'baseline':lambda:run_suite('baseline'),'external':lambda:run_suite('external'),'newmodels':lambda:run_suite('newmodels'),'newmodels_early':lambda:run_suite('newmodels_early'),'distribution':lambda:run_suite('distribution'),'state':lambda:run_suite('state'),'tabpfn':lambda:run_suite('tabpfn'),'recent':lambda:run_suite('recent'),'pooled':pooled,'sensitivity':sensitivity,'summarize':summarize}[a.stage]()



