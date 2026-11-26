"""Complete paper Tables 4.1/4.2 with frozen, matched four-model controls.

Read old results only; train 40 missing configurations into a new dated folder.
No overwrite of the 2026-11-25 results or historical M1 table.
"""
from pathlib import Path
import argparse,datetime,json,hashlib,time
import numpy as np
import pandas as pd
import joblib
import core as c

SOURCE=c.ROOT/'model_results/rerun_20261125_v01'
OUT=c.ROOT/'model_results/paper_tables_20261126_v01'
OUT.mkdir(exist_ok=True,parents=True)
MODELS=['LogisticRegression','RandomForest','ExtraTrees','HistGradientBoosting']
TAGS=['price_only','price_volume','m1_full','origin_weather','ifs','imports','reports','combined']
CURRENT={}
def load(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def specs():return [dict(item=item,model=model,tag=tag,variant=0) for item in c.ITEMS for model in MODELS[1::2] for tag in ['price_only','price_volume','origin_weather','imports','reports']]
def prepare():
    assert MODELS[1::2]==['RandomForest','HistGradientBoosting'] and len(specs())==40
    p=dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),script_sha256=c.sha(__file__),source_sha256=c.sha(SOURCE/'national_ifs.csv'),groups_sha256=c.sha(SOURCE/'groups.json'),
        existing_metrics_sha256=c.sha(SOURCE/'all_metrics.csv'),specifications=specs(),folds=c.FOLDS,
        rules=['Existing results read only; same fixed variant0 controls, target +7 observations/+20%, test dates and groups',
               'No test tuning or early stopping; pooled past OOF AP for selection, pooled OOF F1 for thresholds, highest tie',
               'Train target dates before next validation start, expanding training from data start',
               'Models and numerical settings are original core.model variant0; no new hyperparameter search',
               'Retrospective after repeated test inspection; cannot be dated as an M1/M2-time experiment'],
        parameters=dict(RandomForest=dict(n_estimators=500,min_samples_leaf=5,max_features='sqrt',class_weight='balanced_subsample'),
            HistGradientBoosting=dict(max_iter=250,max_leaf_nodes=15,learning_rate=.05,l2_regularization=1.,class_weight='balanced'),
            imputation='training median, add_indicator=True',random_seed=c.SEED))
    path=OUT/'protocol.json'
    if path.exists():assert load(path)['script_sha256']==p['script_sha256']
    else:c.writejson(path,p)
    print('FROZEN',len(specs()),flush=True)
def predict(train,valid,cols,name,variant=0):
    stamp=hashlib.sha256(json.dumps(dict(config=CURRENT,first=str(valid['경매일자'].min())),sort_keys=True).encode()).hexdigest()[:16]
    folder=OUT/'fits'/stamp;folder.mkdir(parents=True,exist_ok=True)
    est=c.model(name,variant);est.fit(train[cols],train.spike_label.astype(int));score=est.predict_proba(valid[cols])[:,1]
    joblib.dump(est,folder/'model.joblib');np.save(folder/'predictions.npy',score)
    c.writejson(folder/'record.json',dict(config=CURRENT,cols=cols,train_n=len(train),valid_n=len(valid),train_max_target=str(train.future_date.max()),valid_min=str(valid['경매일자'].min()),valid_max=str(valid['경매일자'].max()),
        training_sha256=hashlib.sha256(pd.util.hash_pandas_object(train[cols+['spike_label']],index=False).values.tobytes()).hexdigest(),model_sha256=c.sha(folder/'model.joblib')))
    return score
def run(model):
    prepare();p=load(OUT/'protocol.json');assert p['source_sha256']==c.sha(SOURCE/'national_ifs.csv')
    f=pd.read_csv(SOURCE/'national_ifs.csv',parse_dates=['경매일자','future_date']);groups=load(SOURCE/'groups.json')
    c.OUT=OUT;c.predict=predict;rows=[]
    for s in specs():
        if s['model']!=model:continue
        CURRENT.clear();CURRENT.update(s)
        rows.append(c.experiment(f[f.item==s['item']].copy(),groups[s['item']][s['tag']],s['model'],s['tag']))
        pd.DataFrame(rows).to_csv(OUT/(model+'_new_metrics.csv'),index=False)
    print('DONE',model,len(rows),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','RandomForest','HistGradientBoosting']);args=parser.parse_args()
    if args.stage=='prepare':prepare()
    else:run(args.stage)
