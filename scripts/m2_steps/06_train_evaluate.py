"""Plan or fit/evaluate tabular event classifiers and a masked NeuralProphet AR comparator."""
import argparse,json,subprocess,sys,hashlib,datetime
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score,precision_score,recall_score,f1_score,accuracy_score
from workflow_common import ROOT,OUT,stage_dir,write_csv,write_json,write_text,require,load_legacy,cached_audit_status
MODELS=['LogisticRegression','RandomForest','ExtraTrees','HistGradientBoosting','NeuralProphet']

def metrics(y,score,threshold):
    y=np.asarray(y,dtype=int);score=np.asarray(score,dtype=float)
    if len(y)==0 or not np.isfinite(score).all():raise ValueError('Empty or invalid predictions')
    pred=score>=threshold
    return dict(n=len(y),positives=int(y.sum()),average_precision=average_precision_score(y,score) if y.sum() else np.nan,
        precision=precision_score(y,pred,zero_division=0),recall=recall_score(y,pred,zero_division=0),
        f1=f1_score(y,pred,zero_division=0),accuracy=accuracy_score(y,pred),alerts=int(pred.sum()),false_alerts=int(((y==0)&pred).sum()))

def read_frame(inputs,groups):
    origins=pd.read_csv(inputs/'origins.csv',parse_dates=['origin_date','target_date'])
    x=pd.read_csv(inputs/'tabular_features.csv')
    f=origins.merge(x,on=['sample_id','item'],validate='one_to_one')
    f['경매일자']=f.origin_date;f['future_date']=f.target_date;f['spike_label']=f.spike_label.astype('Int64')
    # Explicit allowlists are the only access path to X, even though f contains
    # future truth needed for evaluation and metadata for temporal splitting.
    forbidden={'sample_id','item','observation_index','spike_label','future_price','future_date','future_return','origin_date','target_date'}
    for configs in groups.values():
        for cols in configs.values():
            if set(cols)&forbidden:raise ValueError('Target or metadata in predictor list')
            if not set(cols)<=set(f):raise ValueError('Missing required model predictors')
    return f

def make_plan(out,inputs,frame,groups,args,m):
    import audit_temporal_oof as temporal
    plan=out/'plan';plan.mkdir(parents=True,exist_ok=True)
    write_json(plan/'modeling_plan.json',dict(task='per-commodity future event forecasting',
        target='P(t+7 national observations)/P(t)-1 >= .20',feature_groups=groups,
        classifiers={k:repr(v) for k,v in m.nat.model_definitions().items()},
        neuralprophet=dict(connected=True,epochs=args.epochs,n_lags=28,n_forecasts=7,learning_rate=.01,batch_size=64,
            input='price-only ds/y on observed index, not actual daily interpolation',seasonality=False,
            future_prices='masked after each rolling origin',score='predicted price/current price-1, not event probability',
            policies=['fixed predicted return>=.20','pooled OOF return-score F1 threshold when identifiable']),
        validation='2024Q4..2025Q4 expanding quarterly OOF, train label end before fold start',
        final_fit='price observations/train labels available by2025-12-31',test='2026 H1 previously inspected retrospective period',
        simple_references=['never alert','past7 observed return>=.20'],
        metrics=['AP','precision','recall','F1','accuracy','alerts','false_alerts','NP price MAE/MAPE'],
        probability_metrics='No Brier/logloss for NeuralProphet return scores',
        fit_requested=args.fit,selected_models=args.models,run_type='smoke' if args.smoke else 'full',
        information_comparison='NP price28lags and full tabular M1 input/objective differ; no architecture-only superiority claim'))
    counts=[]
    for item,g in frame.groupby('item'):
        for start,end,train,valid in temporal.folds(g):
            counts.append(dict(item=item,fold_start=start,fold_end=end,train_n=len(train),train_positive=int(train.spike_label.sum()),
                valid_n=len(valid),valid_positive=int(valid.spike_label.sum()),train_latest_target=train.future_date.max()))
    write_csv(plan/'oof_fold_counts.csv',pd.DataFrame(counts))
    write_csv(plan/'input_feature_dictionary.csv',pd.DataFrame([dict(item=i,feature_set=c,feature=f) for i,d in groups.items() for c,cols in d.items() for f in cols]))
    status=cached_audit_status();write_json(plan/'cached_audit_provenance.json',status)
    source=ROOT/'model_results/audit_fixed_data_oof/new_sources_metrics.csv'
    if source.exists():
        old=pd.read_csv(source);write_csv(plan/'previously_verified_baselines.csv',old[old.feature_set=='baseline'] if status['verified'] else old.iloc[:0])

def train_tabular(frame,groups,args,m,out):
    import audit_temporal_oof as temporal
    rows=[];tests=[];oof=[];estimators=m.nat.model_definitions()
    for item in args.items:
        f=frame[frame.item==item].copy();cols=groups[item][args.feature_set]
        for name in args.models:
            if name=='NeuralProphet':continue
            print('TRAIN',item,name,flush=True)
            def predict(a,b,c):return m.fit(estimators[name],name,a,c).predict_proba(b[c])[:,1]
            temporal.OOF.clear()
            y,s=temporal.pooled(f,cols,predict,dict(item=item,model=name,feature_set=args.feature_set))
            threshold=m.old.choose_threshold(y,s);_,_,tv,te=m.split(f)
            if args.smoke:te=te.head(3)
            score=predict(tv,te,cols)
            rows.append(dict(item=item,model=name,feature_set=args.feature_set,policy='pooled_oof',threshold=threshold,
                score_type='event_probability',valid_n=len(y),valid_positive=int(y.sum()),run_type='smoke' if args.smoke else 'full',
                **metrics(te.spike_label,score,threshold)))
            p=te[['sample_id','item','origin_date','target_date','spike_label']].copy()
            p['model']=name;p['score']=score;p['predicted']=(score>=threshold).astype(int);p['policy']='pooled_oof';p['threshold']=threshold
            tests.append(p);oof.extend(temporal.OOF)
    if oof:write_csv(out/'tabular_oof_predictions.csv',pd.concat(oof,ignore_index=True))
    return rows,tests

def train_np(frame,args,m,inputs,out):
    import audit_temporal_oof as temporal
    if not Path(args.np_python).is_file():raise FileNotFoundError('NeuralProphet interpreter missing; set --np-python or explicitly skip it')
    work=out/'neuralprophet';work.mkdir(parents=True,exist_ok=True);jobs=[]
    for idx,item in enumerate(args.items):
        f=frame[frame.item==item].copy()
        f=f[f.np_history_available.astype(bool)]
        for k,(start,end,train,valid) in enumerate(temporal.folds(f)):
            part=valid.head(2) if args.smoke else valid
            path=work/f'item{idx}_oof{k}_origins.csv';write_csv(path,part)
            jobs.append(dict(item=item,role='oof',fold_start=str(start.date()),fold_end=str(end.date()),
                train_end=str((start-pd.Timedelta(days=1)).date()),origins_csv=str(path),output_prefix=f'item{idx}_oof{k}'))
        _,_,_,test=m.split(f);part=test.head(3) if args.smoke else test
        path=work/f'item{idx}_test_origins.csv';write_csv(path,part)
        jobs.append(dict(item=item,role='test',train_end='2025-12-31',origins_csv=str(path),output_prefix=f'item{idx}_test'))
    protocol=work/'jobs.json';write_json(protocol,dict(jobs=jobs,smoke=args.smoke))
    subprocess.run([args.np_python,str(ROOT/'scripts/m2_steps/neuralprophet_adapter.py'),
        '--series',str(inputs/'neuralprophet_series.csv'),'--protocol-json',str(protocol),
        '--output-dir',str(work),'--epochs',str(args.epochs)],cwd=ROOT,check=True)
    parts=[];metas=[]
    for job in jobs:
        p=pd.read_csv(work/(job['output_prefix']+'_predictions.csv'));p['role']=job['role']
        if job['role']=='oof':p['fold_start']=job['fold_start'];p['fold_end']=job['fold_end']
        p['item']=job['item'];parts.append(p)
        meta=json.loads((work/(job['output_prefix']+'_metadata.json')).read_text(encoding='utf-8'))
        assert all(meta['leakage_checks'].values());metas.append(meta)
    allp=pd.concat(parts,ignore_index=True);write_csv(out/'neuralprophet_origin_predictions.csv',allp)
    write_json(out/'neuralprophet_fit_metadata.json',metas)
    rows=[];tests=[]
    for item in args.items:
        val=allp[(allp.item==item)&(allp.role=='oof')];test=allp[(allp.item==item)&(allp.role=='test')]
        policies=[('fixed_20pct_predicted_return',.20)]
        if val.actual.nunique()==2:policies.append(('pooled_oof',m.old.choose_threshold(val.actual.to_numpy(),val.score.to_numpy())))
        elif not args.smoke:raise ValueError('NP pooled OOF threshold has no identifiable two-class validation')
        for policy,threshold in policies:
            row=dict(item=item,model='NeuralProphet',feature_set='price28_autoregression',policy=policy,
                score_type='predicted_return_not_probability',threshold=threshold,valid_n=len(val),valid_positive=int(val.actual.sum()),
                run_type='smoke' if args.smoke else 'full',price_mae=float((test.predicted_price-test.future_price).abs().mean()),
                price_mape=float(((test.predicted_price-test.future_price).abs()/test.future_price).mean()),
                **metrics(test.actual,test.score,threshold))
            rows.append(row);p=test.rename(columns={'actual':'spike_label'}).copy()
            # The worker also has a spike_label column, so retain one canonical label.
            p=p.loc[:,~p.columns.duplicated()];p['policy']=policy;p['threshold']=threshold;p['predicted']=(p.score>=threshold).astype(int)
            tests.append(p)
    return rows,tests

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--fit',action='store_true')
    p.add_argument('--models',nargs='+',choices=MODELS,default=['LogisticRegression','ExtraTrees','NeuralProphet'])
    p.add_argument('--skip-neuralprophet',action='store_true')
    p.add_argument('--epochs',type=int,default=50)
    p.add_argument('--np-python',default=str(ROOT/'.venv-neuralprophet/Scripts/python.exe'))
    p.add_argument('--items',nargs='+',choices=['배추','무','양파','대파'],default=['배추','무','양파','대파'])
    p.add_argument('--feature-set',choices=['price_only','price_volume','m1_full'],default='m1_full')
    p.add_argument('--smoke',action='store_true',help='Fit/infer small integration-only cases, never a full performance result')
    args=p.parse_args(argv)
    if args.epochs<1:p.error('epochs must be >=1')
    if args.skip_neuralprophet:args.models=[k for k in args.models if k!='NeuralProphet']
    if not args.models:p.error('Select at least one model')
    if args.smoke and not args.fit:p.error('--smoke requires --fit')
    if args.smoke:args.items=args.items[:1]
    out=stage_dir('06_train_evaluate');inputs=OUT/'05_model_inputs'
    require(inputs/'input_contract.json','05_model_inputs')
    groups=json.loads((inputs/'feature_manifest.json').read_text(encoding='utf-8'))
    frame=read_frame(inputs,groups);m=load_legacy();make_plan(out,inputs,frame,groups,args,m)
    if not args.fit:
        write_text(out/'report.md','''# 06 학습·평가

현재 실행은 계획만 갱신했다. 기존 학습 결과를 새로 학습한 것으로 표현하지 않는다.
실제 실행: `python scripts/m2_steps/06_train_evaluate.py --fit`.
NeuralProphet도 기본 모델 목록에 연결돼 있고 별도 Python 환경을 사용한다.
표형 모델의 결측 대체·표준화는 각 OOF 학습 구간에서만 적합한다.
NP는 실제 관측 순번을 ds로 쓰고, 기준일 이후 y는 가린 채 +7가격을 예측한다.
NP 변화율은 확률이 아니므로 AP 순위·F1 등으로 평가하고 Brier/Logloss는 계산하지 않는다.
과거 시험기간을 다시 확인하는 후향적 비교이며 두 모델의 정보량/목적함수 차이도 남는다.
''')
        print('06 planning only; use --fit for actual models',flush=True);return
    execution=out/('smoke' if args.smoke else 'fit');execution.mkdir(parents=True,exist_ok=True)
    write_json(execution/'training_run_manifest.json',dict(status='running',run_type='smoke' if args.smoke else 'full',models=args.models,items=args.items,epochs=args.epochs))
    rows,pred=train_tabular(frame,groups,args,m,execution)
    if 'NeuralProphet' in args.models:
        a,b=train_np(frame,args,m,inputs,execution);rows.extend(a);pred.extend(b)
    result=pd.DataFrame(rows);write_csv(execution/'metrics.csv',result)
    write_csv(execution/'predictions.csv',pd.concat(pred,ignore_index=True))
    write_json(execution/'training_run_manifest.json',dict(status='completed',run_type='smoke' if args.smoke else 'full',
        fit_executed=True,models=args.models,items=args.items,epochs=args.epochs,feature_set=args.feature_set,
        benchmark_eligible=not args.smoke,neuralprophet_connected='NeuralProphet' in args.models,
        input_sha256={f:hashlib.sha256((inputs/f).read_bytes()).hexdigest() for f in ['origins.csv','tabular_features.csv','neuralprophet_series.csv','feature_manifest.json']},
        metrics_rows=len(result),predictions_saved=True,completed_utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
    write_text(execution/'report.md',('통합 연결 확인용 부분 실행이다. 성능 비교에 사용하지 않는다.\n' if args.smoke else '동일 관측 타깃의 후향적 학습·평가 실행.\n')+
        '표형 모델은 OOF 학습 구간별 전처리, NeuralProphet은 미래 y 마스킹을 사용한다. NP 점수는 가격 변화율이며 확률이 아니다.\n')
    print(result[['item','model','policy','n','f1']].to_string(index=False),flush=True)

if __name__=='__main__':main()
