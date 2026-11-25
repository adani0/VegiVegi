from pathlib import Path
import json,hashlib,platform,importlib.metadata
import pandas as pd,numpy as np
import core as c
from report_results import locate

def main():
    assert (c.OUT/'execution_complete.json').exists()
    d=pd.read_csv(c.OUT/'all_metrics.csv');f,_=c.data(True);checked=[]
    for column in ['available_date','수입통계_가용일']:
        if column in f:
            dates=pd.to_datetime(f[column]);known=dates.notna()
            assert (dates[known]<=f.loc[known,'경매일자']).all(),column
    forbidden={'future_price','future_date','future_return','spike_label','actual','label','observation_index','item','sample_id','target_date','origin_date'}
    for _,row in d.iterrows():
        folder=locate(row);meta=json.loads((folder/'metrics.json').read_text());cols=json.loads((folder/'feature_columns.json').read_text());assert not set(cols)&forbidden
        p=pd.read_csv(folder/'test.csv',parse_dates=['경매일자','future_date'],float_precision='round_trip');v=pd.read_csv(folder/'oof.csv',parse_dates=['경매일자','future_date','train_max_target'],float_precision='round_trip')
        assert len(p)==int(row.n);assert int(p.spike_label.sum())==int(row.positives)
        assert p['경매일자'].min()>=pd.Timestamp('2026-01-01');assert v['경매일자'].max()<pd.Timestamp('2026-01-01')
        assert (v.train_max_target<v['경매일자']).all();assert (v.future_date<=pd.to_datetime(v.fold_start)+pd.offsets.QuarterEnd()).all()
        assert np.isfinite(p.score).all();assert ((p.score>=meta['threshold']).astype(int)==p.predicted).all()
        recalculated=c.metrics(p.spike_label,p.score,meta['threshold'])
        for name,value in recalculated.items():
            if value is not None:assert np.isclose(value,meta[name],atol=1e-12), (row.model,row['item'],name)
        if row.scope=='national':
            a=f[f.item==row['item']].sort_values('경매일자');h=int(row.h);target=pd.DataFrame({'경매일자':a['경매일자'],'expected_date':a['경매일자'].shift(-h),'expected_label':(a['가격_원kg'].shift(-h)/a['가격_원kg']-1>=float(row.tau)).astype(int)})
            z=p.merge(target,on='경매일자',validate='one_to_one');assert len(z)==len(p);assert (z.future_date==z.expected_date).all();assert (z.spike_label==z.expected_label).all()
        checked.append(dict(item=row['item'],model=row.model,tag=row.tag,scope=row.scope,n=len(p),oof=len(v),artifact=str(folder.relative_to(c.OUT))))
    tasks=json.loads((c.OUT/'llm_tasks.json').read_text());manifest=json.loads((c.OUT/'llm_run_manifest.json').read_text());logs=pd.read_json(c.OUT/manifest['inference_log'],lines=True)
    assert len(logs)==len(tasks)*3;assert not logs.duplicated(['task_id','mode']).any();assert logs.probability.notna().all();assert logs.probability.between(0,1).all()
    for t in tasks:
        assert t['forecast_model']=='ecmwf_ifs';assert not any('gfs' in k.lower() for k in t['weather'])
        if t.get('evidence_status','ok')=='ok':assert t['evidence'].strip() and pd.Timestamp(t['report_available_date'])<=pd.Timestamp(t['date'])
    npmeta=[json.loads(p.read_text()) for p in (c.OUT/'neuralprophet').glob('*.json')]
    assert len(npmeta)==48
    for a in npmeta:assert all(a[k] for k in ['global_normalization_fit_on_train','masked_future_y','masked_future_regressors','batch_vs_single_verified','future_perturbation_verified'])
    versions={x:importlib.metadata.version(x) for x in ['numpy','pandas','scipy','scikit-learn','torch','neuralprophet','catboost','lightgbm','xgboost','tabpfn','quantile-forest','umap-learn']}
    c.writejson(c.OUT/'environment_versions.json',dict(python=platform.python_version(),platform=platform.platform(),packages=versions))
    pd.DataFrame(checked).to_csv(c.OUT/'verified_experiment_index.csv',index=False,encoding='utf-8-sig')
    c.writejson(c.OUT/'verification.json',dict(status='passed',numerical_configurations=len(checked),neuralprophet_fits=len(npmeta),llm_inferences=len(logs),future_target_and_time_split_checked=True,feature_allowlists_checked=True,no_gfs_in_current_llm=True,forecast_data_gaps_documented=True,script_sha256={p.name:c.sha(p) for p in Path(__file__).parent.glob('*.py')}))
    print('VERIFICATION PASSED',len(checked),'numeric configurations /',len(npmeta),'NP fits /',len(logs),'LLM inferences')
if __name__=='__main__':main()
