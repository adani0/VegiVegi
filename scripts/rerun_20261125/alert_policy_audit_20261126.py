"""Frozen two-phase alert policy audit on saved, unmodified LR scores."""
from pathlib import Path
import argparse,json,hashlib,datetime
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'model_results/m2_eda_validation_20261126_v01/runs/LogisticRegression/separate/price_calendar'
OUT=ROOT/'model_results/alert_policy_audit_20261126_v01'
ITEMS=['배추','무','양파','대파']
POLICIES=[('F1',None)]+[(f'budget_{a:g}',a) for a in [.5,1.,1.5,2.]]+[(f'precision_{p:g}',p) for p in [.25,.5]]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(name,obj):
 (OUT/name).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def load():
 return pd.read_csv(SOURCE/'oof.csv',parse_dates=['경매일자','future_date','fold_start','train_max_target'])
def stats(y,s,threshold):
 y=np.asarray(y,int);s=np.asarray(s,float);pred=s>=threshold;tp=int((pred&(y==1)).sum());fp=int((pred&(y==0)).sum());fn=int((~pred&(y==1)).sum());tn=int((~pred&(y==0)).sum())
 p=tp/(tp+fp) if tp+fp else 0.;r=tp/(tp+fn) if tp+fn else 0.
 return dict(n=len(y),positives=int(y.sum()),tp=tp,fp=fp,fn=fn,tn=tn,alerts=tp+fp,alert_rate=float(pred.mean()),precision=p,recall=r,f1=2*p*r/(p+r) if p+r else 0.,accuracy=(tp+tn)/len(y),ap=float(average_precision_score(y,s)) if y.sum() else None)
def calibrate(a,policy):
 y=a.spike_label.to_numpy(int);s=a.score.to_numpy(float);pi=float(y.mean())
 if not len(np.unique(y))==2:return dict(threshold=None,disabled=True,reason='calibration_has_one_class',calibration_n=len(a),calibration_prevalence=pi)
 thresholds=np.r_[np.unique(s),np.inf];pred=s[None,:]>=thresholds[:,None]
 counts=pred.sum(1);tp=(pred&(y[None,:]==1)).sum(1);p=np.divide(tp,counts,out=np.zeros(len(tp),float),where=counts>0);r=tp/y.sum();f=np.divide(2*p*r,p+r,out=np.zeros(len(p),float),where=(p+r)>0)
 name,value=next(x for x in POLICIES if x[0]==policy)
 if name.startswith('budget_'):
  valid=counts/len(y)<=min(1.,value*pi)+1e-12;reason='max_calibration_F1_subject_to_alert_rate_cap'
 elif name.startswith('precision_'):
  valid=(p>=value-1e-12)&(counts>=5);reason='max_recall_subject_to_precision_and_min_5_alerts'
 else:valid=np.ones(len(p),bool);reason='max_calibration_F1'
 indices=np.where(valid)[0]
 if len(indices)==0:return dict(threshold=None,disabled=True,reason='precision_constraint_infeasible',calibration_n=len(a),calibration_prevalence=pi)
 if name.startswith('precision_'):
  indices=indices[np.isclose(r[indices],r[indices].max())];indices=indices[np.isclose(p[indices],p[indices].max())]
 else:indices=indices[np.isclose(f[indices],f[indices].max())]
 k=indices[np.argmax(thresholds[indices])];th=thresholds[k]
 return dict(threshold=float(th) if np.isfinite(th) else None,disabled=not np.isfinite(th),reason=reason,calibration_n=len(a),calibration_positives=int(y.sum()),calibration_prevalence=pi,calibration_alerts=int(counts[k]),calibration_precision=float(p[k]),calibration_recall=float(r[k]),calibration_f1=float(f[k]),calibration_alert_cap=min(1.,value*pi) if name.startswith('budget_') else None)
def threshold(c):return np.inf if c['disabled'] else c['threshold']
def summary(d):
 rows=[]
 for policy,g in d.groupby('policy',sort=False):
  # Aggregate confusion counts over quarters before taking a crop macro mean.
  crop=g.groupby('item')[['tp','fp','fn','tn','n']].sum();p=crop.tp/(crop.tp+crop.fp).replace(0,np.nan);r=crop.tp/(crop.tp+crop.fn).replace(0,np.nan);f=2*p*r/(p+r)
  rows.append(dict(policy=policy,macro_precision=float(p.fillna(0).mean()),macro_recall=float(r.fillna(0).mean()),macro_f1=float(f.fillna(0).mean()),tp=int(crop.tp.sum()),fp=int(crop.fp.sum()),fn=int(crop.fn.sum()),alerts=int((crop.tp+crop.fp).sum()),n=int(crop.n.sum())))
 return pd.DataFrame(rows)
def select():
 OUT.mkdir(parents=True,exist_ok=True)
 if (OUT/'selection_frozen.json').exists():raise RuntimeError('Selection is already frozen. Use a new version directory for any protocol change.')
 sourcehash={x:sha(SOURCE/x) for x in ['oof.csv','test.csv','per_crop_metrics.csv','feature_columns.json']}
 protocol=dict(client_date_kst='2026-11-26',execution_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),script_sha256=sha(__file__),source=str(SOURCE.relative_to(ROOT)),source_sha256=sourcehash,model='Fixed per-crop LR price/calendar; no new training or score changes',policies=POLICIES,precision_minimum_calibration_alerts=5,budget_definition='Choose max empirical calibration F1 threshold among thresholds alerting <=alpha*calibration prevalence; ties higher threshold. This does NOT guarantee future alert rate or precision.',meta_validation='For each 2025 quarter, calibrate on earlier OOF origins whose future_date is before quarter start; evaluate stored next-quarter scores. First 2024Q4 is initial calibration only.',selection=dict(fp_reduction_min=.25,tp_retention_min=.75,objective='Among feasible nonbaseline policies maximize crop-macro meta-validation F1; tie fewer FP, then more TP, then preset candidate order; if none feasible retain F1 baseline'),disclosure=['2026 outcomes were already examined in prior work; this protocol is post hoc research and cannot make that period blind again.','No candidate or alpha will be added after evaluation. All predefined candidate test results are disclosed as sensitivity, not a selection grid.','No probability calibration; LR scores are fixed. AP must be unchanged by threshold policy.','Positive forecast origins overlap; counts are not independent physical episodes.','Provisional 25%/75% targets are analyst-specified tradeoff goals, not justified operational costs.'])
 write('protocol.json',protocol)
 a=load();assert a.train_max_target.lt(a.fold_start).all();assert a['경매일자'].lt(pd.Timestamp('2026-01-01')).all();assert not a.duplicated(['item','경매일자']).any()
 rows=[];predictions=[];calibrations=[]
 for start in sorted(a.fold_start.unique())[1:]:
  for item in ITEMS:
   crop=a[a.item==item];cal=crop[(crop.fold_start<start)&(crop.future_date<start)];val=crop[crop.fold_start==start]
   assert len(cal) and len(val);assert cal.future_date.max()<val['경매일자'].min()
   for policy,_ in POLICIES:
    c=calibrate(cal,policy);th=threshold(c);rows.append(dict(policy=policy,item=item,fold_start=str(pd.Timestamp(start).date()),**stats(val.spike_label,val.score,th)))
    calibrations.append(dict(policy=policy,item=item,fold_start=str(pd.Timestamp(start).date()),max_calibration_target=str(cal.future_date.max().date()),**c))
    p=val[['item','경매일자','future_date','spike_label','score']].copy();p['policy']=policy;p['predicted']=(p.score>=th).astype(int);predictions.append(p)
 d=pd.DataFrame(rows);d.to_csv(OUT/'past_forward_per_crop_quarter.csv',index=False);pd.concat(predictions).to_csv(OUT/'past_forward_predictions.csv',index=False);write('past_calibrations.json',calibrations)
 s=summary(d);base=s[s.policy=='F1'].iloc[0];s['fp_reduction_vs_F1']=1-s.fp/base.fp;s['tp_retention_vs_F1']=s.tp/base.tp;s['eligible']=(s.policy!='F1')&(s.fp_reduction_vs_F1>=.25-1e-12)&(s.tp_retention_vs_F1>=.75-1e-12)
 s['preset_order']=s.policy.map({x[0]:i for i,x in enumerate(POLICIES)})
 feasible=s[s.eligible].sort_values(['macro_f1','fp','tp','preset_order'],ascending=[False,True,False,True]);winner=str(feasible.iloc[0].policy) if len(feasible) else 'F1'
 s['selected']=s.policy==winner;s.to_csv(OUT/'past_selection_summary.csv',index=False)
 final={policy:{item:calibrate(a[a.item==item],policy) for item in ITEMS} for policy,_ in POLICIES}
 write('selection_frozen.json',dict(selected_policy=winner,eligible_candidates=int(s.eligible.sum()),selection_uses_test_labels=False,selected_from='past_forward_validation_only',script_sha256=sha(__file__),protocol_sha256=sha(OUT/'protocol.json'),oof_sha256=sha(SOURCE/'oof.csv'),test_sha256=sha(SOURCE/'test.csv'),final_calibrations=final))
 print(s.to_string(index=False));print('FROZEN BEFORE TEST EVALUATION:',winner,flush=True)
def evaluate():
 frozen=json.loads((OUT/'selection_frozen.json').read_text());protocol=json.loads((OUT/'protocol.json').read_text());assert sha(__file__)==frozen['script_sha256'];assert sha(OUT/'protocol.json')==frozen['protocol_sha256']
 assert all(sha(SOURCE/p)==h for p,h in protocol['source_sha256'].items())
 selection_hash=sha(OUT/'selection_frozen.json')
 t=pd.read_csv(SOURCE/'test.csv',parse_dates=['경매일자','future_date']);assert not t.duplicated(['item','경매일자']).any()
 rows=[];preds=[]
 for policy,_ in POLICIES:
  for item in ITEMS:
   b=t[t.item==item];c=frozen['final_calibrations'][policy][item];th=threshold(c)
   pred=(b.score>=th).astype(int)
   if policy=='F1':assert np.array_equal(pred.to_numpy(),b.predicted.to_numpy(int))
   rows.append(dict(policy=policy,item=item,selected=policy==frozen['selected_policy'],threshold=c['threshold'],disabled=c['disabled'],**stats(b.spike_label,b.score,th)))
   p=b[['item','경매일자','future_date','spike_label','score']].copy();p['policy']=policy;p['predicted']=pred;preds.append(p)
 d=pd.DataFrame(rows);d.to_csv(OUT/'test_per_crop_metrics.csv',index=False);pd.concat(preds).to_csv(OUT/'test_predictions_all_policies.csv',index=False)
 for item,g in d.groupby('item'):assert np.allclose(g.ap,g.ap.iloc[0])
 s=summary(d);base=s[s.policy=='F1'].iloc[0];s['fp_reduction_vs_F1']=1-s.fp/base.fp;s['tp_retention_vs_F1']=s.tp/base.tp;s['selected']=s.policy==frozen['selected_policy'];s.to_csv(OUT/'test_all_policies_summary.csv',index=False)
 assert sha(OUT/'selection_frozen.json')==selection_hash
 write('verification.json',dict(status='passed',original_prediction_files_unchanged=True,selection_unchanged_during_evaluation=True,baseline_predictions_exactly_reproduced=True,ap_unchanged_for_all_policies=True,policy_count=len(POLICIES),past_quarters=4,test_origins=len(t),test_positives=int(t.spike_label.sum()),selected_policy=frozen['selected_policy'],selection_frozen_sha256=selection_hash))
 print(s.to_string(index=False));print('DONE - ALL RULES RETAINED',flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('phase',choices=['select','evaluate']);a=p.parse_args();{'select':select,'evaluate':evaluate}[a.phase]()
