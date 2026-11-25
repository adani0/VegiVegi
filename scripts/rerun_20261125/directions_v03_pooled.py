"""Separate frozen addendum: share relative patterns across the four crops."""
import datetime
import hashlib
import json
from pathlib import Path
import pandas as pd
import directions_v03 as d
import core as c

def main():
    d.prepare();f,bundles=d.features();specs=[]
    for tag in ['compact','compact_ifs']:
        for model,variants in [('SVM_RBF',[0,1,2]),('EBM',[0,1]),('NGBoostNormal',[0]),('NGBoostStudentT3',[0]),('LogisticSharedControl',[0])]:
            for variant in variants:specs.append(dict(item='ALL',stage='cross_crop',model=model,tag=tag,variant=variant))
    protocol=dict(created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),source_sha256=c.sha(d.SOURCE/'national_ifs.csv'),runner_sha256=c.sha(Path(__file__)),planned_configurations=specs,reason='Additional mechanism: learn common dimensionless price/volume patterns across crops; crop one-hot indicators; not pretrained transfer learning',evaluation='Same per-crop dates and targets; per-crop thresholds from OOF only',selection='No test-driven selection; configurations frozen before this addendum starts')
    path=d.OUT/'cross_crop_frozen_protocol.json'
    if path.exists():
        old=json.loads(path.read_text());assert old['planned_configurations']==specs and old['runner_sha256']==protocol['runner_sha256'] and old['source_sha256']==protocol['source_sha256']
    else:c.writejson(path,protocol)
    f['commodity']=f['item']
    for item in c.ITEMS:f['crop_'+item]=(f['item']==item).astype(int)
    f['item']='ALL';f=f.sort_values(['경매일자','commodity']).reset_index(drop=True)
    original=d.predict
    def predict(train,valid,cols,name,variant=0):
        if name=='LogisticSharedControl':return d.ORIGINAL_PREDICT(train,valid,cols,'LogisticRegression',variant)
        return original(train,valid,cols,name,variant)
    c.OUT=d.OUT;c.predict=predict;rows=[];failures=[];per_crop=[]
    for spec in specs:
        d.CURRENT.clear();d.CURRENT.update(spec);cols=bundles[c.ITEMS[0]][spec['tag']]+['crop_'+item for item in c.ITEMS]
        try:
            row=c.experiment(f,cols,spec['model'],spec['tag'],spec['variant'],scope='cross_crop_relative');row['stage']='cross_crop';rows.append(row)
            identity={k:row[k] for k in ['tag','model','variant','item','h','tau','scope']}
            if 'ifs_input_sha256' in row:identity['ifs_input_sha256']=row['ifs_input_sha256']
            key=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()[:16];folder=d.OUT/'experiments_v2'/key
            v=pd.read_csv(folder/'oof.csv',float_precision='round_trip');t=pd.read_csv(folder/'test.csv',float_precision='round_trip')
            for item in c.ITEMS:
                a=v[v.commodity==item];b=t[t.commodity==item].copy();threshold=c.threshold(a.spike_label,a.score)
                b['threshold']=threshold;b['predicted']=(b.score>=threshold).astype(int);b.to_csv(folder/('test_'+item+'.csv'),index=False)
                per_crop.append(dict(item=item,model=spec['model'],tag=spec['tag'],variant=spec['variant'],scope='cross_crop_relative',stage='cross_crop',artifact=key,threshold=threshold,oof_ap=float(c.average_precision_score(a.spike_label,a.score)),oof_n=len(a),oof_positives=int(a.spike_label.sum()),**c.metrics(b.spike_label,b.score,threshold)))
        except Exception as exc:
            import traceback
            failures.append(dict(**spec,error=str(exc),traceback=traceback.format_exc()));print('FAILED',spec,str(exc),flush=True)
        pd.DataFrame(rows).to_csv(d.OUT/'cross_crop_metrics.csv',index=False,encoding='utf-8-sig');pd.DataFrame(per_crop).to_csv(d.OUT/'cross_crop_per_crop_metrics.csv',index=False,encoding='utf-8-sig');c.writejson(d.OUT/'cross_crop_failures.json',failures)
    print('CROSS CROP COMPLETE',len(rows),'fits configurations,',len(per_crop),'per-crop evaluations, failed',len(failures),flush=True)
if __name__=='__main__':main()
