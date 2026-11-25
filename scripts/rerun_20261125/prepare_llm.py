from pathlib import Path
import json,hashlib
import numpy as np,pandas as pd
import core as c

def find_experiment(item,tag,model):
    table=pd.read_csv(c.OUT/'external_metrics.csv');row=table[(table.item==item)&(table.tag==tag)&(table.model==model)].iloc[0]
    candidates=[]
    for p in (c.OUT/'experiments_v2').glob('*/metrics.json'):
        r=json.loads(p.read_text(encoding='utf-8'))
        if r['item']==item and r['tag']==tag and r['model']==model and r.get('ifs_input_sha256')==row.get('ifs_input_sha256'):candidates.append(p.parent)
    assert len(candidates)==1,(item,len(candidates));return candidates[0]
def main():
    old=json.loads((c.ROOT/'model_results/audit_fixed_data_oof/llm_tasks.json').read_text(encoding='utf-8'))
    f,groups=c.data(True);pred={}
    for item in c.ITEMS:
        folder=find_experiment(item,'combined','LogisticRegression')
        for role,file in [('validation','oof.csv'),('test','test.csv')]:
            q=pd.read_csv(folder/file)
            for r in q.to_dict('records'):pred[(item,role,r['경매일자'])]=float(r['score'])
    tasks=[];excluded=[]
    for task in old:
        t=dict(task);key=(t['item'],t['role'],t['date'])
        if key not in pred:excluded.append(dict(task_id=t['task_id'],reason='no exact purged OOF/test score'));continue
        g=f[(f.item==t['item'])&(f['경매일자']==t['date'])].iloc[0]
        assert int(g.spike_label)==int(t['actual'])
        t['numerical_probability']=pred[key]
        t['weather']={k:None if pd.isna(g[k]) else round(float(g[k]),4) for k in f.columns if k.startswith(('origin_','ifs_'))}
        t['forecast_run_utc']=t['date']+'T00:00';t['forecast_model']='ecmwf_ifs'
        if t.get('evidence_status','ok')=='ok':
            assert str(t.get('evidence','')).strip()
            assert pd.Timestamp(t['report_available_date'])<=pd.Timestamp(t['date'])
            assert (pd.Timestamp(t['date'])-pd.Timestamp(t['report_available_date'])).days<=100
        tasks.append(t)
    (c.OUT/'llm_tasks.json').write_text(json.dumps(tasks,ensure_ascii=False,indent=2),encoding='utf-8')
    c.writejson(c.OUT/'llm_tasks_protocol.json',dict(original_tasks=len(old),tasks=len(tasks),excluded=excluded,numerical_model='LogisticRegression combined; exact OOF predictions for validation, final-fit predictions for test',forecasts='ECMWF IFS only; all old GFS forecast keys removed',source_sha256=hashlib.sha256(json.dumps(old,sort_keys=True).encode()).hexdigest()))
    print('LLM TASKS',len(tasks),'excluded',len(excluded),flush=True)
if __name__=='__main__':main()
