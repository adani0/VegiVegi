from pathlib import Path
import sys,os,json,time,subprocess,hashlib
import core as c
ROOT=c.ROOT;HERE=Path(__file__).parent
def run(script,*args):
    name=Path(script).stem+'_'+('_'.join(args) or 'run')
    with (c.OUT/(name+'_final.log')).open('w',encoding='utf-8') as log:
        print('FINAL RUN',script,args,flush=True)
        subprocess.run([sys.executable,str(HERE/script),*args],cwd=HERE,stdout=log,stderr=subprocess.STDOUT,check=True)
def main():
    while True:
        path=c.OUT/'ifs_retry_progress.json'
        if path.exists() and json.loads(path.read_text()).get('status')=='downloaded_all_rate_limited_dates':break
        time.sleep(20)
    if not (c.OUT/'final_data_verification.json').exists():run('finalize_experiments.py')
    f,groups=c.data(True);test=f[f.spike_label.notna()&(f['경매일자']>='2026-01-01')];c.writejson(c.OUT/'ifs_test_data_gaps.json',test[test.ifs_available!=1][['item','경매일자']].to_dict('records'))
    for stage in ['external','newmodels','distribution','state','pooled','recent','sensitivity']:run('core.py',stage)
    run('run_supplements.py');run('run_geography.py');run('run_np.py','--epochs','50')
    # Avoid simultaneous writes with the earlier CPU foundation-model run.
    while True:
        p=c.OUT/'tabpfn_metrics.csv'
        if p.exists():
            try:
                import pandas as pd
                if len(pd.read_csv(p))==12:break
            except Exception:pass
        time.sleep(15)
    os.environ['TABPFN_DISABLE_TELEMETRY']='1';os.environ['SCARF_NO_ANALYTICS']='true'
    run('core.py','tabpfn')
    old=json.loads((c.OUT/'llm_tasks.json').read_text());run('prepare_llm.py');new=json.loads((c.OUT/'llm_tasks.json').read_text())
    for rows in [old,new]:
        for row in rows:row['numerical_probability']=round(row['numerical_probability'],5)
    assert old==new,'LLM prompt inputs changed after final IFS recovery; rerun changed prompts before final report'
    import evaluate_current_session as evaluation
    evaluation.OUT=c.OUT;evaluation.m.old.choose_threshold=c.threshold
    evaluation.simulation();evaluation.llm_results()
    run('core.py','summarize')
    c.writejson(c.OUT/'execution_complete.json',dict(status='complete',ifs_requests_complete=True,ifs_test_data_gaps=int((test.ifs_available!=1).sum()),final_forecast_protocol=c.sha(c.OUT/'ifs_protocol.json'),llm_prompt_inputs_unchanged_after_recovery=True,primary_metrics=c.sha(c.OUT/'all_metrics.csv')))
    print('ALL FINAL EXPERIMENTS COMPLETE',flush=True)
if __name__=='__main__':main()

