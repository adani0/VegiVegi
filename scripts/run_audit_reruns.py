"""Sequential reproducible OCR repair -> data-only control -> OOF -> LLM -> compare.

Run after preserving the pre-repair results in audit_before_20261101.
"""
from pathlib import Path
import argparse,subprocess,sys,os,json,hashlib
ROOT=Path(__file__).resolve().parents[1]

def run(script,env,python=sys.executable):
    print('RUN',script,env.get('AGRI_CURRENT_OUT',''),flush=True)
    subprocess.run([python,str(ROOT/'scripts'/script)],env=env,cwd=ROOT,check=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--skip-ocr',action='store_true')
    p.add_argument('--skip-data-control',action='store_true')
    p.add_argument('--skip-models',action='store_true')
    p.add_argument('--llm-python',default=r'C:\Users\USER\anaconda3\envs\torch_gpu\python.exe')
    args=p.parse_args();env=os.environ.copy()
    if not args.skip_ocr:run('repair_crop_reports.py',env)
    run('test_repaired_pipeline.py',env)
    run('test_llm_probability_parser.py',env,args.llm_python)
    out=ROOT/'model_results/audit_fixed_data_oof';out.mkdir(parents=True,exist_ok=True)
    locked=[ROOT/'scripts'/name for name in ['repair_crop_reports.py','audit_temporal_oof.py',
        'run_current_session_models.py','run_local_event_forecasting_llm.py','run_m1_ordered.py',
        'run_prediction_models.py','run_market_weather_event_models.py']]
    locked += [ROOT/'data/current_session/krei/evidence_pages.jsonl',ROOT/'data/processed/target_items_daily_market.csv']
    (out/'frozen_protocol.json').write_text(json.dumps(dict(
        target='exact seventh subsequent national observation price >= current * 1.2',
        test='2026-01-01 to last available 2026-06 label origin',
        sequence=['before preserved','fixed reports single-quarter control','fixed reports pooled OOF'],
        llm_batch_size=1,report_max_age_days=100,report_age_rationale='monthly issue gap including winter non-publication; 3 months plus processing buffer; engineering rule, not a claimed paper parameter',
        oof_quarters=['2024Q4','2025Q1','2025Q2','2025Q3','2025Q4'],
        threshold_objective='pooled out-of-fold F1; no test threshold tuning',
        locked_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in locked}),indent=2),encoding='utf-8')
    if not args.skip_data_control:
        control=dict(env,AGRI_CURRENT_OUT='model_results/audit_fixed_data_single_quarter',AGRI_THRESHOLD_METHOD='single_quarter_control')
        run('run_current_session_models.py',control)
    final=dict(env,AGRI_CURRENT_OUT='model_results/audit_fixed_data_oof',AGRI_THRESHOLD_METHOD='pooled_oof')
    if not args.skip_models:run('run_current_session_models.py',final)
    run('fetch_single_run_forecasts.py',final)
    run('run_local_event_forecasting_llm.py',final,args.llm_python)
    run('check_llm_batch_reproducibility.py',final,args.llm_python)
    run('evaluate_current_session.py',final)
    run('compare_audit_reruns.py',final)

if __name__=='__main__':main()
