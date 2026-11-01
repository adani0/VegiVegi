"""Re-run the current session's primary sources, models and local LLM pilot."""
from pathlib import Path
import argparse,subprocess,sys

ROOT=Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--llm-python',default=r'C:\Users\USER\anaconda3\envs\torch_gpu\python.exe')
    p.add_argument('--cached-sources',action='store_true',help='Reuse already downloaded source tables without scraping PDF indexes again.')
    a=p.parse_args()
    steps=[] if a.cached_sources else [(sys.executable,'fetch_current_session_sources.py')]
    steps += [(sys.executable,'fetch_green_onion_production.py')]
    for python,script in steps:
        print('RUN',script,flush=True)
        subprocess.run([python,str(ROOT/'scripts'/script)],cwd=ROOT,check=True)
    # Corrected route includes OCR, semantic regression tests, data-only
    # control, pooled OOF thresholds, LLM OOF scoring, and before/after checks.
    subprocess.run([sys.executable,str(ROOT/'scripts/run_audit_reruns.py'),
        '--llm-python',a.llm_python],cwd=ROOT,check=True)

if __name__=='__main__':main()
