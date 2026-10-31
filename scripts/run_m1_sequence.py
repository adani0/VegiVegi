"""One command for the M1-first experiment sequence and follow-up checks."""
import subprocess
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

if __name__=='__main__':
    for script,args in [('run_m1_ordered.py',[]),('run_m1_external_followup.py',[]),('check_m1_ordered.py',[])]:
        print(f'RUN {script}',flush=True)
        subprocess.run([sys.executable,str(ROOT/'scripts'/script),*args],cwd=ROOT,check=True)
