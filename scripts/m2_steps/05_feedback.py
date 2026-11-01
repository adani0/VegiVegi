"""Compatibility alias; use07_feedback.py in the separated workflow."""
from pathlib import Path
import subprocess,sys
if __name__=='__main__':
    subprocess.run([sys.executable,str(Path(__file__).resolve().with_name('07_feedback.py')),*sys.argv[1:]],check=True)
