"""Compatibility alias; use08_m2_presentation.py in the separated workflow."""
from pathlib import Path
import subprocess,sys
if __name__=='__main__':
    subprocess.run([sys.executable,str(Path(__file__).resolve().with_name('08_m2_presentation.py')),*sys.argv[1:]],check=True)
