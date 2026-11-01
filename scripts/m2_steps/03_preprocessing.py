"""Compatibility entrypoint. Prefer separate03_cleaning/04_features_targets/05_model_inputs."""
from pathlib import Path
import argparse,subprocess,sys
if __name__=='__main__':
    argparse.ArgumentParser(description=__doc__).parse_args()
    for file in ['03_cleaning.py','04_features_targets.py','05_model_inputs.py']:
        subprocess.run([sys.executable,str(Path(__file__).resolve().parent/file)],check=True)
