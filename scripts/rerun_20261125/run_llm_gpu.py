"""Windows CUDA launcher for the recorded IFS-only Qwen experiment."""
from pathlib import Path
import os
import sys

here = Path(__file__).resolve().parent
deps = Path(os.environ['AGRI_GPU_DEPS'])
for folder in ['np_numeric', 'llm_compat']:
    if not (deps / folder).is_dir():
        raise FileNotFoundError(deps / folder)
    sys.path.insert(0, str(deps / folder))
os.environ['AGRI_CURRENT_OUT'] = os.environ.get('AGRI_RUN_OUT', 'model_results/rerun_20261125_v01')
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
import accelerate  # Import compatibility version before Transformers.

path = here / 'legacy/run_local_event_forecasting_llm.py'
source = path.read_text(encoding='utf-8-sig').replace(
    "PROMPT_VERSION='v5_ocr_crop_oof_single_batch'",
    "PROMPT_VERSION='v6_ifs_only_fixed_batch1'",
)
exec(compile(source, str(path), 'exec'), {'__name__': '__main__', '__file__': str(path)})
