"""Prepare Qwen early and then align it with the interpolated benchmark release."""
import argparse

import expanded_qwen_cohort as qwen
from compare_expanded_milestone_models import FULL
from run_interpolated_weather_benchmark import INPUTS, OUT

QWEN = OUT/'qwen'

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=['prepare','evaluate'])
    args=cli.parse_args()
    if args.stage=='prepare':
        qwen.prepare(benchmark=FULL,out=QWEN,inputs=INPUTS,
                     input_method='weather imputation version with complete as-of cutoff summaries from both lags; same prompt definitions as the complete-case Qwen benchmark')
    else:
        qwen.align_reference(benchmark=OUT,out=QWEN)
        qwen.evaluate(out=QWEN)

