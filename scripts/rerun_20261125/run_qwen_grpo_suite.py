"""Finish the active full GRPO run, then run identical-data reward controls serially."""

import argparse
import ctypes
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from llm_event_forecasting_20261128 import ROOT, digest


SCRIPTS = Path(__file__).resolve().parent
TRAINER = SCRIPTS / 'qwen_levy_grpo.py'
SCORE_COMMAND = TRAINER.relative_to(ROOT).as_posix()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write_state(directory, **fields):
    temporary = directory / 'suite_state.tmp'
    temporary.write_text(json.dumps(dict(fields, updated_utc=datetime.now(timezone.utc).isoformat()),
                                   indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    temporary.replace(directory / 'suite_state.json')


def step(command, log):
    with log.open('a', encoding='utf-8') as output:
        print(datetime.now(timezone.utc).isoformat(), flush=True, file=output)
        return subprocess.run(command, stdin=subprocess.DEVNULL, stdout=output, stderr=subprocess.STDOUT,
                              creationflags=subprocess.CREATE_NO_WINDOW).returncode


def wsl_runner(script, *args):
    if os.name != 'nt' or not ROOT.anchor.lower().startswith(('\\\\wsl.localhost\\ubuntu\\', '\\\\wsl$\\ubuntu\\')):
        raise ValueError('Run the GPU suite from Windows against the Ubuntu workspace')
    workdir = '/' + '/'.join(ROOT.parts[1:])
    return ['wsl.exe', '-d', 'Ubuntu', '--cd', workdir, '--exec', '.venv-rerun-linux-20261125/bin/python', script, *args]


def gpu_args(args, run, phase):
    return [phase, '--out', str(run), '--data-dir', str(args.data), '--model', str(args.model), '--device', 'cuda']


def evaluate(args, run, reuse=None):
    command = [sys.executable, str(TRAINER), *gpu_args(args, run, 'evaluate'), '--eval-batch', '16']
    if reuse:
        command += ['--reuse-base-run', str(reuse)]
    if step(command, args.out / f'{run.name}_evaluation.log') and step(command, args.out / f'{run.name}_evaluation.log'):
        raise RuntimeError(f'{run.name}: GPU evaluation failed twice')
    relative = run.relative_to(ROOT).as_posix()
    if step(wsl_runner(SCORE_COMMAND, 'score', '--out', relative), args.out / f'{run.name}_score.log'):
        raise RuntimeError(f'{run.name}: scoring failed')


def finish_primary(args):
    run = args.primary
    stage = run.with_name(run.name + '_stage.txt')
    while True:
        state = stage.read_text(encoding='utf-8-sig').strip()
        if state in ('complete',) or 'failed' in state:
            break
        if state not in ('training', 'evaluating'):
            raise ValueError(f'Unexpected primary stage: {state}')
        stage_log = run.with_name(run.name + ('_train.log' if state == 'training' else '_eval.log'))
        if stage_log.exists() and time.time() - stage_log.stat().st_mtime > 1200:
            raise RuntimeError('Primary worker has produced no new output for 20 minutes')
        time.sleep(30)
    train = read_json(run / 'train_manifest.json')
    if train.get('status') != 'trained':
        snapshot = run / 'training_source.py'
        if digest(snapshot) != train['script_sha256'] or not (run / 'checkpoint.pt').exists():
            raise ValueError('Primary training cannot resume without its original code and checkpoint')
        launch = 'import runpy,sys; script=sys.argv.pop(1); sys.path.insert(0,sys.argv.pop(1)); runpy.run_path(script,run_name="__main__")'
        command = [sys.executable, '-c', launch, str(snapshot), str(SCRIPTS), *gpu_args(args, run, 'train'),
                   '--train-examples', '512', '--micro-batch', '4', '--resume']
        if step(command, args.out / 'primary_recovery.log'):
            raise RuntimeError('Primary training recovery failed')
    if state != 'complete' or not (run / 'metrics.csv').exists() or not (run / 'eval_manifest.json').exists():
        evaluate(args, run)


def run_control(args, objective, primary):
    run = args.out / f'{objective}_grpo'
    log = args.out / f'{objective}_training.log'
    command = [sys.executable, str(TRAINER), *gpu_args(args, run, 'train'), '--train-examples', '512',
               '--micro-batch', '4', '--reward-objective', objective]
    manifest = run / 'train_manifest.json'
    if run.exists() and not manifest.exists():
        raise ValueError(f'Existing control directory has no training manifest: {run}')
    if not manifest.exists() or read_json(manifest).get('status') != 'trained':
        initial = command + (['--resume'] if run.exists() else [])
        if step(initial, log):
            if not (run / 'checkpoint.pt').exists() or step(command + ['--resume'], log):
                raise RuntimeError(f'{objective}: training failed')
    if not (run / 'metrics.csv').exists():
        evaluate(args, run, reuse=primary)
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--primary', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    wsl_runner(SCORE_COMMAND)
    args.out.mkdir(parents=True, exist_ok=True)
    kernel = ctypes.windll.kernel32
    keep_awake = kernel.SetThreadExecutionState(0x80000001)
    errors, controls = {}, {}
    try:
        write_state(args.out, state='waiting_for_primary', sleep_prevention=bool(keep_awake), errors=errors)
        finish_primary(args)
        for objective in ('format', 'outcome'):
            write_state(args.out, state=objective, completed=list(controls), errors=errors)
            try:
                controls[objective] = run_control(args, objective, args.primary)
            except (RuntimeError, ValueError, OSError) as error:
                errors[objective] = str(error)
        if errors:
            write_state(args.out, state='incomplete', completed=list(controls), errors=errors)
            return
        report_script = (SCRIPTS / 'compare_qwen_grpo_rewards.py').relative_to(ROOT).as_posix()
        def relative(path):
            return path.relative_to(ROOT).as_posix()

        command = wsl_runner(report_script, '--teacher', relative(args.primary), '--format', relative(controls['format']),
                             '--outcome', relative(controls['outcome']), '--out', relative(args.out))
        if step(command, args.out / 'comparison.log'):
            raise RuntimeError('Combined evaluation failed')
        write_state(args.out, state='complete', completed=['teacher', 'format', 'outcome'])
    except (RuntimeError, ValueError, OSError) as error:
        write_state(args.out, state='incomplete', completed=list(controls), errors=dict(errors, suite=str(error)))
        raise
    finally:
        if keep_awake:
            kernel.SetThreadExecutionState(0x80000000)


if __name__ == '__main__':
    main()
