"""Wait for the existing Windows training suite, then launch the full WSL model screen."""

import ctypes
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / 'model_results'
QWEN = RESULTS / 'qwen_levy_grpo_overnight_v01'
PRIMARY = RESULTS / 'qwen_levy_grpo_full_v01'
OUT = RESULTS / 'post_qwen_model_screen_v01'


def update(state, **details):
    file = OUT / 'state.json'
    temporary = file.with_suffix('.tmp')
    payload = dict(state=state, updated_utc=datetime.now(timezone.utc).isoformat(), **details)
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    temporary.replace(file)


def read_pid(path):
    return int(path.read_text(encoding='utf-8-sig').strip())


def open_worker(kernel, pid):
    handle = kernel.OpenProcess(0x00100000, False, pid)
    if not handle and ctypes.get_last_error() != 87:
        raise ctypes.WinError(ctypes.get_last_error())
    return handle


def wait_for_worker(kernel, handle):
    if handle:
        wait = kernel.WaitForSingleObject(handle, 30000)
        if wait not in (0, 258):
            raise ctypes.WinError(ctypes.get_last_error())
        return wait == 0
    return True


def main():
    if not ROOT.anchor.lower().startswith(('\\\\wsl.localhost\\ubuntu\\', '\\\\wsl$\\ubuntu\\')):
        raise ValueError('Expected the Windows UNC path of the Ubuntu workspace')
    OUT.mkdir(parents=True, exist_ok=True)
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
    kernel.OpenProcess.restype = ctypes.c_void_p
    kernel.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    kernel.WaitForSingleObject.restype = ctypes.c_uint32
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
    keep_awake = kernel.SetThreadExecutionState(0x80000001)
    suite_handle = primary_handle = None
    try:
        suite_handle = open_worker(kernel, read_pid(QWEN / 'suite.pid'))
        primary_handle = open_worker(kernel, read_pid(PRIMARY.with_suffix('.pid')))
        update('waiting_for_qwen', sleep_prevention=bool(keep_awake))
        while True:
            suite_state = json.loads((QWEN / 'suite_state.json').read_text(encoding='utf-8'))['state']
            if suite_state == 'complete' or wait_for_worker(kernel, suite_handle):
                break
        # If the suite failed or vanished while the primary shell was still running, honor its remaining work.
        if suite_state != 'complete':
            update('waiting_for_primary_exit', qwen_state=suite_state, sleep_prevention=bool(keep_awake))
            while not wait_for_worker(kernel, primary_handle):
                pass
        final_state = json.loads((QWEN / 'suite_state.json').read_text(encoding='utf-8'))['state']
        update('running_additional_models', qwen_state=final_state, sleep_prevention=bool(keep_awake))
        workdir = '/' + '/'.join(ROOT.parts[1:])
        qwen_file = QWEN / 'condition_predictions.csv' if final_state == 'complete' else QWEN / 'unavailable.csv'
        command = ['wsl.exe', '-d', 'Ubuntu', '--cd', workdir, '--exec', '.venv-rerun-linux-20261125/bin/python',
                   'scripts/rerun_20261125/post_qwen_model_screen.py', '--out', OUT.relative_to(ROOT).as_posix(),
                   '--qwen-predictions', qwen_file.relative_to(ROOT).as_posix()]
        with (OUT / 'experiment.log').open('a', encoding='utf-8') as log:
            code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                  creationflags=subprocess.CREATE_NO_WINDOW).returncode
        if code or not (OUT / 'RESULTS_KO.md').is_file():
            raise RuntimeError(f'Full model screen exited with code {code} without a report')
        update('complete', qwen_state=final_state)
    except (OSError, ValueError, RuntimeError) as error:
        update('incomplete', error=str(error))
        raise
    finally:
        for handle in (suite_handle, primary_handle):
            if handle:
                kernel.CloseHandle(handle)
        if keep_awake:
            kernel.SetThreadExecutionState(0x80000000)


if __name__ == '__main__':
    main()
