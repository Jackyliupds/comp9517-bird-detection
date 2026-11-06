"""Run the formal baseline with a persistent log and status record."""
from pathlib import Path
import contextlib
import ctypes
import datetime
import hashlib
import json
import os
import traceback
import train_pretrained as training

BASE = Path(__file__).resolve().parent
LOG = BASE / 'formal_cpu.log'
STATUS = BASE / 'formal_cpu_status.json'

def status(state, **details):
    STATUS.write_text(json.dumps({'state': state, 'pid': os.getpid(),
        'updated_at': datetime.datetime.now().astimezone().isoformat(),
        **details}, indent=2), encoding='utf-8')

if __name__ == '__main__':
    with LOG.open('x', encoding='utf-8', buffering=1) as log:
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            try:
                status('starting', initial_weights=str(training.PRETRAINED_WEIGHTS),
                       weights_sha256=hashlib.sha256(training.PRETRAINED_WEIGHTS.read_bytes()).hexdigest())
                # Keep the system awake only while this process runs. Display may turn off.
                awake = ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
                print('Temporary sleep prevention:', bool(awake), flush=True)
                training.check_config()
                status('running', epochs=training.TRAIN_ARGS['epochs'],
                       patience=training.TRAIN_ARGS['patience'], resume=False,
                       initial_weights=str(training.PRETRAINED_WEIGHTS))
                training.train()
                status('completed', run_dir=str(Path(training.TRAIN_ARGS['project']) / training.TRAIN_ARGS['name']))
                print('FORMAL TRAINING COMPLETED', flush=True)
            except BaseException as exc:
                status('failed', error=repr(exc))
                traceback.print_exc()
                raise
            finally:
                ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
