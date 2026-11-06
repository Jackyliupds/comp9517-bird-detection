"""Resume the saved formal CPU experiment without restarting its schedule."""
from pathlib import Path
import contextlib
import ctypes
import datetime
import hashlib
import json
import os
import shutil
import time
import traceback
import train_pretrained as training
from run_formal_cpu import status

BASE = Path(__file__).resolve().parent
RUN = BASE / 'runs' / 'yolo11n_pretrained_baseline'
CHECKPOINT = RUN / 'weights' / 'last.pt'
EXPECTED_COMPLETED_EPOCH = 94
TOTAL_EPOCHS = 100
STAMP = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
LOG = BASE / f'formal_cpu_resume_{STAMP}.log'
BACKUP = BASE / 'backups' / f'before_resume_epoch{EXPECTED_COMPLETED_EPOCH}_{STAMP}'

if __name__ == '__main__':
    with LOG.open('x', encoding='utf-8', buffering=1) as log:
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            try:
                import torch
                from ultralytics import YOLO
                torch.set_num_threads(training.CPU_THREADS)
                checkpoint = torch.load(CHECKPOINT, map_location='cpu', weights_only=False)
                assert checkpoint['epoch'] + 1 == EXPECTED_COMPLETED_EPOCH
                assert checkpoint.get('optimizer') is not None
                assert checkpoint['train_args']['epochs'] == TOTAL_EPOCHS
                del checkpoint
                shutil.copytree(RUN, BACKUP / 'run')
                shutil.copy2(BASE / 'formal_cpu.log', BACKUP / 'formal_cpu.log')
                for previous_log in BASE.glob('formal_cpu_resume_*.log'):
                    if previous_log != LOG:
                        shutil.copy2(previous_log, BACKUP / previous_log.name)
                shutil.copy2(BASE / 'formal_cpu_status.json', BACKUP / 'status_before_resume.json')
                original_hash = hashlib.sha256(CHECKPOINT.read_bytes()).hexdigest()
                assert original_hash == hashlib.sha256((BACKUP / 'run/weights/last.pt').read_bytes()).hexdigest()
                print('Backup verified:', BACKUP, flush=True)
                print(f'Checkpoint completed epoch: {EXPECTED_COMPLETED_EPOCH}; resuming epoch {EXPECTED_COMPLETED_EPOCH + 1} of {TOTAL_EPOCHS}', flush=True)
                awake = ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
                print('Temporary sleep prevention:', bool(awake), flush=True)
                status('resuming', completed_epoch_verified=EXPECTED_COMPLETED_EPOCH, resume=True,
                       checkpoint=str(CHECKPOINT), backup=str(BACKUP), log=str(LOG))
                started = time.perf_counter()
                model = YOLO(str(CHECKPOINT))
                model.train(resume=True, data=str(training.DATA_YAML), device='cpu', workers=0)
                report = {'resumed_after_epoch':EXPECTED_COMPLETED_EPOCH, 'resume_wall_seconds':time.perf_counter()-started,
                          'run_dir':str(model.trainer.save_dir), 'backup':str(BACKUP),
                          'initial_checkpoint_sha256':original_hash, 'test_set_used':False}
                (RUN / f'resume_execution_{STAMP}.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
                status('completed', **report)
                print('RESUMED TRAINING COMPLETED', flush=True)
            except BaseException as exc:
                status('resume_failed', error=repr(exc), log=str(LOG))
                traceback.print_exc()
                raise
            finally:
                ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
