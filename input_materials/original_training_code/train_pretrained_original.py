"""Default: check configuration only. Training requires the explicit --train flag."""
from pathlib import Path
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

# ---------- All experiment parameters ----------
BASE = Path(__file__).resolve().parent
SOURCE_DATA = Path(r'C:\Users\19551\Documents\comp9517\project\data\Beach Bird Detection Dataset v1.0')
WORK_DATA = BASE / 'full_train_data'
DATA_YAML = BASE / 'formal_data.yaml'
PRETRAINED_WEIGHTS = BASE / 'weights' / 'yolo11n.pt'
EXPECTED_IMAGES = {'train': 1369, 'val': 291}
CPU_THREADS = 4
TRAIN_ARGS = {
    'epochs': 100,             # Maximum; early stopping may finish earlier.
    'patience': 20,
    'imgsz': 512,
    'batch': 4,
    'device': 'cpu',           # Current machine. GPU requires a suitable environment.
    'workers': 0,              # Windows-safe data loading.
    'seed': 42,
    'deterministic': True,
    'pretrained': True,
    'optimizer': 'AdamW',
    'lr0': 0.001,
    'lrf': 0.01,
    'momentum': 0.9,
    'weight_decay': 0.0005,
    'warmup_epochs': 3.0,
    'cos_lr': False,
    'amp': False,
    'fraction': 1.0,
    'cache': False,
    'val': True,
    'split': 'val',
    'save': True,
    'save_period': -1,
    'plots': True,
    'project': str(BASE / 'runs'),
    'name': 'yolo11n_pretrained_baseline',
    'exist_ok': False,
    # Fixed baseline augmentation, not a hyperparameter search.
    'hsv_h': 0.015, 'hsv_s': 0.7, 'hsv_v': 0.4,
    'degrees': 0.0, 'translate': 0.1, 'scale': 0.5,
    'shear': 0.0, 'perspective': 0.0,
    'flipud': 0.0, 'fliplr': 0.5,
    'mosaic': 1.0, 'close_mosaic': 10,
    'mixup': 0.0, 'copy_paste': 0.0,
}
# Remaining library defaults are recorded in each run's args.yaml.
os.environ['YOLO_CONFIG_DIR'] = str(BASE / 'settings')
os.environ['OMP_NUM_THREADS'] = str(CPU_THREADS)


def check_config():
    import yaml
    from ultralytics.cfg import get_cfg
    get_cfg(overrides=TRAIN_ARGS)
    config = yaml.safe_load(DATA_YAML.read_text(encoding='utf-8'))
    assert Path(config['path']).resolve() == WORK_DATA.resolve()
    assert config['names'] == {0: 'bird'} and 'test' not in config
    counts = {}
    for split, expected in EXPECTED_IMAGES.items():
        images = sorted((SOURCE_DATA / 'images' / split).glob('*.jpg'))
        labels = sorted((SOURCE_DATA / 'labels' / split).glob('*.txt'))
        assert len(images) == expected, f'Unexpected {split} image count'
        assert {p.stem for p in images} == {p.stem for p in labels}, f'{split} pairing error'
        assert config[split] == f'images/{split}'
        counts[split] = len(images)
    print(json.dumps({'mode': 'CONFIG CHECK ONLY', 'images': counts,
                      'weights': str(PRETRAINED_WEIGHTS),
                      'weights_present': PRETRAINED_WEIGHTS.exists(),
                      'test_set_used': False, 'train_args': TRAIN_ARGS}, indent=2))


def train():
    import torch
    import ultralytics
    from ultralytics import YOLO
    run = Path(TRAIN_ARGS['project']) / TRAIN_ARGS['name']
    if run.exists():
        raise FileExistsError(f'Choose a new run name to preserve previous results: {run}')
    torch.set_num_threads(CPU_THREADS)
    # Cache files stay in a separate working copy, not the original dataset.
    for split in EXPECTED_IMAGES:
        for kind, extension in [('images', '*.jpg'), ('labels', '*.txt')]:
            destination = WORK_DATA / kind / split
            destination.mkdir(parents=True, exist_ok=True)
            for source in (SOURCE_DATA / kind / split).glob(extension):
                shutil.copy2(source, destination / source.name)
    PRETRAINED_WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    # Official pretrained weights are downloaded only when --train is supplied.
    model = YOLO(str(PRETRAINED_WEIGHTS))
    started = time.perf_counter()
    model.train(data=str(DATA_YAML), **TRAIN_ARGS)
    elapsed = time.perf_counter() - started
    run = Path(model.trainer.save_dir)
    for name in ['weights/best.pt', 'weights/last.pt', 'results.csv', 'args.yaml']:
        assert (run / name).is_file(), f'Missing output: {name}'
    metadata = {'training_wall_seconds': elapsed, 'python': sys.version,
                'torch': torch.__version__, 'ultralytics': ultralytics.__version__,
                'source_dataset': str(SOURCE_DATA), 'test_set_used': False,
                'note': 'Validation selects the checkpoint; test evaluation is a separate final step.'}
    (run / 'execution.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    (run / 'requirements-lock.txt').write_text(
        subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', action='store_true', help='Explicitly start training and allow weight download')
    args = parser.parse_args()
    check_config()
    if args.train:
        train()
    else:
        print('PASS: No model loaded, no weights downloaded, no training started.')
