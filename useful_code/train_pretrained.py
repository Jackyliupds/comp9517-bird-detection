"""YOLO11n CPU fine-tuning. CLI defaults to config checking; --train is explicit."""

import argparse
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from common import Config, write_json, versions
from evaluation import dataset_manifest

TRAIN_ARGS = dict(epochs=100, patience=20, imgsz=512, batch=4, device='cpu', workers=0,
                  seed=42, deterministic=True, pretrained=True, optimizer='AdamW', lr0=.001, lrf=.01,
                  momentum=.9, weight_decay=.0005, warmup_epochs=3., cos_lr=False, amp=False,
                  fraction=1., cache=False, val=True, split='val', save=True, save_period=-1, plots=True,
                  exist_ok=False, hsv_h=.015, hsv_s=.7, hsv_v=.4, degrees=0., translate=.1, scale=.5,
                  shear=0., perspective=0., flipud=0., fliplr=.5, mosaic=1., close_mosaic=10, mixup=0., copy_paste=0.)


def check_config(config):
    rows = dataset_manifest(config)
    return dict(train_images=sum(r['split'] == 'train' for r in rows),
                val_images=sum(r['split'] == 'val' for r in rows), args=TRAIN_ARGS,
                dataset=str(config.dataset), test_files_used=False)


def train(config, initial_weights=None):
    import yaml
    import torch
    from ultralytics import YOLO
    check_config(config)
    run = config.output / 'yolo_training' / datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
    run.mkdir(parents=True, exist_ok=False)
    # Stage training/validation so cache writes stay away from supplied inputs.
    t = time.perf_counter()
    work = run / 'data'
    for split in ('train', 'val'):
        for kind, extension in (('images', '*.jpg'), ('labels', '*.txt')):
            destination = work / kind / split
            destination.mkdir(parents=True)
            for source in (config.dataset / kind / split).glob(extension):
                shutil.copy2(source, destination / source.name)
    preparation_seconds = time.perf_counter() - t
    data_yaml = run / 'data.yaml'
    data_yaml.write_text(yaml.safe_dump(dict(path=str(work.resolve()), train='images/train',
                                             val='images/val', names={0: 'bird'})), encoding='utf-8')
    weights = Path(initial_weights) if initial_weights else config.output / 'pretrained/yolo11n.pt'
    weights.parent.mkdir(parents=True, exist_ok=True)
    # Official weights may be downloaded only during this explicit call.
    model = YOLO(str(weights))
    torch.set_num_threads(4)
    t = time.perf_counter()
    model.train(data=str(data_yaml), project=str(run), name='model', **TRAIN_ARGS)
    elapsed = time.perf_counter() - t
    result = Path(model.trainer.save_dir)
    write_json(result / 'execution.json', dict(training_wall_seconds=elapsed,
                                               data_preparation_seconds=preparation_seconds, threads_requested=4,
                                               torch_threads_observed_at_end=torch.get_num_threads(),
                                               versions=versions(),
                                               test_files_used=False, source_dataset=str(config.dataset),
                                               initial_weights=str(weights)))
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', action='store_true')
    parser.add_argument('--inputs', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--weights', type=Path)
    args = parser.parse_args()
    config = Config(inputs=args.inputs, output=args.output)
    print(check_config(config))
    if args.train:
        print(train(config, args.weights))
