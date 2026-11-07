"""Shared HOG, proposals, NMS and independent frozen-model detectors.

HOG/window definitions are preserved from the supplied SVM implementation.
"""
import ctypes
import os
import platform
import sys
import warnings
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from threadpoolctl import threadpool_info
from common import read_json, versions

_CELL_IDS = np.repeat(np.arange(4), 8)[:, None] * 4 + np.repeat(np.arange(4), 8)[None, :]


def overlap_matrices(a, b, coverage=False):
    a = np.asarray(a, dtype=float).reshape(-1, 4)
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.maximum(rb - lt, 0), axis=2)
    aa = np.prod(np.maximum(a[:, 2:] - a[:, :2], 0), axis=1)
    bb = np.prod(np.maximum(b[:, 2:] - b[:, :2], 0), axis=1)
    iou = inter / np.maximum(aa[:, None] + bb[None, :] - inter, 1e-12)
    if coverage:
        return iou, inter / np.maximum(aa[:, None], 1e-12), inter / np.maximum(bb[None, :], 1e-12)
    return iou


def proposals(width, height, config):
    boxes = []
    for size in config['sizes']:
        for ratio in config['ratios']:
            w = int(round(size * np.sqrt(ratio)))
            h = int(round(size / np.sqrt(ratio)))
            if w > width or h > height:
                continue
            sx = max(4, int(w * config['stride']))
            sy = max(4, int(h * config['stride']))
            xs = sorted(set(list(range(0, width - w + 1, sx)) + [width - w]))
            ys = sorted(set(list(range(0, height - h + 1, sy)) + [height - h]))
            boxes.extend((x, y, x + w, y + h) for y in ys for x in xs)
    return np.unique(np.asarray(boxes, dtype=np.float32), axis=0)


def hog32(patch):
    gray = patch.astype(np.float32) / 255.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=1)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=1)
    magnitude, angle = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    bins = (angle % 180.0) / 20.0
    low = np.floor(bins).astype(int) % 9
    fraction = bins - np.floor(bins)
    idx0 = (_CELL_IDS * 9 + low).ravel()
    idx1 = (_CELL_IDS * 9 + (low + 1) % 9).ravel()
    histogram = (
            np.bincount(idx0, weights=(magnitude * (1 - fraction)).ravel(), minlength=144)
            + np.bincount(idx1, weights=(magnitude * fraction).ravel(), minlength=144)
    ).reshape(4, 4, 9)
    blocks = np.stack([histogram[y:y + 2, x:x + 2].ravel() for y in range(3) for x in range(3)])
    blocks /= np.sqrt(np.sum(blocks ** 2, axis=1, keepdims=True) + 1e-10)
    blocks = np.minimum(blocks, 0.2)
    blocks /= np.sqrt(np.sum(blocks ** 2, axis=1, keepdims=True) + 1e-10)
    return blocks.ravel().astype(np.float32)


def hog_features(rgb, boxes):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    height, width = gray.shape
    features = np.empty((len(boxes), 324), dtype=np.float32)
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        x1, y1 = max(0, int(np.floor(x1))), max(0, int(np.floor(y1)))
        x2, y2 = min(width, int(np.ceil(x2))), min(height, int(np.ceil(y2)))
        assert x2 > x1 and y2 > y1
        patch = cv2.resize(gray[y1:y2, x1:x2], (32, 32), interpolation=cv2.INTER_AREA)
        features[i] = hog32(patch)
    return features


def nms(boxes, scores, threshold, config):
    order = np.argsort(-scores, kind='stable')[:config['pre_nms_topk']]
    keep = []
    while len(order) and len(keep) < config['max_detections']:
        index = order[0]
        keep.append(index)
        rest = order[1:]
        if not len(rest):
            break
        overlap = overlap_matrices(boxes[index:index + 1], boxes[rest])[0]
        order = rest[overlap <= threshold]
    return np.asarray(keep, dtype=int)


def read_rgb(path):
    with Image.open(path) as image:
        return np.asarray(image.convert('RGB')).copy()


def cpu_model():
    if sys.platform != 'darwin':
        return platform.processor() or platform.machine()
    libc = ctypes.CDLL(None)
    size = ctypes.c_size_t()
    if libc.sysctlbyname(b'machdep.cpu.brand_string', None, ctypes.byref(size), None, 0):
        return platform.machine()
    value = ctypes.create_string_buffer(size.value)
    libc.sysctlbyname(b'machdep.cpu.brand_string', value, ctypes.byref(size), None, 0)
    return value.value.decode()


def transform_features(preprocessor, raw):
    scaler, pca, post = preprocessor
    return np.asarray(post.transform(pca.transform(scaler.transform(raw))), dtype=np.float64)


def decision_scores(model, features, batch):
    return np.concatenate([model.decision_function(features[i:i + batch])
                           for i in range(0, len(features), batch)])


class SVMDetector:
    def __init__(self, run, settings_path=None):
        import joblib
        self.run = Path(run)
        with warnings.catch_warnings(record=True) as captured:
            warnings.simplefilter('always')
            self.bundle = joblib.load(self.run / 'models_LOCAL_ONLY.joblib')
        self.load_warnings = sorted({str(w.message) for w in captured})
        self.config = self.bundle['config']
        self.settings = self.bundle['settings']
        frozen = read_json(settings_path or self.run / 'frozen_settings.json')
        assert self.settings == frozen['models'] and self.config == frozen['config']
        cv2.setNumThreads(0)

    def features(self, rgb):
        height, width = rgb.shape[:2]
        boxes = proposals(width, height, self.config)
        raw = hog_features(rgb, boxes)
        features = transform_features(self.bundle['preprocessor'], raw)
        return boxes, features

    def score(self, method, boxes, features):
        model, batch = self.bundle['models'][method], self.config['score_batch']
        scores = decision_scores(model, features, batch)
        keep = nms(boxes, scores, self.settings[method]['nms'], self.config)
        return [dict(box=b.tolist(), score=float(s)) for b, s in zip(boxes[keep], scores[keep])]

    def predict_rgb(self, rgb, method):
        return self.score(method, *self.features(rgb))

    def predict_many(self, rgb, methods=('baseline_svm', 'pso_svm')):
        """Shared export only. Independent timing must call predict_file."""
        boxes, features = self.features(rgb)
        return {method: self.score(method, boxes, features) for method in methods}

    def predict_file(self, path, method):
        return self.predict_rgb(read_rgb(path), method)


class YOLODetector:
    def __init__(self, weights, runtime_dir, threads=4):
        os.environ['YOLO_CONFIG_DIR'] = str(Path(runtime_dir).resolve())
        os.environ['YOLO_AUTOINSTALL'] = 'false'
        import torch
        from ultralytics import YOLO
        self.torch, self.threads = torch, threads
        self.settings = dict(imgsz=512, conf=.001, iou=.7, max_det=1000,
                             rect=True, device='cpu', batch=1, save=False, verbose=False)
        self.model = YOLO(str(weights))
        assert self.model.names == {0: 'bird'}
        # Backend initialization can reset thread counts. Initialize outside
        # measurement, then set and verify the requested count afterwards.
        self.model.predict(source=Image.new('RGB', (512, 512)), **self.settings)
        torch.set_num_threads(threads)
        cv2.setNumThreads(0)
        assert torch.get_num_threads() == threads and cv2.getNumThreads() == 1

    def predict_rgb(self, rgb, method='yolo_full'):
        assert method == 'yolo_full'
        assert self.torch.get_num_threads() == self.threads
        rows = self.model.predict(source=Image.fromarray(rgb), **self.settings)[0].boxes.data.cpu().numpy()
        assert np.isfinite(rows).all() and all(int(r[5]) == 0 for r in rows)
        return [dict(box=r[:4], score=r[4]) for r in sorted(rows.tolist(), key=lambda r: -r[4])[:300]]

    def predict_file(self, path, method='yolo_full'):
        return self.predict_rgb(read_rgb(path), method)


class FusionDetector(YOLODetector):
    """Teammate's batch_predict_v4: full pass + edge-filtered tiles + NMS.

    Native passes and merging retain 1000 boxes; the common 300-box cap is
    applied only after fusion. The original single-class NMS is preserved.
    """

    fusion_settings = dict(tile=256, overlap=128, edge_margin=2,
                           tile_nms_iou=.7, merge_nms_iou=.5,
                           max_det_per_tile=1000, max_det_per_image=1000,
                           conf=.001, imgsz=512, use_full_image_pass=True)

    def __init__(self, weights=None, runtime_dir=None, threads=4, backend=None, fusion_settings=None):
        self.fusion_settings = dict(type(self).fusion_settings)
        if fusion_settings is not None:
            unknown = set(fusion_settings) - set(self.fusion_settings)
            if unknown:
                raise ValueError(f'Unknown fusion settings: {sorted(unknown)}')
            self.fusion_settings.update(fusion_settings)
        self._checked_settings()
        if backend is None:
            super().__init__(weights, runtime_dir, threads)
        else:
            self.model, self.torch = backend.model, backend.torch
            self.threads, self.settings = backend.threads, backend.settings.copy()

    def _checked_settings(self):
        """Snapshot the effective configuration before a call changes any state."""
        cfg = dict(self.fusion_settings)
        for key in ('tile', 'imgsz', 'max_det_per_tile', 'max_det_per_image'):
            if type(cfg[key]) is not int or cfg[key] <= 0:
                raise ValueError(f'{key} must be a positive integer.')
        if type(cfg['overlap']) is not int or not 0 <= cfg['overlap'] < cfg['tile']:
            raise ValueError('overlap must be an integer in [0, tile).')
        if not 0 <= cfg['edge_margin'] < cfg['tile'] / 2:
            raise ValueError('edge_margin must be in [0, tile/2).')
        for key in ('conf', 'tile_nms_iou', 'merge_nms_iou'):
            if not 0 <= cfg[key] <= 1:
                raise ValueError(f'{key} must be in [0, 1].')
        if type(cfg['use_full_image_pass']) is not bool:
            raise ValueError('use_full_image_pass must be a boolean.')
        return cfg

    def predict_rgb(self, rgb, method='yolo_fusion', max_det=300):
        import torchvision
        assert method == 'yolo_fusion'
        assert self.torch.get_num_threads() == self.threads
        cfg = self._checked_settings()
        height, width = rgb.shape[:2]
        tile, step, margin = cfg['tile'], cfg['tile'] - cfg['overlap'], cfg['edge_margin']
        if min(height, width) < tile:
            raise ValueError(f'The fusion grid requires images at least {tile} pixels wide and high.')
        # Use BGR numpy inputs, exactly as in the supplied OpenCV script.
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        boxes, scores = [], []

        def predict(image, limit):
            settings = dict(self.settings, imgsz=cfg['imgsz'], conf=cfg['conf'],
                            iou=cfg['tile_nms_iou'], max_det=limit)
            rows = self.model.predict(source=image, **settings)[0].boxes.data.cpu().numpy()
            assert np.isfinite(rows).all() and all(int(r[5]) == 0 for r in rows)
            return rows

        if cfg['use_full_image_pass']:
            for row in predict(bgr, cfg['max_det_per_image']):
                boxes.append(row[:4].tolist())
                scores.append(float(row[4]))
        xs = list(range(0, width - tile, step)) + [width - tile]
        ys = list(range(0, height - tile, step)) + [height - tile]
        for y in ys:
            for x in xs:
                for row in predict(bgr[y:y + tile, x:x + tile], cfg['max_det_per_tile']):
                    x1, y1, x2, y2 = row[:4]
                    if ((x1 <= margin and x > 0) or (x2 >= tile - margin and x + tile < width)
                            or (y1 <= margin and y > 0) or (y2 >= tile - margin and y + tile < height)):
                        continue
                    boxes.append([x1 + x, y1 + y, x2 + x, y2 + y])
                    scores.append(float(row[4]))
        if not boxes:
            return []
        boxes_t = self.torch.tensor(boxes, dtype=self.torch.float32)
        scores_t = self.torch.tensor(scores, dtype=self.torch.float32)
        keep = torchvision.ops.nms(boxes_t, scores_t, cfg['merge_nms_iou'])
        merged, confidence = boxes_t[keep].numpy(), scores_t[keep].numpy()
        order = np.argsort(-confidence)[:cfg['max_det_per_image']]
        merged, confidence = merged[order], confidence[order]
        merged[:, [0, 2]] = np.clip(merged[:, [0, 2]], 0, width)
        merged[:, [1, 3]] = np.clip(merged[:, [1, 3]], 0, height)
        return [dict(box=b.tolist(), score=float(s)) for b, s in zip(merged[:max_det], confidence[:max_det])]

    def predict_file(self, path, method='yolo_fusion'):
        return self.predict_rgb(read_rgb(path), method)


def runtime_info():
    import torch
    return dict(cpu_model=cpu_model(), platform=platform.platform(), python=sys.version,
                versions=versions(), torch_threads=torch.get_num_threads(), opencv_threads=cv2.getNumThreads(),
                threadpools=threadpool_info(), blas_limit_requested=1,
                note='Apple Accelerate may not expose a controllable BLAS pool; worker count is not assumed verified.')
