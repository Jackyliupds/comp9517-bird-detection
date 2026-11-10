"""Regression checks for fusion settings, explicit inference, and dependencies.

Run with unittest discovery, or load this module in a notebook kernel. Fixtures
use synthetic native detections; no real models or dataset are loaded here.
"""
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import torchvision

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import Config
from detectors import FusionDetector
import experiments


class NativeFixture:
    def __init__(self, rows=None):
        self.rows = rows or [[5., 5., 15., 15., .9, 0.]]
        self.calls = []
        self.torch, self.threads = torch, torch.get_num_threads()
        self.settings = dict(imgsz=111, conf=.99, iou=.99, max_det=3,
                             rect=True, device='cpu', batch=1, save=False, verbose=False)
        self.model = self

    def predict(self, source, **settings):
        self.calls.append((source.shape, settings))
        rows = [r for r in self.rows if r[4] >= settings['conf']][:settings['max_det']]
        tensor = torch.tensor(rows, dtype=torch.float32).reshape(-1, 6)
        return [SimpleNamespace(boxes=SimpleNamespace(data=tensor))]


class FusionSettingsChecks(unittest.TestCase):
    rgb = np.zeros((512, 512, 3), dtype=np.uint8)

    def test_grid_native_settings_full_toggle_and_caps(self):
        backend = NativeFixture()
        cfg = dict(tile=256, overlap=0, edge_margin=0, imgsz=320, conf=.123,
                   tile_nms_iou=.6, merge_nms_iou=.25, max_det_per_tile=11,
                   max_det_per_image=2, use_full_image_pass=False)
        fusion = FusionDetector(backend=backend, fusion_settings=cfg)
        with patch('torchvision.ops.nms', wraps=torchvision.ops.nms) as nms:
            result = fusion.predict_rgb(self.rgb)
        self.assertEqual(len(backend.calls), 4)
        self.assertEqual(len(result), 2)
        self.assertEqual(nms.call_args.args[2], .25)
        for shape, kwargs in backend.calls:
            self.assertEqual(shape, (256, 256, 3))
            self.assertEqual({k: kwargs[k] for k in ('imgsz', 'conf', 'iou', 'max_det')},
                             dict(imgsz=320, conf=.123, iou=.6, max_det=11))
        self.assertEqual(len(fusion.predict_rgb(self.rgb, max_det=1)), 1)
        fusion.fusion_settings['use_full_image_pass'] = True
        backend.calls.clear()
        fusion.predict_rgb(self.rgb)
        self.assertEqual(len(backend.calls), 5)
        self.assertEqual(backend.calls[0][0], (512, 512, 3))
        self.assertEqual(backend.calls[0][1]['max_det'], 2)
        self.assertEqual(backend.calls[1][1]['max_det'], 11)

    def test_geometry_edge_filter_and_instance_isolation(self):
        fusion = FusionDetector(backend=NativeFixture(), fusion_settings=dict(
            tile=256, overlap=0, edge_margin=0, use_full_image_pass=False))
        predictions = fusion.predict_rgb(self.rgb)
        self.assertEqual({tuple(p['box'][:2]) for p in predictions}, {(5., 5.), (261., 5.), (5., 261.), (261., 261.)})
        fusion.fusion_settings['edge_margin'] = 10
        self.assertEqual(len(fusion.predict_rgb(self.rgb)), 1)
        fusion.fusion_settings.update(edge_margin=0, overlap=128)
        self.assertEqual(len(fusion.predict_rgb(self.rgb)), 9)
        fusion.fusion_settings.update(tile=128, overlap=0)
        self.assertEqual(len(fusion.predict_rgb(self.rgb)), 16)
        other = FusionDetector(backend=NativeFixture())
        self.assertEqual(other.fusion_settings['tile'], 256)
        self.assertEqual(FusionDetector.fusion_settings['edge_margin'], 2)

    def test_merge_iou_changes_actual_kept_boxes(self):
        rows = [[0., 0., 100., 100., .9, 0.], [10., 0., 110., 100., .8, 0.]]
        fusion = FusionDetector(backend=NativeFixture(rows), fusion_settings=dict(
            tile=512, overlap=0, edge_margin=0, use_full_image_pass=False))
        self.assertEqual(len(fusion.predict_rgb(self.rgb)), 1)
        fusion.fusion_settings['merge_nms_iou'] = .9
        self.assertEqual(len(fusion.predict_rgb(self.rgb)), 2)

    def test_invalid_configuration_fails_before_prediction(self):
        for settings in [dict(tile=0), dict(overlap=256), dict(edge_margin=-1),
                         dict(conf=1.1), dict(max_det_per_image=0), dict(use_full_image_pass='yes'), dict(unknown=1)]:
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                FusionDetector(backend=NativeFixture(), fusion_settings=settings)


class InputAndCacheChecks(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.config = Config(dataset=self.root / 'dataset', configs=self.root / 'configs',
                             svm_run=self.root / 'svm', yolo_handoff=self.root / 'yolo',
                             validation_archive=self.root / 'validation', test_archive=self.root / 'test',
                             output=self.root / 'output')
        self.config.dataset.mkdir()
        (self.config.dataset / 'dataset_manifest.csv').write_text('fixture\n')

    def touch(self, path, text='{}'):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)

    def test_method_specific_model_requirements(self):
        self.touch(self.config.weights)
        for methods in [('yolo_full',), ('yolo_fusion',), ('yolo_full', 'yolo_fusion')]:
            self.config.check_inputs(require_models=True, methods=methods)
        with self.assertRaises(FileNotFoundError):
            self.config.check_inputs(require_models=True, methods=('pso_svm',))
        self.config.weights.unlink()
        self.touch(self.config.svm_run / 'frozen_settings.json')
        self.touch(self.config.svm_run / 'models_LOCAL_ONLY.joblib')
        self.config.check_inputs(require_models=True, methods=('pso_svm',))
        with self.assertRaises(FileNotFoundError):
            self.config.check_inputs(require_models=True)
        for methods in [(), ('unknown',), ('baseline_svm',), ('yolo_full', 'yolo_full')]:
            with self.subTest(methods=methods), self.assertRaises(ValueError):
                self.config.check_inputs(require_models=True, methods=methods)

    def test_empty_and_partial_validation_cache_never_infer(self):
        self.touch(self.config.svm_run / 'frozen_settings.json')
        context = dict(protocol={'cohorts': {'validation_all': ['fixture.jpg']}})
        for partial in (False, True):
            if partial:
                self.touch(self.config.validation_archive / 'yolo_full_common_maxdet300.csv')
            with self.subTest(partial=partial), patch.object(experiments.e, 'validation_context', return_value=context), \
                    patch.object(experiments, 'generate_predictions', side_effect=AssertionError('Implicit inference')) as infer:
                with self.assertRaisesRegex(FileNotFoundError, 'fresh=False is cache-only'):
                    experiments.validation(self.config, fresh=False)
                infer.assert_not_called()

    def test_formal_test_rejects_fresh_or_fusion_inference(self):
        with \
                patch.object(experiments.e, 'load_ground_truth', side_effect=AssertionError('Labels read before cache check')), \
                patch.object(experiments, 'generate_predictions', side_effect=AssertionError('Implicit inference')) as infer:
            with self.assertRaisesRegex(ValueError, 'formal P2 test export already exists'):
                experiments.final_test(dict(config=self.config), fresh=True)
            infer.assert_not_called()

    def test_old_yolo_checkpoint_is_rejected_as_p2(self):
        import p2_workflow
        self.touch(self.config.weights, 'old YOLO checkpoint')
        with self.assertRaises(AssertionError):
            p2_workflow.prepare_weights(self.config)

    def test_explicit_fresh_validation_allows_generation(self):
        self.touch(self.config.svm_run / 'frozen_settings.json')
        context = dict(protocol={'cohorts': {'validation_all': ['fixture.jpg']}})
        with patch.object(experiments.e, 'validation_context', return_value=context), \
                patch.object(experiments, 'generate_predictions', side_effect=RuntimeError('Explicit generation reached')):
            with self.assertRaisesRegex(RuntimeError, 'Explicit generation reached'):
                experiments.validation(self.config, fresh=True)


if __name__ == '__main__':
    unittest.main()
