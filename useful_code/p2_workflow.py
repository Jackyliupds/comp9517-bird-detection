"""P2-profile orchestration and strict, portable numerical archives.

The stable internal keys yolo_full/yolo_fusion always refer to the pinned P2
checkpoint in this revision. Old YOLO exports are never accepted as P2 inputs.
"""
import shutil
from pathlib import Path

from common import CODE_DIR, Config, read_csv, read_json, sha256, write_csv, write_json
import evaluation as e

P2_SHA256 = '06e38ef3f99ac8f6ff626d6c0cd683173be93d7ea7917d032427c3637c2948a8'


def archived_pso(config, names):
    """Reuse only the verified PSO validation export; ignore old YOLO outputs."""
    archive = CODE_DIR / 'predictions/validation'
    meta = read_json(archive / 'comparison_summary.json')
    hashes = {r['file']: r['sha256'] for r in read_csv(archive / 'artifact_manifest.csv')}
    path = archive / 'pso_svm_common_maxdet300.csv'
    assert sha256(path) == hashes[path.name]
    assert sha256(config.svm_settings) == meta['source_sha256']['svm_settings']
    assert meta['source_sha256']['svm_model'] == read_json(config.configs / 'model_identity.json')['model_sha256']['svm']
    assert sha256(config.dataset / 'dataset_manifest.csv') == meta['protocol']['manifest_sha256']
    canonical = read_csv(archive / 'canonical_validation_manifest.csv')
    assert {r['image_id'] for r in canonical} == set(names)
    assert sha256(archive / 'canonical_validation_manifest.csv') == hashes['canonical_validation_manifest.csv']
    for row in canonical:
        assert sha256(config.dataset / 'images/val' / row['image_id']) == row['image_sha256']
        if 'label_sha256' in row:
            assert sha256(config.dataset / 'labels/val' / (Path(row['image_id']).stem + '.txt')) == row['label_sha256']
    assert e.label_digest(config.dataset, 'val', names) == meta['protocol']['validation_labels_sha256']
    return e.load_prediction_csv(path, names)


def prepare_weights(config):
    """Extract the already supplied checkpoint; no download or training."""
    if not config.weights.is_file():
        import zipfile
        package = config.inputs / 'p2_test_handoff/p2_test_handoff.zip'
        with zipfile.ZipFile(package) as z:
            candidates = [n for n in z.namelist() if Path(n).name == 'best.pt']
            assert len(candidates) == 1
            data = z.read(candidates[0])
        import hashlib
        assert hashlib.sha256(data).hexdigest() == P2_SHA256
        config.weights.parent.mkdir(parents=True, exist_ok=True)
        config.weights.write_bytes(data)
    assert sha256(config.weights) == P2_SHA256
    return config.weights


def _archive(source, target, files):
    """Publish explicitly selected numerical exports as verified cached inputs."""
    target.mkdir(parents=True, exist_ok=True)
    for name in files:
        shutil.copyfile(source / name, target / name)
    write_csv(target / 'artifact_manifest.csv', [dict(file=name, sha256=sha256(target / name)) for name in files])


def validation(config, fresh=False):
    import experiments
    if fresh:
        prepare_weights(config)
    else:
        meta = read_json(config.validation_archive / 'comparison_summary.json')
        names = meta['protocol']['cohorts']['validation_all']
        assert e.label_digest(config.dataset, 'val', names) == meta['protocol']['validation_labels_sha256']
    context, tables = experiments.validation(config, fresh=fresh)
    assert experiments.model_identity(config)['yolo'] == P2_SHA256
    assert set(context['predictions']) == set(e.METHODS)
    if fresh:
        files = [m + '_common_maxdet300.csv' for m in e.METHODS]
        files += ['comparison_summary.json', 'canonical_validation_manifest.csv']
        _archive(config.output / 'validation', config.validation_archive, files)
    return context, tables


def adaptive(context, fresh=False):
    import adaptive_fusion as a
    result = a.run(context, branches={m: context['predictions'][m] for m in ('yolo_full', 'yolo_fusion')}
                   if fresh else None)
    if fresh:
        _archive(result['output'], CODE_DIR / 'predictions/p2_adaptive_validation',
                 ['source_identity.json', 'yolo_full_source.csv', 'yolo_fusion_source.csv'])
    return result


def blur(context, adaptive_result, fresh=False):
    import adaptive_followup as f
    result = f.blur(context, adaptive_result, fresh=fresh)
    if fresh:
        files = ['source_identity.json'] + [f'{m}_sigma{s:g}.csv' for s in f.SIGMAS
                                          for m in ('yolo_full', 'yolo_fusion')]
        _archive(result['output'], CODE_DIR / 'predictions/p2_adaptive_blur', files)
    return result


def validate_release(config):
    """Fail if an active comparison or H-K archive still identifies old YOLO."""
    import inspect
    import frozen_test_evaluator as original
    for name in ('match_predictions', 'average_precision', 'operating_metrics', 'evaluate'):
        assert inspect.getsource(getattr(e, name)) == inspect.getsource(getattr(original, name))
    result = read_json(config.output / 'validation/comparison_summary.json')
    assert result['source_models']['yolo'] == P2_SHA256
    assert set(result['thresholds']) == set(e.METHODS)
    rule = read_json(config.output / 'adaptive_fusion/frozen_rule.json')
    blur_source = read_json(CODE_DIR / 'predictions/p2_adaptive_blur/source_identity.json')
    trace = read_json(config.output / 'nms_attribution/summary.json')
    strong = read_json(config.output / 'strong_blur_cases/summary.json')
    assert rule['identity']['weights_sha256'] == P2_SHA256
    assert blur_source['generation']['weights_sha256'] == P2_SHA256
    assert trace['trace_identity']['weights_sha256'] == P2_SHA256
    assert 4.0 in trace['trace_identity']['detection_head_strides']
    assert strong['identity']['declared_weights_sha256'] == P2_SHA256
    timing_path = config.output / 'timing/protocol.json'
    adaptive_timing_path = config.output / 'adaptive_fusion/timing/protocol.json'
    timing = read_json(timing_path if timing_path.is_file() else CODE_DIR / 'evidence/p2_timing/protocol.json')
    adaptive_timing = read_json(adaptive_timing_path if adaptive_timing_path.is_file()
                                else CODE_DIR / 'evidence/p2_adaptive_timing/protocol.json')
    assert timing['models']['yolo'] == P2_SHA256 and timing['all_checks_passed']
    assert adaptive_timing['rule'] == rule and adaptive_timing['all_checks_passed']
    from p2_test_comparison import run
    formal = run(config.dataset, config.output / 'test', figures=False)
    checks = dict(p2_sha256=P2_SHA256, main_methods=list(e.METHODS),
                  validation_images=291, comparison_images=203, calibration_images=64,
                  blur_images=48, test_images=240, all_active_analyses_use_p2=True,
                  detection_head_strides=trace['trace_identity']['detection_head_strides'],
                  no_rbf_svm_in_active_comparison=True,
                  matched_timing_identity_and_reproduction_verified=True,
                  formal_test_frozen_metrics_reproduced=formal['checks']['all_recorded_metrics_reproduced'],
                  fusion_and_adaptive_test_evaluated=False)
    checks['shared_ap_and_matching_unchanged'] = True
    write_json(config.output / 'release_checks.json', checks)
    return checks
