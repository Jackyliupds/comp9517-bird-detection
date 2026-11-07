"""Validation, inference timing, robustness and frozen final testing.

All stages share detectors/evaluation. Existing numeric exports may be used as
verified inputs; regenerated outputs go only to Config.output. No HTML reports.
"""

import hashlib
import math
import re
import time
from pathlib import Path
import numpy as np
import cv2
from common import read_csv, write_csv, read_json, write_json, sha256
from detectors import SVMDetector, YOLODetector, FusionDetector, read_rgb, runtime_info
from threadpoolctl import threadpool_limits
import evaluation as e


def model_identity(config):
    """Hash available models; otherwise retain explicitly declared export identities."""
    declared = read_json(config.configs / 'model_identity.json')['model_sha256']
    paths = dict(svm=config.svm_run / 'models_LOCAL_ONLY.joblib', yolo=config.weights)
    return {name: sha256(path) if path.is_file() else declared[name] for name, path in paths.items()}


def model_file_checks(config):
    return {name: 'file_hash_checked' if path.is_file() else 'not_supplied; saved_export_identity_only'
            for name, path in dict(svm=config.svm_run / 'models_LOCAL_ONLY.joblib', yolo=config.weights).items()}


def _verify_archive(config, archive, split):
    archive = Path(archive)
    path = archive / ('comparison_summary.json' if split == 'val' else 'frozen_test_protocol.json')
    if not path.exists():
        raise FileNotFoundError(f'Cached predictions need their original identity metadata: {path}')
    metadata = read_json(path)
    if split == 'val':
        expected_svm = metadata['source_sha256']['svm_model']
        expected_yolo = metadata['method_settings']['yolo_full']['weights_sha256']
        expected_settings = metadata['source_sha256']['svm_settings']
        manifest_sha = metadata['protocol']['manifest_sha256']
    else:
        sources = metadata['identity']['source_files']
        expected_svm = sources['svm_model']['sha256']
        expected_yolo = sources['yolo_weights']['sha256']
        expected_settings = sources['svm_settings']['sha256']
        manifest_sha = metadata['identity']['manifest_sha256']
    assert model_identity(config) == dict(svm=expected_svm,
                                          yolo=expected_yolo), 'Cached prediction/model identity mismatch.'
    assert sha256(config.svm_settings) == expected_settings
    assert sha256(config.dataset / 'dataset_manifest.csv') == manifest_sha


def cached_predictions(config, split, names, methods=None):
    """Load a complete verified export; missing files never authorize inference."""
    archive = config.validation_archive if split == 'val' else config.test_archive
    methods = e.METHODS if methods is None else ((methods,) if isinstance(methods, str) else tuple(methods))
    if not methods or len(set(methods)) != len(methods) or set(methods) - set(e.METHODS):
        raise ValueError(f'Select one or more distinct supported detector methods: {methods}')
    required = [m + '_common_maxdet300.csv' for m in methods]
    required += ['artifact_manifest.csv', 'comparison_summary.json' if split == 'val' else 'frozen_test_protocol.json',
                 'canonical_validation_manifest.csv' if split == 'val' else 'canonical_test_manifest.csv']
    if split == 'test' and 'yolo_fusion' in methods:
        required.append('fusion_provenance.json')
    missing = [name for name in required if not (archive / name).is_file()]
    if missing:
        flag = 'FRESH_VALIDATION' if split == 'val' else 'FRESH_TEST'
        raise FileNotFoundError(f'Missing saved {split} prediction artifacts in {archive}: {", ".join(missing)}. '
                                f'fresh=False is cache-only. Restore verified exports or explicitly set '
                                f'fresh=True ({flag}=True) to allow inference.')
    _verify_archive(config, archive, split)
    manifest = archive / 'artifact_manifest.csv'
    hashes = {r['file']: r['sha256'] for r in read_csv(manifest)}
    if split == 'test' and 'yolo_fusion' in methods and (archive / 'yolo_fusion_common_maxdet300.csv').is_file():
        provenance_path = archive / 'fusion_provenance.json'
        assert sha256(provenance_path) == hashes[provenance_path.name]
        provenance = read_json(provenance_path)
        assert provenance['prediction_sha256'] == hashes['yolo_fusion_common_maxdet300.csv']
        assert provenance['weights_sha256'] == model_identity(config)['yolo']
        assert provenance['split'] == 'test' and provenance['image_count'] == len(names)
        assert provenance['max_det'] == 300 and provenance['threshold_selection_performed'] is False
        assert provenance['threshold'] == read_json(archive / 'frozen_test_protocol.json')['identity'][
            'operating_thresholds']['yolo_fusion']
    predictions = {}
    for method in methods:
        path = archive / (method + '_common_maxdet300.csv')
        assert sha256(path) == hashes[path.name], path
        predictions[method] = e.load_prediction_csv(path, names)
    canonical = archive / ('canonical_validation_manifest.csv' if split == 'val' else 'canonical_test_manifest.csv')
    if predictions:
        rows = read_csv(canonical)
        assert {r['image_id'] for r in rows} == set(names)
        for row in rows:
            assert sha256(config.dataset / 'images' / split / row['image_id']) == row['image_sha256']
            if 'label_sha256' in row:
                assert sha256(config.dataset / 'labels' / split / (Path(row['image_id']).stem + '.txt')) == row[
                    'label_sha256']
    return predictions


def generate_predictions(config, split, names, methods=e.METHODS):
    """Fresh export with shared SVM features; never used as independent timing."""
    methods = (methods,) if isinstance(methods, str) else tuple(methods)
    config.check_inputs(require_models=True, methods=methods)
    output = config.output / split / 'inference_cache'
    output.mkdir(parents=True, exist_ok=True)
    svm = SVMDetector(config.svm_run, config.svm_settings) if any(m in methods for m in e.METHODS[:2]) else None
    yolo = YOLODetector(config.weights, config.output / 'runtime') if any(m.startswith('yolo_') for m in methods) else None
    fusion = FusionDetector(backend=yolo) if 'yolo_fusion' in methods else None
    identity = dict(svm_sha256=sha256(config.svm_run / 'models_LOCAL_ONLY.joblib') if svm else None,
                    yolo_sha256=sha256(config.weights) if yolo else None, methods=list(methods), split=split,
                    detector_sha256=sha256(Path(__file__).with_name('detectors.py')),
                    svm_config=svm.config if svm else None, svm_settings=svm.settings if svm else None,
                    yolo_settings=yolo.settings if yolo else None,
                    fusion_settings=fusion.fusion_settings if fusion else None, versions=runtime_info()['versions'])
    key = hashlib.sha256(str(identity).encode()).hexdigest()[:16]
    predictions = {m: {} for m in methods}
    with threadpool_limits(limits=1, user_api='blas'):
        for number, name in enumerate(names, 1):
            path = config.dataset / 'images' / split / name
            digest = sha256(path)
            checkpoint = output / (key + '_' + Path(name).stem + '.json')
            if checkpoint.exists():
                saved = read_json(checkpoint)
                assert saved['image_sha256'] == digest
            else:
                rgb = read_rgb(path)
                out = svm.predict_many(rgb, [m for m in methods if m in e.METHODS[:2]]) if svm else {}
                if 'yolo_full' in methods:
                    out['yolo_full'] = yolo.predict_rgb(rgb)
                if fusion:
                    out['yolo_fusion'] = fusion.predict_rgb(rgb)
                saved = dict(identity=key, image_sha256=digest, predictions=out)
                write_json(checkpoint, saved)
            for m in methods:
                predictions[m][name] = saved['predictions'][m]
            if number == 1 or number % 10 == 0 or number == len(names):
                print(f'{split} prediction export: {number}/{len(names)}', flush=True)
    write_json(output / 'identity.json', identity)
    return predictions


def validation(config, fresh=False):
    config.check_inputs()
    context = e.validation_context(config)
    names = context['protocol']['cohorts']['validation_all']
    predictions = generate_predictions(config, 'val', names) if fresh else cached_predictions(config, 'val', names)
    identity = model_identity(config)
    cal = context['protocol']['cohorts']['calibration']
    thresholds = {}
    for method, pred in predictions.items():
        records = e.match_predictions({n: context['gt'][n] for n in cal}, {n: pred[n] for n in cal})
        thresholds[method] = e.choose_threshold(records, sum(len(context['gt'][n]) for n in cal))
    output = config.output / 'validation'
    cohorts = {k: context['protocol']['cohorts'][k] for k in ('validation_all', 'comparison_excluding_svm_selection')}
    tables = e.metric_tables(context, predictions, thresholds, cohorts, output)
    context.update(predictions=predictions, thresholds=thresholds, output=output)
    summary = dict(protocol=context['protocol'], thresholds=thresholds, overall=tables['overall_metrics'],
                   prediction_source='fresh inference' if fresh else 'verified saved exports; cache-only',
                   prediction_sources={m: 'Model inference or matching per-image checkpoint' if fresh
                   else 'Saved raw predictions; metrics recomputed' for m in predictions},
                   source_models=identity, model_file_checks=model_file_checks(config))
    write_json(output / 'comparison_summary.json', summary)
    for method, pred in predictions.items():
        e.save_predictions(output / (method + '_common_maxdet300.csv'), pred)
    write_csv(output / 'canonical_validation_manifest.csv', context['canonical'].values())
    e.attach_analysis_records(context, summary, output)
    freeze_protocol(context)
    return context, tables


def freeze_protocol(context):
    config = context['config']
    protocol = dict(version=2, manifest_sha256=context['protocol']['manifest_sha256'],
                    model_sha256=model_identity(config),
                    thresholds=context['thresholds'], groups=context['protocol']['group_definitions'],
                    max_det=300, iou=.5, ap_points=101, calibration=context['protocol']['cohorts']['calibration'],
                    svm_settings=context['frozen']['models'],
                    note='Frozen on validation before testing. Historical SVM test results already existed; no test-driven tuning.')
    path = config.output / 'frozen_protocol.json'
    if path.exists():
        assert read_json(path) == protocol, 'Use a new output folder for changed models or settings.'
    else:
        write_json(path, protocol)
    return protocol


def final_test(context, fresh=False):
    """Requires a saved validation protocol before test images/labels are read."""
    config = context['config']
    frozen = freeze_protocol(context)
    assert read_json(config.output / 'frozen_protocol.json') == frozen
    rows = sorted([r for r in e.dataset_manifest(config) if r['split'] == 'test'], key=lambda r: r['record_id'])
    names = [r['record_id'] + '.jpg' for r in rows]
    predictions = generate_predictions(config, 'test', names) if fresh else cached_predictions(config, 'test', names)
    # Labels enter only after prediction input sources and protocol are fixed.
    gt, areas = e.load_ground_truth(config.dataset, rows)
    assert len(gt) == 240 and sum(map(len, gt.values())) == 1518
    target = dict(gt=gt, areas=areas, protocol=context['protocol'])
    output = config.output / 'test'
    tables = e.metric_tables(target, predictions, context['thresholds'], {'test': names}, output)
    for method, pred in predictions.items():
        e.save_predictions(output / (method + '_common_maxdet300.csv'), pred)
    if fresh:
        write_json(output / 'fusion_provenance.json', dict(split='test', image_count=len(names), max_det=300,
                   weights_sha256=sha256(config.weights),
                   prediction_sha256=sha256(output / 'yolo_fusion_common_maxdet300.csv'),
                   detector_sha256=sha256(Path(__file__).with_name('detectors.py')),
                   fusion_settings=FusionDetector.fusion_settings,
                   threshold=context['thresholds']['yolo_fusion'], threshold_selection_performed=False,
                   frozen_protocol=frozen, runtime=runtime_info(),
                   historical_note='New local fusion inference; original three test exports are separately identified.'))
    else:
        write_json(output / 'fusion_provenance.json', read_json(config.test_archive / 'fusion_provenance.json'))
    write_json(output / 'test_provenance.json', dict(frozen_protocol=frozen,
                                                     input_source='fresh inference' if fresh else 'verified archived common exports; cache-only',
                                                     model_file_checks=model_file_checks(config),
                                                     prediction_sources={
                                                         m: 'Model inference or matching per-image checkpoint' if fresh
                                                         else 'Saved raw predictions; metrics recomputed' for m in
                                                         predictions},
                                                     labels_sha256=e.label_digest(config.dataset, 'test', gt),
                                                     fusion_status='completed',
                                                     threshold_selection_performed=False))
    return tables


def fixed_subset(context):
    rng = np.random.default_rng(20261102)
    pool = context['protocol']['cohorts']['comparison_excluding_svm_selection']
    names = []
    for group, count in dict(empty=8, low=16, medium=12, high=12).items():
        eligible = sorted(n for n in pool if e.density_group(len(context['gt'][n])) == group)
        names.extend(sorted(rng.choice(eligible, count, replace=False).tolist()))
    assert len(names) == len(set(names)) == 48
    return sorted(names)


def check_reproduction(context, method, predictions):
    gt = {n: context['gt'][n] for n in predictions}
    threshold = context['thresholds'][method]
    actual, _ = e.evaluate(gt, predictions, threshold)
    expected, _ = e.evaluate(gt, {n: context['predictions'][method][n] for n in gt}, threshold)
    assert all(actual[k] == expected[k] for k in ('tp', 'fp', 'fn'))
    if expected['ap50'] is not None:
        assert math.isclose(actual['ap50'], expected['ap50'], rel_tol=0, abs_tol=1e-8)
    return actual


def benchmark(context, repeats=3, warmups=5):
    """Fresh independent per-model calls; cache is never timed as inference."""
    config = context['config']
    config.check_inputs(require_models=True)
    names = fixed_subset(context)
    svm = SVMDetector(config.svm_run, config.svm_settings)
    yolo = YOLODetector(config.weights, config.output / 'runtime')
    fusion = FusionDetector(backend=yolo)
    methods = e.METHODS
    samples, checks = [], []
    output = config.output / 'timing'
    output.mkdir(parents=True, exist_ok=True)
    warm = [next(n for n in names if e.density_group(len(context['gt'][n])) == g)
            for g in ('empty', 'low', 'medium', 'high')]
    warm.append(next(n for n in names if n not in warm))
    # Pre-hashing documents input identity and makes filesystem cache warm.
    hashes = {n: sha256(config.dataset / 'images/val' / n) for n in names}
    with threadpool_limits(limits=1, user_api='blas'):
        # The supplied source reproduces locally, but its historical export has
        # small candidate/metric differences. Audit those rather than silently
        # equating them. Fusion pass checks use an independent untimed reference.
        fusion_reference = {n: fusion.predict_file(config.dataset / 'images/val' / n) for n in names}
        reference_context = dict(context, predictions=dict(context['predictions'], yolo_fusion=fusion_reference))
        gt = {n: context['gt'][n] for n in names}
        reference_metric, _ = e.evaluate(gt, fusion_reference, context['thresholds']['yolo_fusion'])
        historical_metric, _ = e.evaluate(gt, {n: context['predictions']['yolo_fusion'][n] for n in names},
                                           context['thresholds']['yolo_fusion'])
        write_json(output / 'fusion_reference_audit.json', dict(current_reference=reference_metric,
                   historical_export=historical_metric, threshold_changed=False,
                   note='Fusion checks test repeatability against untimed current inference; historical differences are retained.'))
        e.save_predictions(output / 'fusion_untimed_reference.csv', fusion_reference)
        for repeat in range(repeats):
            order = np.random.default_rng(20261103 + repeat + 1).permutation(names).tolist()
            for method in methods[repeat % len(methods):] + methods[:repeat % len(methods)]:
                detector = fusion if method == 'yolo_fusion' else yolo if method == 'yolo_full' else svm
                for name in (warm * ((warmups + 4) // 5))[:warmups]:
                    detector.predict_file(config.dataset / 'images/val' / name, method)
                predictions = {}
                for number, name in enumerate(order, 1):
                    started = time.perf_counter_ns()
                    retained = detector.predict_file(config.dataset / 'images/val' / name, method)
                    selected = [p for p in retained if p['score'] >= context['thresholds'][method]]
                    ns = time.perf_counter_ns() - started
                    predictions[name] = retained
                    samples.append(dict(repeat=repeat + 1, method=method, image_id=name, milliseconds=ns / 1e6,
                                        retained_count=len(retained), operating_count=len(selected)))
                    if number == 1 or number % 8 == 0 or number == 48:
                        print(f'Timing pass {repeat + 1}/{repeats} {method}: {number}/48', flush=True)
                metric = check_reproduction(reference_context, method, predictions)
                checks.append(dict(repeat=repeat + 1, method=method, passed=True,
                                   reference='untimed_current_inference' if method == 'yolo_fusion' else 'historical_export',
                                   **metric))
                # Persist complete passes, while excluding all writes from timing.
                write_csv(output / 'raw_samples.csv', samples)
                write_csv(output / 'per_pass_metrics.csv', checks)
                e.save_predictions(output / f'predictions_{method}_pass{repeat + 1}.csv', predictions)
    summary = []
    for method in methods:
        values = np.array([r['milliseconds'] for r in samples if r['method'] == method])
        summary.append(dict(method=method, images=48, repeats=repeats, mean_ms=float(values.mean()),
                            median_ms=float(np.median(values)), p95_ms=float(np.percentile(values, 95))))
    write_csv(output / 'latency_summary.csv', summary)
    write_json(output / 'protocol.json', dict(runtime=runtime_info(), image_sha256=hashes,
                                              boundary='Warm-cache read/decode -> independent complete detector -> cap300 -> frozen-threshold output',
                                              excludes='Model loading, warmups, evaluation, plotting and writes',
                                              sharing_svm_features=False, fusion_status='completed',
                                              repeats=repeats, measured_calls=len(samples),
                                              accuracy_checks=len(checks), all_checks_passed=True,
                                              thresholds=context['thresholds'], models=model_identity(config),
                                              detector_sha256=sha256(Path(__file__).with_name('detectors.py')),
                                              yolo_settings=yolo.settings, fusion_settings=fusion.fusion_settings))
    return summary


def blur_rgb(rgb, sigma):
    if sigma == 0:
        return rgb.copy()
    kernel = 2 * int(math.ceil(3 * sigma)) + 1
    return cv2.GaussianBlur(rgb, (kernel, kernel), sigmaX=sigma, sigmaY=sigma, borderType=cv2.BORDER_REFLECT_101)


def robustness(context):
    config = context['config']
    config.check_inputs(require_models=True)
    names = fixed_subset(context)
    svm = SVMDetector(config.svm_run, config.svm_settings)
    yolo = YOLODetector(config.weights, config.output / 'runtime')
    methods = ('baseline_svm', 'pso_svm', 'yolo_full')
    levels = (0., 1., 2., 3.)
    rows = []
    output = config.output / 'robustness'
    output.mkdir(parents=True, exist_ok=True)
    detector_identity = dict(svm_sha256=sha256(config.svm_run / 'models_LOCAL_ONLY.joblib'),
                             yolo_sha256=sha256(config.weights), svm_config=svm.config, svm_settings=svm.settings,
                             yolo_settings=yolo.settings, versions=runtime_info()['versions'],
                             detector_sha256=sha256(Path(__file__).with_name('detectors.py')),
                             blur_policy='GaussianBlur: ceil(3*sigma) radius, BORDER_REFLECT_101')
    with threadpool_limits(limits=1, user_api='blas'):
        for sigma in levels:
            predictions = {m: {} for m in methods}
            for number, name in enumerate(names, 1):
                path = output / 'cache' / (f'{Path(name).stem}_sigma{sigma:g}.json')
                identity = dict(image_sha256=sha256(config.dataset / 'images/val' / name), sigma=sigma,
                                **detector_identity)
                if path.exists():
                    saved = read_json(path)
                    assert saved['identity'] == identity
                else:
                    rgb = blur_rgb(read_rgb(config.dataset / 'images/val' / name), sigma)
                    out = svm.predict_many(rgb)
                    out['yolo_full'] = yolo.predict_rgb(rgb)
                    saved = dict(identity=identity, predictions=out)
                    write_json(path, saved)
                for method in methods:
                    predictions[method][name] = saved['predictions'][method]
                if number == 1 or number % 8 == 0 or number == 48:
                    print(f'Blur sigma={sigma:g}: {number}/48', flush=True)
            gt = {n: context['gt'][n] for n in names}
            for method in methods:
                metric, records = e.evaluate(gt, predictions[method], context['thresholds'][method])
                small = {(n, j) for n in names for j, a in enumerate(context['areas'][n])
                         if e.size_group(a, context['protocol']['group_definitions']) == 'small'}
                hits = {(r['image_id'], r['matched_gt']) for r in records if
                        r['tp'] and r['score'] >= context['thresholds'][method]}
                rows.append(dict(method=method, sigma=sigma, **metric, small_recall=len(small & hits) / len(small),
                                 fp_per_image=metric['fp'] / 48))
                if sigma == 0:
                    check_reproduction(context, method, predictions[method])
    for row in rows:
        clean = next(r for r in rows if r['method'] == row['method'] and r['sigma'] == 0)
        row['ap50_change_pp'] = 100 * (row['ap50'] - clean['ap50'])
        row['small_recall_change_pp'] = 100 * (row['small_recall'] - clean['small_recall'])
    write_csv(output / 'robustness_metrics.csv', rows)
    result = dict(overall=rows, completed_methods=list(methods), pending_methods=['yolo_fusion'],
                  experiment_plan=dict(identity=dict(image_ids=names)), thresholds=context['thresholds'],
                  sample_note='Fixed 48-image count-stratified development subset, not the full validation distribution.')
    write_json(output / 'summary.json', result)
    return result


def verify_yolo_training_evidence(config, log):
    """Reconcile the supplied CSV/summary with interrupted and resumed raw logs."""
    directory = config.yolo_training_evidence
    if not directory.exists():
        return None
    summary = read_json(directory / 'training_time_summary.json')
    assert sha256(directory / 'results.csv') == sha256(config.yolo_training_log)
    assert summary['epochs'] == 100 and summary['batch'] == 4 and summary['imgsz'] == 512
    assert summary['test_set_used'] is False
    names = ['formal_cpu.log', 'formal_cpu_resume_20261028_054511.log',
             'formal_cpu_resume_20261028_081024.log', 'formal_cpu_resume_20261028_102703.log']
    ansi = re.compile(r'\x1b\[[0-?]*[ -/]*[@-~]')
    logs = [ansi.sub('', (directory / name).read_text(encoding='utf-8')).splitlines() for name in names]
    progress = re.compile(r'^\s*(\d+)/100\s.*?512:\s.*?(\d+)/(\d+)\s')

    def elapsed(line):
        token = line.split()[-1].split('<')[0]
        parts = token.removesuffix('s').split(':')
        assert 1 <= len(parts) <= 3, token
        return math.fsum(float(value) * 60 ** power for power, value in enumerate(reversed(parts)))

    def hms(seconds):
        return f'{int(seconds // 3600):02d}:{int(seconds % 3600 // 60):02d}:{seconds % 60:05.2f}'

    firsts, lasts, checkpoints, headers = [], [], [], []
    for lines in logs:
        rows = [(i, line, progress.search(line)) for i, line in enumerate(lines) if progress.search(line)]
        assert rows, 'Missing epoch progress records.'
        firsts.append(int(rows[0][2].group(1)))
        lasts.append(rows[-1])
        resumes = [re.search(r'Checkpoint completed epoch: (\d+); resuming epoch (\d+) of 100', line)
                   for line in lines if 'Checkpoint completed epoch:' in line]
        checkpoint = resumes[0] if resumes else None
        if checkpoint:
            assert int(checkpoint.group(2)) == int(checkpoint.group(1)) + 1 == firsts[-1]
        checkpoints.append(int(checkpoint.group(1)) if checkpoint else 0)
        header = next(line for line in lines if 'Ultralytics ' in line and ' CPU (' in line)
        assert 'AMD Ryzen 7 H 255' in header and 'torch-2.14.1+cpu' in header
        headers.append(header)
    assert firsts == [1, 54, 88, 95] and checkpoints == [0, 53, 87, 94]
    assert 'RESUMED TRAINING COMPLETED' in logs[-1]
    assert int(lasts[-1][2].group(1)) == 100
    values = [float(row['time']) for row in log]
    ends = [int(log[i - 1]['epoch']) for i in range(1, len(log)) if values[i] < values[i - 1]] + [100]
    assert ends == checkpoints[1:] + [100]
    segments = [dict(source_log=name, start_epoch=start, end_epoch=end,
                     seconds=values[end - 1]) for name, start, end in zip(names, firsts, ends)]
    assert [(r['end_epoch'], r['seconds']) for r in segments] == [
        (r['end_epoch'], r['segment_seconds']) for r in summary['segments']]
    discarded, excluded = [], []
    for i, (index, line, match) in enumerate(lasts[:-1]):
        epoch = int(match.group(1))
        assert epoch == firsts[i + 1] == ends[i] + 1
        discarded.append(dict(source_log=names[i], repeated_epoch=epoch, batch=int(match.group(2)),
                              batches_total=int(match.group(3)), seconds_approx=elapsed(line),
                              resumed_log=names[i + 1], evidence_line=line.strip()))
        validation = [line for line in logs[i][index + 1:] if 'Box(P' in line and re.search(r'\d+/\d+', line)]
        if validation:
            excluded.append(dict(source_log=names[i], epoch=epoch, seconds_visible_approx=elapsed(validation[-1]),
                                 included_in_expanded_subtotal=False, evidence_line=validation[-1].strip()))
    saved = round(math.fsum(r['seconds'] for r in segments), 2)
    wasted = round(math.fsum(r['seconds_approx'] for r in discarded), 2)
    expanded = round(math.fsum((saved, wasted)), 2)
    for actual, key in ((saved, 'saved_epoch_segment_seconds'),
                        (wasted, 'discarded_pass_seconds_from_last_progress_approx'),
                        (expanded, 'approx_logged_compute_seconds')):
        assert math.isclose(actual, summary[key], abs_tol=1e-8, rel_tol=0), key
    sources = [dict(file=p.name, sha256=sha256(p), bytes=p.stat().st_size)
               for p in sorted(directory.iterdir()) if p.is_file()]
    audit = dict(status='verified_against_raw_logs_and_csv', saved_epoch_segments_seconds=saved,
                 saved_epoch_segments_hms=hms(saved), discarded_training_seconds_approx=wasted,
                 expanded_accounted_seconds_approx=expanded, expanded_accounted_hms=hms(expanded),
                 complete_training_wall_seconds=None, segments=segments, discarded_training_passes=discarded,
                 excluded_partial_validation=excluded, observed_runtime_headers=headers,
                 torch_threads=dict(requested_in_supplied_scripts=4, actual_worker_count_independently_verified=False),
                 source_files=sources,
                 limitations='Expanded subtotal = saved epoch segments + three repeated training passes. Rounded progress timers; '
                             'excludes visible partial validation, setup/finalization and other unrecorded work, sleep and idle time. '
                             'Not full wall time. Saved and expanded subtotals are alternative scopes; do not add them.',
                 source_readme_correction='20856.94 seconds is 05:47:36.94, not the supplied README value 5h47m56.94s.')
    output = config.output / 'training_evidence'
    write_csv(output / 'saved_epoch_segments.csv', segments)
    write_csv(output / 'discarded_training_passes.csv', discarded)
    write_csv(output / 'excluded_partial_validation.csv', excluded)
    write_csv(output / 'source_manifest.csv', sources)
    write_json(output / 'yolo_time_audit.json', audit)
    return audit


def training_costs(config):
    """Only recorded costs; unsupported SVM estimates never enter results."""
    original = read_json(config.evidence / 'svm/run_summary.json')
    assert original['timing_seconds'] == {}
    trials = read_csv(config.pso_trials)
    assert len(trials) == 64
    rows = [dict(method=m, item='Final fitting / complete training', seconds=None, status='confirmed_not_recorded')
            for m in ('baseline_svm', 'pso_svm')]
    rows.append(
        dict(method='pso_svm', item='64 candidate evaluations', seconds=math.fsum(float(r['seconds']) for r in trials),
             status='Measured candidate fit + cached-validation scoring + NMS + AP; excludes validation feature preparation and final fit'))
    log = read_csv(config.yolo_training_log)
    assert [int(r['epoch']) for r in log] == list(range(1, 101))
    values = [float(r['time']) for r in log]
    ends = [values[i - 1] for i in range(1, len(values)) if values[i] < values[i - 1]] + [values[-1]]
    rows.append(dict(method='yolo_full', item='Saved epoch-time segments', seconds=math.fsum(ends),
                     status='Verified CSV accounting, includes validation; not exact full wall time'))
    evidence = verify_yolo_training_evidence(config, log)
    rows.append(dict(method='yolo_full', item='Saved segments + discarded training passes (expanded subtotal)',
                     seconds=evidence['expanded_accounted_seconds_approx'] if evidence else None,
                     status='Verified approximate raw-log accounting; alternative to saved subtotal, not full wall time'
                     if evidence else 'Raw interruption logs not supplied'))
    rows.append(dict(method='yolo_full', item='Complete training wall time', seconds=None,
                     status='Not recoverable; partial validation and process overhead are not fully recorded'))
    rows.append(dict(method='yolo_fusion', item='Additional training', seconds=0,
                     status='Shared YOLO weights; inference is measured separately by the four-method benchmark'))
    write_csv(config.output / 'training_costs.csv', rows)
    return rows


def run_analyses(context, figures=True):
    import analysis
    assert set(e.METHODS).issubset(context['predictions']), 'Four validation exports are needed for paired cases.'
    output = context['config'].output / 'cases'
    analysis.build_diagnostics(context, output)
    analysis.select_cases(context)
    if figures:
        analysis.render_cases(context)
    advanced = context['config'].output / 'advanced'
    advanced.mkdir(parents=True, exist_ok=True)
    loc = analysis.run_localization(context, advanced)
    froc = analysis.run_froc(context, advanced)
    if figures:
        analysis.render_offline(context, loc, froc, advanced)
    return loc, froc
